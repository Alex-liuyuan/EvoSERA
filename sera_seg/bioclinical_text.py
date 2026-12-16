"""Frozen BioClinicalBERT text prompt branch with modality tokens and Proj_T.

Implements the text-guided referring segmentation mechanism:
1. Frozen Enc_T (BioClinicalBERT) encodes medical entity text into token sequences t_T.
2. Modality tokens t_mod distinguish image tokens (0) from text tokens (1):
   t = concat(t_I, t_T) + t_mod.
3. Joint encoder processes t and slices only the leading image tokens Enc(t)[0:|t_I|]
   as decoder Keys/Values.
4. Learnable Proj_T projects t_T into decoder Query embeddings to drive mask decoding.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Sequence

import torch
from torch import nn
from torch.nn import functional as F

from .io import sha256
from .mask_confidence import DEFAULT_CONFIDENCE_THRESHOLD, mask_entropy_confidence_torch


DEFAULT_BIOCLINICAL_BERT_PATH = Path(
    'checkpoints/Bio_ClinicalBERT'
)

CONCEPT_CLINICAL_TEXT: dict[str, str] = {
    'anterior': 'anterior hippocampus',
    'posterior': 'posterior hippocampus',
    'liver': 'liver',
    'liver_tumor': 'liver tumor lesion',
    'lesion': 'FDG-avid tumor lesion',
    'polyp': 'colorectal polyp',
    'spleen': 'spleen',
    'kidney_left': 'left kidney',
    'kidney_right': 'right kidney',
    'gallbladder': 'gallbladder',
    'stomach': 'stomach',
    'aorta': 'aorta',
    'inferior_vena_cava': 'inferior vena cava',
    'pancreas': 'pancreas',
    'adrenal_gland_right': 'right adrenal gland',
    'adrenal_gland_left': 'left adrenal gland',
    'lung_upper_lobe_left': 'left upper lung lobe',
    'lung_lower_lobe_left': 'left lower lung lobe',
    'lung_upper_lobe_right': 'right upper lung lobe',
    'lung_middle_lobe_right': 'right middle lung lobe',
    'lung_lower_lobe_right': 'right lower lung lobe',
    'left_lung': 'left lung',
    'right_lung': 'right lung',
    'heart': 'heart',
    'esophagus': 'esophagus',
    'trachea': 'trachea',
    'urinary_bladder': 'urinary bladder',
    'duodenum': 'duodenum',
    'colon': 'colon',
    'small_bowel': 'small bowel',
    'portal_vein_and_splenic_vein': 'portal vein and splenic vein',
    'prostate': 'prostate',
    'brain': 'brain',
}


VALID_ENTITY_SIZES: tuple[str, ...] = (
    'very tiny size',
    'tiny size',
    'small size',
    'medium size',
    'large size',
    'very large size',
)

VALID_ENTITY_POSITIONS: tuple[str, ...] = (
    'upper',
    'lower',
    'left',
    'right',
    'center',
    'upper left',
    'upper right',
    'lower left',
    'lower right',
    'anterior',
    'posterior',
    'superior',
    'inferior',
)


def concept_to_clinical_text(concept: str) -> str:
    """Normalize an internal concept identifier or free entity string into clinical text."""
    key = concept.strip()
    if key in CONCEPT_CLINICAL_TEXT:
        return CONCEPT_CLINICAL_TEXT[key]
    return key.replace('_', ' ').strip()


def normalize_size_hint(value: str | None) -> str | None:
    if not isinstance(value, str):
        return None
    cleaned = ' '.join(value.strip().lower().replace('_', ' ').split())
    if cleaned in VALID_ENTITY_SIZES:
        return cleaned
    if f'{cleaned} size' in VALID_ENTITY_SIZES:
        return f'{cleaned} size'
    return None


def normalize_position_hint(value: str | None) -> str | None:
    if not isinstance(value, str):
        return None
    cleaned = ' '.join(value.strip().lower().replace('_', ' ').replace('-', ' ').split())
    return cleaned if cleaned in VALID_ENTITY_POSITIONS else None


def format_structured_entity_prompt(
    concept: str,
    *,
    size_hint: str | None = None,
    position_hint: str | None = None,
) -> str:
    """Format CARE-style structured entity prompt `[SIZE, POSITION, NAME]` when hints exist."""
    clinical_name = concept_to_clinical_text(concept)
    size = normalize_size_hint(size_hint)
    pos = normalize_position_hint(position_hint)
    if size and pos:
        return f'[{size}, {pos}, {clinical_name}]'
    if size:
        return f'[{size}, {clinical_name}]'
    if pos:
        return f'[{pos}, {clinical_name}]'
    return clinical_name


def compute_mask_size_position_hint(mask: torch.Tensor) -> tuple[str | None, str | None]:
    """Training-only helper deriving coarse CARE `[SIZE, POSITION]` cues from a binary target mask."""
    fg = mask.bool()
    total = int(fg.numel())
    count = int(fg.sum().item())
    if total <= 0 or count <= 0:
        return None, None
    frac = count / float(total)
    if frac < 0.0015:
        size = 'very tiny size'
    elif frac < 0.005:
        size = 'tiny size'
    elif frac < 0.02:
        size = 'small size'
    elif frac < 0.08:
        size = 'medium size'
    elif frac < 0.20:
        size = 'large size'
    else:
        size = 'very large size'
    coords = fg.nonzero(as_tuple=False).float()
    center = coords.mean(dim=0)
    shape = torch.tensor(fg.shape, device=center.device, dtype=torch.float32).clamp_min(1.0)
    rel = center / shape
    x_rel = float(rel[0].item())
    y_rel = float(rel[1].item()) if rel.numel() > 1 else 0.5
    horiz = 'left' if x_rel < 0.38 else ('right' if x_rel > 0.62 else '')
    vert = 'upper' if y_rel < 0.38 else ('lower' if y_rel > 0.62 else '')
    if vert and horiz:
        pos = f'{vert} {horiz}'
    elif vert:
        pos = vert
    elif horiz:
        pos = horiz
    else:
        pos = 'center'
    return size, pos


class FrozenBioClinicalBERTEncoder:
    """Strictly frozen local BioClinicalBERT text encoder (no gradients, eval-only).

    Held outside checkpoint trainable state_dicts so frozen 416MB weights are verified
    by path and SHA-256 rather than duplicated in every experiment checkpoint.
    """

    def __init__(self, model_path: str | Path = DEFAULT_BIOCLINICAL_BERT_PATH, *, max_length: int = 32):
        self.model_path = Path(model_path).resolve()
        if not self.model_path.exists():
            raise FileNotFoundError(f'Local BioClinicalBERT directory not found: {self.model_path}')
        weights_file = self.model_path / 'pytorch_model.bin'
        if not weights_file.exists():
            safetensors = self.model_path / 'model.safetensors'
            if safetensors.exists():
                weights_file = safetensors
            else:
                raise FileNotFoundError(f'BioClinicalBERT weight file missing in {self.model_path}')
        self.weights_path = weights_file
        self.weights_sha256 = sha256(weights_file)
        self.max_length = int(max_length)

        from transformers import AutoModel, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(str(self.model_path), local_files_only=True)
        self.model = AutoModel.from_pretrained(str(self.model_path), local_files_only=True)
        self.model.eval()
        self.model.requires_grad_(False)
        self.hidden_size = int(self.model.config.hidden_size)
        self._device = torch.device('cpu')
        self._cache: dict[tuple[tuple[str, ...], str], tuple[torch.Tensor, torch.Tensor]] = {}

    def to(self, device: torch.device | str) -> 'FrozenBioClinicalBERTEncoder':
        target = torch.device(device)
        if target != self._device:
            self.model.to(target)
            self._device = target
            self._cache.clear()
        return self

    def clear_cache(self) -> None:
        self._cache.clear()

    def parameters(self) -> Iterable[nn.Parameter]:
        return self.model.parameters()

    @property
    def identity(self) -> dict[str, object]:
        return {
            'encoder': 'Bio_ClinicalBERT',
            'frozen': True,
            'model_path': str(self.model_path),
            'weights_sha256': self.weights_sha256,
            'hidden_size': self.hidden_size,
            'max_length': self.max_length,
        }

    def encode(
        self,
        entities: Sequence[str],
        *,
        device: torch.device | str | None = None,
        use_cache: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode entity names or structured `[SIZE, POSITION, NAME]` prompts into [C, L, 768]."""
        if not entities:
            raise ValueError('At least one medical entity string is required')
        texts = tuple(
            name.strip() if name.strip().startswith('[') else concept_to_clinical_text(name)
            for name in entities
        )
        target = torch.device(device) if device is not None else self._device
        if target != self._device:
            self.to(target)
        cache_key = (texts, str(target))
        if use_cache and cache_key in self._cache:
            tokens, mask = self._cache[cache_key]
            if tokens.is_inference() and not torch.is_inference_mode_enabled():
                tokens = tokens.clone()
                mask = mask.clone()
                self._cache[cache_key] = (tokens, mask)
            return tokens, mask
        # Exit inference_mode before caching so validation-cached tensors stay usable in later training autograd.
        with torch.inference_mode(False), torch.no_grad():
            self.model.eval()
            encoded = self.tokenizer(
                list(texts),
                return_tensors='pt',
                padding=True,
                truncation=True,
                max_length=self.max_length,
            )
            encoded = {key: value.to(target) for key, value in encoded.items()}
            outputs = self.model(**encoded)
            tokens = outputs.last_hidden_state.detach().float().clone()
            mask = encoded['attention_mask'].bool().clone()
        if use_cache:
            if len(self._cache) >= 256:
                self._cache.clear()
            self._cache[cache_key] = (tokens, mask)
        return tokens, mask


class BioClinicalTextPromptBranch(nn.Module):
    """Learnable Proj_T + modality tokens t_mod paired with a frozen BioClinicalBERT encoder."""

    IMAGE_MODALITY_ID = 0
    TEXT_MODALITY_ID = 1

    def __init__(
        self,
        query_dim: int,
        token_dim: int,
        *,
        bert_path: str | Path = DEFAULT_BIOCLINICAL_BERT_PATH,
        max_length: int = 32,
        text_dim: int | None = None,
        encoder: FrozenBioClinicalBERTEncoder | None = None,
    ):
        super().__init__()
        self._bert = encoder if encoder is not None else FrozenBioClinicalBERTEncoder(
            bert_path, max_length=max_length
        )
        bert_dim = int(text_dim or self._bert.hidden_size)
        self.bert_dim = bert_dim
        self.query_dim = int(query_dim)
        self.token_dim = int(token_dim)

        # Learnable text projection Proj_T -> decoder query dimension and joint encoder token width.
        self.proj_query = nn.Sequential(
            nn.LayerNorm(bert_dim),
            nn.Linear(bert_dim, self.query_dim),
        )
        self.proj_token = nn.Sequential(
            nn.LayerNorm(bert_dim),
            nn.Linear(bert_dim, self.token_dim),
        )
        # Modality distinction tokens t_mod: 0 -> image token, 1 -> text token.
        self.modality_tokens = nn.Parameter(torch.zeros(2, self.token_dim))
        nn.init.normal_(self.modality_tokens, std=0.02)

    @property
    def bert(self) -> FrozenBioClinicalBERTEncoder:
        return self._bert

    @property
    def identity(self) -> dict[str, object]:
        return {
            **self._bert.identity,
            'query_dim': self.query_dim,
            'token_dim': self.token_dim,
            'modality_ids': {'image': self.IMAGE_MODALITY_ID, 'text': self.TEXT_MODALITY_ID},
        }

    def _apply(self, fn):
        super()._apply(fn)
        device = self.modality_tokens.device
        self._bert.to(device)
        return self

    def encode_entities(
        self,
        entities: Sequence[str],
        *,
        entity_prompts: Sequence[str] | None = None,
        device: torch.device | str | None = None,
        use_cache: bool = True,
    ) -> dict[str, torch.Tensor]:
        """Encode entities (or structured CARE prompts) with frozen BioClinicalBERT and learnable Proj_T."""
        target = torch.device(device) if device is not None else self.modality_tokens.device
        source_texts = entity_prompts if entity_prompts is not None else entities
        if len(source_texts) != len(entities):
            raise ValueError('entity_prompts length must match entities length')
        raw_tokens, text_mask = self._bert.encode(source_texts, device=target, use_cache=use_cache)
        dtype = self.modality_tokens.dtype
        t_t = raw_tokens.to(device=target, dtype=dtype)
        if t_t.is_inference() and not torch.is_inference_mode_enabled():
            t_t = t_t.clone()
        query_seq = self.proj_query(t_t)  # [C, L, query_dim]
        token_seq = self.proj_token(t_t)  # [C, L, token_dim]

        weights = text_mask.to(dtype=dtype).unsqueeze(-1)
        denom = weights.sum(dim=1).clamp_min(1.0)
        pooled_query = (query_seq * weights).sum(dim=1) / denom  # [C, query_dim]
        pooled_token = (token_seq * weights).sum(dim=1) / denom  # [C, token_dim]
        return {
            'raw_tokens': raw_tokens,
            'text_mask': text_mask,
            'query_tokens': query_seq,
            'encoder_tokens': token_seq,
            'pooled_query': pooled_query,
            'pooled_token': pooled_token,
        }

    def concat_image_and_text(
        self,
        image_tokens: torch.Tensor,
        text_tokens: torch.Tensor,
    ) -> tuple[torch.Tensor, int]:
        """Form t = concat(t_I, t_T) + t_mod with image=0 and text=1."""
        if image_tokens.shape[-1] != self.token_dim or text_tokens.shape[-1] != self.token_dim:
            raise ValueError('Image and text tokens must match modality token dimension')
        img_mod = self.modality_tokens[self.IMAGE_MODALITY_ID].to(image_tokens)
        txt_mod = self.modality_tokens[self.TEXT_MODALITY_ID].to(text_tokens)
        img_len = image_tokens.shape[-2]
        combined = torch.cat((image_tokens + img_mod, text_tokens + txt_mod), dim=-2)
        return combined, img_len

    @staticmethod
    def slice_image_tokens(encoded_tokens: torch.Tensor, image_len: int) -> torch.Tensor:
        """Keep only the leading image tokens Enc(t)[0:|t_I|] as decoder Key/Value."""
        return encoded_tokens[..., :image_len, :]



class LayerWiseTextVisualAdapter(nn.Module):
    """Zero-initialized FiLM adapter for CARE-style layer-wise text fusion in encoder stages.

    Starts as an exact identity map (gamma=0) so warm-starting from pretrained ResEnc
    checkpoints preserves initial visual features while allowing smooth text conditioning.
    """

    def __init__(self, text_dim: int, channels: int, *, hidden_dim: int | None = None):
        super().__init__()
        mid = int(hidden_dim or max(64, min(256, channels)))
        self.text_norm = nn.LayerNorm(int(text_dim) * 2)
        self.film = nn.Sequential(
            nn.Linear(int(text_dim) * 2, mid),
            nn.SiLU(),
            nn.Linear(mid, int(channels) * 2),
        )
        nn.init.zeros_(self.film[-1].weight)
        nn.init.zeros_(self.film[-1].bias)
        self.gamma = nn.Parameter(torch.full((1,), 0.25))

    def forward(self, feature: torch.Tensor, text_pooled: torch.Tensor) -> torch.Tensor:
        pooled = text_pooled.to(device=feature.device, dtype=self.gamma.dtype)
        mean_ctx = pooled.mean(dim=0, keepdim=True)
        max_ctx = pooled.amax(dim=0, keepdim=True)
        cond = torch.cat((mean_ctx, max_ctx), dim=-1)
        scale, shift = self.film(self.text_norm(cond)).chunk(2, dim=-1)
        view_shape = (1, feature.shape[1]) + (1,) * (feature.ndim - 2)
        scale = scale.view(view_shape).to(feature.dtype)
        shift = shift.view(view_shape).to(feature.dtype)
        gate = self.gamma.tanh().to(feature.dtype)
        modulated = feature * (1.0 + scale.tanh()) + shift
        return feature + gate * (modulated - feature)


class TextPromptedMaskDecoder(nn.Module):
    """Cross-attention mask decoder M = Dec_M(Enc(t)[0:|t_I|], Proj_T(t_T)).

    Provides a self-contained SA-Med-2D / MedSAM-style text-referred 2D mask head with
    frozen BioClinicalBERT, learnable Proj_I / Proj_T / t_mod, and entropy confidence gating.
    """

    def __init__(
        self,
        image_in_channels: int = 256,
        embed_dim: int = 256,
        num_heads: int = 8,
        encoder_layers: int = 2,
        *,
        bert_path: str | Path = DEFAULT_BIOCLINICAL_BERT_PATH,
        encoder: FrozenBioClinicalBERTEncoder | None = None,
    ):
        super().__init__()
        self.embed_dim = int(embed_dim)
        # Image projection layer Proj_I.
        self.proj_image = nn.Sequential(
            nn.Conv2d(image_in_channels, embed_dim, kernel_size=1),
            nn.GroupNorm(8 if embed_dim % 8 == 0 else 1, embed_dim),
            nn.GELU(),
        )
        # Joint transformer encoder layers Enc_SAM (adapted for concat(t_I, t_T) + t_mod).
        self.encoder_layers = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model=embed_dim,
                nhead=num_heads,
                dim_feedforward=embed_dim * 4,
                dropout=0.0,
                activation='gelu',
                batch_first=True,
                norm_first=True,
            )
            for _ in range(encoder_layers)
        ])
        # Text prompt branch (frozen BioClinicalBERT + learnable Proj_T + t_mod).
        self.text_branch = BioClinicalTextPromptBranch(
            query_dim=embed_dim,
            token_dim=embed_dim,
            bert_path=bert_path,
            encoder=encoder,
        )
        # Mask decoder Dec_M: text query attends over Enc(t)[0:|t_I|] K/V and projects to mask logits.
        self.mask_decoder = nn.ModuleDict({
            'cross_attn': nn.MultiheadAttention(embed_dim, num_heads, batch_first=True),
            'query_norm': nn.LayerNorm(embed_dim),
            'kv_norm': nn.LayerNorm(embed_dim),
            'mask_mlp': nn.Sequential(
                nn.Linear(embed_dim, embed_dim),
                nn.GELU(),
                nn.Linear(embed_dim, embed_dim),
            ),
            'pixel_proj': nn.Conv2d(embed_dim, embed_dim, kernel_size=1),
        })

    def configure_care_trainable_params(
        self,
        *,
        freeze_mask_decoder: bool = True,
        unfreeze_last_encoder_layers: int = 1,
    ) -> dict[str, int]:
        """Apply CARE training policy: update Proj_I, few Enc layers, Proj_T; freeze BERT & Dec_M."""
        # BioClinicalBERT is always frozen.
        self.text_branch.bert.model.requires_grad_(False)
        self.text_branch.bert.model.eval()

        for p in self.proj_image.parameters():
            p.requires_grad = True
        for p in self.text_branch.parameters():
            p.requires_grad = True

        total_enc = len(self.encoder_layers)
        keep_from = max(0, total_enc - int(unfreeze_last_encoder_layers))
        for idx, layer in enumerate(self.encoder_layers):
            trainable = idx >= keep_from
            for p in layer.parameters():
                p.requires_grad = trainable

        for p in self.mask_decoder.parameters():
            p.requires_grad = not freeze_mask_decoder

        trainable_count = sum(p.numel() for p in self.parameters() if p.requires_grad)
        frozen_count = (
            sum(p.numel() for p in self.parameters() if not p.requires_grad)
            + sum(p.numel() for p in self.text_branch.bert.parameters())
        )
        return {'trainable_parameters': trainable_count, 'frozen_parameters': frozen_count}

    def forward(
        self,
        image_features: torch.Tensor,
        entities: Sequence[str],
        *,
        output_size: tuple[int, int] | None = None,
        confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
    ) -> dict[str, torch.Tensor]:
        """Predict text-prompted masks [C, H, W] and entropy confidence gate for one 2D image."""
        if image_features.ndim != 4 or image_features.shape[0] != 1:
            raise ValueError('Expected single-image feature map [1, C_in, H, W]')
        _, _, h, w = image_features.shape
        t_i = self.proj_image(image_features).flatten(2).transpose(1, 2)  # [1, H*W, D]
        text_pack = self.text_branch.encode_entities(entities, device=image_features.device)
        num_concepts = len(entities)
        t_i_batched = t_i.expand(num_concepts, -1, -1)  # [C, H*W, D]
        t_t = text_pack['encoder_tokens']  # [C, L, D]
        text_mask = text_pack['text_mask']  # [C, L]

        joint, img_len = self.text_branch.concat_image_and_text(t_i_batched, t_t)
        pad_mask = torch.cat(
            (torch.zeros((num_concepts, img_len), dtype=torch.bool, device=joint.device), ~text_mask),
            dim=1,
        )
        encoded = joint
        for layer in self.encoder_layers:
            encoded = layer(encoded, src_key_padding_mask=pad_mask)
        # Only keep leading image tokens Enc(t)[0:|t_I|] as Decoder K/V.
        kv = self.mask_decoder['kv_norm'](self.text_branch.slice_image_tokens(encoded, img_len))
        q = self.mask_decoder['query_norm'](text_pack['query_tokens'])
        attended, _ = self.mask_decoder['cross_attn'](q, kv, kv, need_weights=False)
        weights = text_mask.to(attended.dtype).unsqueeze(-1)
        concept_query = (attended * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1.0)
        concept_query = self.mask_decoder['mask_mlp'](concept_query)  # [C, D]

        spatial_kv = kv.transpose(1, 2).reshape(num_concepts, self.embed_dim, h, w)
        pixel_embed = self.mask_decoder['pixel_proj'](spatial_kv)
        logits = torch.einsum('cd,cdhw->chw', concept_query, pixel_embed) / (self.embed_dim ** 0.5)
        if output_size is not None and tuple(logits.shape[-2:]) != tuple(output_size):
            logits = F.interpolate(logits[None], size=output_size, mode='bilinear', align_corners=False)[0]
        probs = logits.sigmoid()
        conf = mask_entropy_confidence_torch(probs)
        accepted = (conf['foreground_voxels'] > 0) & (conf['confidence'] >= float(confidence_threshold))
        return {
            'logits': logits,
            'probabilities': probs,
            'confidence': conf['confidence'],
            'global_confidence': conf['global_confidence'],
            'accepted': accepted,
            'image_token_count': torch.tensor(img_len, device=logits.device),
        }
