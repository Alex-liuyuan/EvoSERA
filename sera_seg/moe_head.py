"""Five-expert native CT segmentation with one shared recurrent readout."""
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .contracts import identifier
from .io import read_json, sha256

EXPERTS = ('segresnet', 'atlasnet', 'voxtell', 'nninteractive', 'medsam2')


def bound_file(directory, name, digest):
    path = (directory / name).resolve()
    if not path.is_relative_to(directory) or sha256(path) != digest:
        raise ValueError(f'Expert cache identity changed: {name}')
    return path


class ExpertVolumes:
    """Read authenticated expert outputs. Coverage is independent of mask values."""

    def __init__(self, request_path, case):
        request_path = Path(request_path).resolve()
        directory = request_path.parent
        request = read_json(request_path)
        if (request['scope'] != 'full_image' or 'annotations' in request
                or request['images'][0]['sha256'] != case.source['sha256']):
            raise ValueError('Expected a matching full-image expert request without labels')
        index = read_json(directory / 'index.json')
        if (index.get('schema') != 'evosera_local_expert_evidence_v1'
                or index['image_sha256'] != case.source['sha256']):
            raise ValueError('Expert index does not match the CT')
        self.concepts = {identifier(row['id']): row['entity'] for row in request['concepts']}
        if len(self.concepts) != len(request['concepts']) or not self.concepts:
            raise ValueError('Expert concepts must be distinct and nonempty')
        self.shape = case.shape
        self.maps = {}
        self.heatmaps = {}
        self.identities = {}
        affine = case.source['native_affine']
        request_digest = sha256(request_path)
        heatmap_receipt = read_json(request['heatmap_receipt'])
        if (heatmap_receipt.get('gt_used') is not False
                or heatmap_receipt['image_sha256'] != case.source['sha256']
                or heatmap_receipt['heatmaps'] != request['heatmaps']
                or not np.allclose(heatmap_receipt['affine'], affine, rtol=0, atol=1e-5)):
            raise ValueError('Invalid image-only text heatmap provenance')
        for key in self.concepts:
            item = request['heatmaps'][key]
            path = bound_file(directory, item['path'], item['sha256'])
            self.heatmaps[key] = np.load(path, mmap_mode='r', allow_pickle=False)
            if self.heatmaps[key].shape != self.shape:
                raise ValueError('Heatmap does not share the CT grid')
        for expert in EXPERTS:
            path = (directory / index['receipts'][expert]).resolve()
            if not path.is_relative_to(directory):
                raise ValueError('Expert receipt escaped its cache')
            receipt = read_json(path)
            if (receipt['expert'] != expert or receipt['status'] not in ('complete', 'unsupported_concepts')
                    or receipt['scope'] != 'full_image' or receipt['gt_used'] is not False
                    or receipt['image_sha256'] != case.source['sha256']
                    or receipt['request_sha256'] != request_digest or receipt['dynamic_actions'] != 0
                    or not receipt.get('weights_sha256') or not np.allclose(receipt['affine'], affine, rtol=0, atol=1e-5)):
                raise ValueError(f'Invalid native expert receipt: {expert}')
            self.identities[expert] = dict(weights_sha256=receipt['weights_sha256'], receipt_sha256=sha256(path))
            outputs = {}
            for item in receipt['outputs']:
                concept = item['concept']
                if (concept in outputs or item['kind'] not in ('probability', 'binary_mask')
                        or not np.allclose(item['affine'], affine, atol=1e-5, rtol=0)):
                    raise ValueError(f'Invalid expert output: {expert}/{concept}')
                values = np.load(bound_file(path.parent, item['file'], item['sha256']), mmap_mode='r', allow_pickle=False)
                coverage = None
                if item.get('coverage'):
                    coverage = np.load(bound_file(path.parent, item['coverage'], item['coverage_sha256']),
                                       mmap_mode='r', allow_pickle=False)
                if values.shape != (1, *self.shape) or (coverage is not None and coverage.shape != self.shape):
                    raise ValueError(f'Expert output does not share the original CT grid: {expert}')
                outputs[concept] = (values[0], coverage)
            self.maps[expert] = outputs

    def patch(self, key, selection):
        shape = self.heatmaps[key][selection].shape
        expert_maps = np.zeros((len(EXPERTS), *shape), dtype=np.float32)
        coverage = np.zeros_like(expert_maps, dtype=np.bool_)
        for index, expert in enumerate(EXPERTS):
            record = self.maps[expert].get(key, self.maps[expert].get(self.concepts[key]))
            if record is not None:
                values, covered = record
                expert_maps[index] = values[selection]
                coverage[index] = True if covered is None else covered[selection]
        return expert_maps, coverage


class DynamicMoEHead(nn.Module):
    """The same head produces the first mask and every subsequent mask."""

    def __init__(self, *, quality_routing=True):
        super().__init__()
        self.quality_routing = quality_routing
        count = len(EXPERTS)
        self.router = nn.Sequential(nn.Conv3d(3 + 2*count, 12, 1), nn.SiLU(), nn.Conv3d(12, count, 1))
        self.experts = nn.ModuleList([
            nn.Sequential(nn.Conv3d(4, 6, 1), nn.SiLU(), nn.Conv3d(6, 1, 1))
            for _ in EXPERTS
        ])
        self.cooperation = nn.Parameter(torch.zeros(count))
        self.consensus_payoff = nn.Parameter(torch.zeros(count))
        self.readout = nn.Sequential(nn.Conv3d(4, 8, 3, padding=1), nn.SiLU(), nn.Conv3d(8, 1, 1))

    def forward(self, image, heatmap, evidence, coverage, current, previous_routes):
        logits, routes, *_ = self._step(image, heatmap, evidence, coverage, current, previous_routes)
        return logits, routes

    def _step(self, image, heatmap, evidence, coverage, current, previous_routes):
        context = torch.cat((image, heatmap, current), dim=1)
        evidence = evidence.masked_fill(~coverage, 0)
        payoff = self.router(torch.cat((context, evidence, coverage.to(context)), dim=1))
        expert_logits = torch.cat([
            expert(torch.cat((context, evidence[:, index:index+1]), dim=1))
            for index, expert in enumerate(self.experts)
        ], dim=1)
        proposals = expert_logits.sigmoid()
        if self.quality_routing:
            # A nonpositive predicted gain excludes the expert from fusion and peer messages.
            admitted = payoff.tanh().clamp_min(0) * coverage
        else:
            admitted = coverage
        influence = (1 + previous_routes) * admitted
        weighted_proposals = proposals * influence
        peer_weight = influence.sum(1, keepdim=True) - influence
        peer_mean = (weighted_proposals.sum(1, keepdim=True) - weighted_proposals) / peer_weight.clamp_min(1e-6)
        agreement = (1 - (proposals - peer_mean).abs()).clamp(0, 1)
        has_peers = peer_weight > 0
        cooperation = self.cooperation.sigmoid()[None, :, None, None, None]
        adjustment = cooperation * agreement * (peer_mean - proposals) * has_peers
        revised_logits = expert_logits + adjustment
        consensus = self.consensus_payoff.tanh()[None, :, None, None, None] * agreement * has_peers
        if self.quality_routing:
            weights = admitted * consensus.exp()
            # Residual capacity is used by the shared readout without expert evidence.
            routes = weights / weights.sum(1, keepdim=True).clamp_min(1)
        else:
            scores = payoff + consensus
            routes = scores.masked_fill(~coverage, torch.finfo(scores.dtype).min).softmax(1) * coverage
        mixed = (routes * revised_logits).sum(1, keepdim=True)
        logits = self.readout(torch.cat((context, mixed), dim=1))
        return logits, routes, context, expert_logits, payoff

    def evolve(self, image, heatmap, evidence, coverage, steps, *, quality_details=False):
        current = torch.zeros_like(image)
        routes = torch.zeros_like(evidence)
        for _ in range(steps):
            result = self._step(image, heatmap, evidence, coverage, current, routes)
            logits, routes = result[:2]
            current = logits.sigmoid()
            yield result if quality_details else (logits, routes)

    def routing_loss(self, context, proposals, payoff, coverage, core, target):
        """Learn each expert's improvement over the same readout with no expert."""
        with torch.no_grad():
            def mask_error(evidence):
                logits = self.readout(torch.cat((context, evidence), dim=1))[core]
                return F.binary_cross_entropy_with_logits(logits, target, reduction='none')

            baseline = mask_error(torch.zeros_like(proposals[:, :1]))
            errors = torch.cat([mask_error(value) for value in proposals.split(1, dim=1)], dim=1)
            gains = (baseline - errors).tanh()
        valid = coverage[core]
        error = F.smooth_l1_loss(payoff[core], gains, reduction='none')
        positive = valid & target.bool()
        negative = valid & ~target.bool()
        return ((error * positive).sum() / positive.sum().clamp_min(1)
                + (error * negative).sum() / negative.sum().clamp_min(1)) / 2


def segmentation_loss(logits, label):
    score = logits.sigmoid()
    positives = label.sum().clamp_min(1)
    negatives = (1-label).sum().clamp_min(1)
    voxel = F.binary_cross_entropy_with_logits(logits, label, reduction='none')
    balanced = (voxel.mul(label).sum() / positives + voxel.mul(1-label).sum() / negatives) / 2
    dice = (2 * (score * label).sum() + 1) / (score.sum() + label.sum() + 1)
    return balanced + 1-dice
