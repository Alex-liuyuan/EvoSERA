"""One shared, concept-conditioned recurrent editor with learned entity interactions."""
import math
import torch
from torch import nn
from torch.nn import functional as F

RELATION_KINDS = ('contains','overlap_allowed','exclusive','near')


def relation_tensor(plan, device='cpu'):
    k = len(plan.entities); result = torch.zeros(k,k,4,device=device)
    ids = {e.id:i for i,e in enumerate(plan.entities)}
    for r in plan.relations:
        a,b,t = ids[r.subject],ids[r.object],RELATION_KINDS.index(r.kind)
        result[a,b,t] = 1
        # Messages are bidirectional; the original directed relation remains in the plan.
        result[b,a,t] = 1
    return result


class SegmentationBackbone(nn.Module):
    """Native image and text feature trunk shared by the segmentation heads."""

    radius = 2

    def __init__(self, encoder_channels, query_dimension, width=16):
        super().__init__()
        if not encoder_channels or any(not isinstance(n,int) or n<1 for n in encoder_channels.values()) or query_dimension<1 or width<1:
            raise ValueError('Positive pretrained channel counts, query dimension and dynamic width required')
        self.projections = nn.ModuleDict({name:nn.Conv3d(n,width,1,bias=False) for name,n in encoder_channels.items()})
        self.query = nn.Linear(query_dimension,width)
        self.query_normalization = nn.LayerNorm(width)
        self.query_modulation = nn.Linear(width,2*width)
        # Native intensity and global coordinates are image-derived inputs, not
        # pretrained features or labels. No patient-specific embedding is used.
        self.native_embedding = nn.Conv3d(4,width,1)
        self.spatial_decoder = nn.Sequential(
            nn.Conv3d(width,width,3,padding=1),nn.SiLU(),
            nn.Conv3d(width,width,3,padding=1),nn.SiLU())
        self.concept_decoder = nn.Sequential(nn.Conv3d(width,width,1),nn.SiLU())

    def project_features(self, features):
        value = None
        for name,layer in self.projections.items():
            source = features[name]
            if source.shape[1] != layer.in_channels+1: raise ValueError('Features require independent coverage channel')
            part = layer(F.normalize(source[:,:-1],dim=1))*source[:,-1:]
            value = part if value is None else value+part
        return value

    def spatial_features(self, features, projected):
        native = features.get('native_input')
        if native is None:
            native = projected.new_zeros(1,4,*projected.shape[-3:])
        if native.shape != (1,4,*projected.shape[-3:]):
            raise ValueError('Native intensity/coordinates must share the original tile grid')
        return self.spatial_decoder(projected+self.native_embedding(native))


class DynamicGameNetwork(SegmentationBackbone):
    def __init__(self, encoder_channels, query_dimension, width=16, exploration_margin_voxels=8,
                 exploration_extent_fractions=(0.,.125,.25,.5)):
        super().__init__(encoder_channels, query_dimension, width)
        if isinstance(exploration_margin_voxels,bool) or not isinstance(exploration_margin_voxels,int) or exploration_margin_voxels<1:
            raise ValueError('Initial exploration radius must be a positive integer in native voxels')
        from .exploration import validate_fractions
        fractions=validate_fractions(exploration_extent_fractions)
        self.config = dict(encoder_channels=dict(encoder_channels),query_dimension=query_dimension,width=width,
            exploration_margin_voxels=exploration_margin_voxels,exploration_extent_fractions=list(fractions))
        self.initial_radius = 2
        self.transition_radius = 3
        self.context = nn.Linear(2*width,width)
        self.initial = nn.Conv3d(width,1,1)
        self.relation_maps = nn.Conv3d(4,width,1,bias=False)
        self.population_message = nn.Conv3d(1,width,1,bias=False)
        self.communication = nn.Linear(width,width,bias=False)
        self.relation_strength = nn.Parameter(torch.tensor([.2,.1,-.2,.1]))
        self.state_input = nn.Conv3d(width*3+1,width,3,padding=1)
        self.gates = nn.Conv3d(width*2,width*2,1)
        self.candidate = nn.Conv3d(width*2,width,1)
        self.join = nn.Conv3d(width,1,1)
        self.leave = nn.Conv3d(width,1,1)
        self.reestimate = nn.Conv3d(width,1,1)
        nn.init.zeros_(self.reestimate.weight); nn.init.zeros_(self.reestimate.bias)

    def project_context(self, raw):
        output = None
        for name,layer in self.projections.items():
            channels = layer.in_channels
            a,b = raw[name].split(channels,-1)
            weight = layer.weight[:,:,0,0,0]
            value = torch.cat([F.linear(a,weight),F.linear(b,weight)],-1)
            output = value if output is None else output+value
        return self.context(output)

    def forward(self, features, queries, current, hidden, raw_context, relations):
        k = queries.shape[0]
        projected = self.project_features(features)
        q = self.query_normalization(self.query(queries))
        spatial = self.spatial_features(features, projected)
        spatial = spatial.expand(k,-1,-1,-1,-1)
        scale,bias = self.query_modulation(q).chunk(2,-1)
        conditioned = self.concept_decoder(spatial*(1+torch.tanh(scale)[:,:,None,None,None])+bias[:,:,None,None,None])
        initial_logits = self.initial(conditioned).squeeze(1)
        # All messages use the same pre-action membership snapshot.
        maps = torch.einsum('ijk,jxyz->ikxyz',relations*self.relation_strength,current)
        degree = relations.sum((1,2)).clamp_min(1)[:,None,None,None,None]
        # Learned communication is available even when the question specifies no known relation.
        # This attention allocation is latent; final semantic memberships remain independent.
        keys=F.normalize(self.communication(q),dim=-1)
        allocation=(keys@keys.T/math.sqrt(q.shape[-1])).softmax(-1)
        population=torch.einsum('ij,jxyz->ixyz',allocation,current)[:,None]
        message = self.relation_maps(maps/degree)+self.population_message(population)
        token = self.project_context(raw_context)[:,:,None,None,None].expand_as(spatial)
        encoded = torch.tanh(self.state_input(torch.cat([conditioned,message,token,current[:,None]],1)))
        reset,update = self.gates(torch.cat([encoded,hidden],1)).sigmoid().chunk(2,1)
        candidate = torch.tanh(self.candidate(torch.cat([encoded,reset*hidden],1)))
        next_hidden = (1-update)*hidden+update*candidate
        return dict(initial_logits=initial_logits,join_logits=self.join(next_hidden).squeeze(1),
            leave_logits=self.leave(next_hidden).squeeze(1),reestimate_logits=initial_logits+self.reestimate(next_hidden).squeeze(1),
            hidden=next_hidden, features=projected)


def apply_edit(current, hidden, output, action, region_weight):
    """Runtime and differentiable replay call this exact same transition."""
    if action.kind in {'STOP','UNDO'}: raise ValueError('Control actions are handled by the session')
    if not 0 <= action.entity < len(current): raise ValueError('Action entity is outside the question graph')
    selector = torch.zeros(len(current),device=current.device,dtype=current.dtype)
    selector[action.entity] = 1
    weight = region_weight*action.amplitude*selector[:,None,None,None]
    if action.kind == 'JOIN': updated = current+(1-current)*output['join_logits'].sigmoid()*weight
    elif action.kind == 'LEAVE': updated = current*(1-output['leave_logits'].sigmoid()*weight)
    else: updated = current*(1-weight)+output['reestimate_logits'].sigmoid()*weight
    h_weight = (region_weight*selector[:,None,None,None])[:,None]
    next_hidden = hidden*(1-h_weight)+output['hidden']*h_weight
    return updated, next_hidden
