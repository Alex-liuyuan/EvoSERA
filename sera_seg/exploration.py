"""GT-free, concept-specific search anchored to the initial prediction."""
import hashlib
import itertools
import numbers
import numpy as np
from scipy.ndimage import distance_transform_edt
import torch


def validate_fractions(values):
    values=tuple(values)
    if (not values or values[0]!=0 or any(isinstance(v,bool) or not isinstance(v,numbers.Real)
        or not np.isfinite(v) or not 0<=v<=.5 for v in values)
        or any(a>=b for a,b in zip(values,values[1:]))):
        raise ValueError('Ordered image-extent fractions must start at zero and lie within [0,.5]')
    return values


def _regions(support,shape):
    coordinates=np.where(support)
    bounds=tuple(v for d in range(3) for v in (int(coordinates[d].min()),int(coordinates[d].max())+1))
    regions=[bounds]
    for d in range(3):
        lo,hi=bounds[2*d:2*d+2]
        if shape[d]>1:
            middle=(lo+hi)//2
            for a,b in ((lo,middle),(middle,hi)):
                region=list(bounds);region[2*d:2*d+2]=[a,b];regions.append(tuple(region))
    # Broad half-regions each contain support (the extrema are occupied), unlike
    # octants that may be empty for separated initial components.
    return regions


def adaptive_neighborhood(initial,margin_voxels,extent_fractions):
    """Region-sized candidates; all levels share the immutable prediction anchor.

    Fractions refer to the longest original image side, not the tiny lesion's
    pixel count. One action edits the entire chosen support in parallel.
    """
    fractions=validate_fractions(extent_fractions)
    base,_,base_spec=initial_neighborhood(initial,margin_voxels)
    probabilities=torch.as_tensor(initial).detach().cpu().contiguous().numpy()
    shape=probabilities.shape[1:];extent=max(shape)
    radii=[int(margin_voxels+np.ceil(f*extent)) for f in fractions]
    supports=[np.zeros_like(base.numpy()) for _ in fractions]
    candidates=[];entities=[]
    for entity,probability in enumerate(probabilities):
        seed=probability>=.5
        if not seed.any():
            seed=seed.copy();seed[np.unravel_index(int(probability.argmax()),shape)]=True
        distance=distance_transform_edt(~seed);regions=[];addresses=[];levels=[]
        for level,radius in enumerate(radii):
            support=distance<=radius;supports[level][entity]=support
            local=_regions(support,shape)
            # A fixed address count across entities is needed by the decoder.
            # Degenerate image axes are shared by all concepts.
            regions.extend(local)
            addresses.extend([level]*len(local))
            levels.append(dict(level=level,radius_voxels=radius,image_extent_fraction=fractions[level],
                search_voxels=int(support.sum()),search_box=list(local[0])))
        candidates.append(regions)
        entities.append(dict(base_spec['entities'][entity],levels=levels,address_levels=addresses))
    spec=dict(base_spec,schema='initial_anchored_adaptive_regions_v2',
        extent_fractions=list(fractions),image_extent_voxels=extent,radii_voxels=radii,
        scale_rule='base_radius_plus_ceil_fraction_of_longest_native_image_side',
        entities=entities,support_sha256=[hashlib.sha256(s.tobytes()).hexdigest() for s in supports],
        observation_schema='region_support_and_explicit_scale_v2',single_action_edits_entire_selected_region=True)
    return torch.from_numpy(supports[0]),candidates,spec,[torch.from_numpy(s) for s in supports]


def initial_neighborhood(initial,margin_voxels):
    """Dilate the search support only; never alter a predicted membership.

    The envelope remains fixed for the entire episode, so successive edits
    cannot walk an expanding search window arbitrarily far from initialization.
    """
    if isinstance(margin_voxels,bool) or not isinstance(margin_voxels,numbers.Integral) or margin_voxels<1:
        raise ValueError('Initial neighborhood margin must be a positive integer voxel radius')
    value=torch.as_tensor(initial).detach().cpu().contiguous()
    if value.ndim!=4 or not torch.isfinite(value).all() or (value<0).any() or (value>1).any():
        raise ValueError('Finite original-grid initial concept probabilities required')
    probabilities=value.numpy();supports=[];candidates=[];rows=[]
    shape=value.shape[1:]
    for index,probability in enumerate(probabilities):
        seed=probability>=.5;empty=not seed.any()
        if empty:
            seed=seed.copy();seed[np.unravel_index(int(probability.argmax()),shape)]=True
        support=distance_transform_edt(~seed)<=margin_voxels
        coordinates=np.where(support)
        bounds=tuple(v for d in range(3) for v in (int(coordinates[d].min()),int(coordinates[d].max())+1))
        # Every entity has the same number of addresses: its own whole envelope
        # and its own octants (quadrants for a depth-one image), never another
        # entity's coordinates or an unrestricted global address.
        intervals=[]
        for d in range(3):
            lo,hi=bounds[2*d:2*d+2]
            if shape[d]==1:intervals.append([(lo,hi)])
            else:
                middle=(lo+hi)//2
                if not lo<middle<hi:raise ValueError('Nondegenerate local candidate interval required')
                intervals.append([(lo,middle),(middle,hi)])
        regions=[bounds]+[tuple(v for pair in parts for v in pair) for parts in itertools.product(*intervals)]
        supports.append(support);candidates.append(regions)
        rows.append(dict(entity=index,initial_foreground_voxels=int((probability>=.5).sum()),
            search_voxels=int(support.sum()),search_box=list(bounds),
            seed='probability_argmax_only_when_empty' if empty else 'all_initial_foreground_voxels',
            initial_localization_missing=empty,initial_foreground_components_removed=False))
    support_array=np.stack(supports)
    specification=dict(schema='fixed_initial_prediction_neighborhood_v1',threshold=.5,
        margin_voxels=int(margin_voxels),distance='euclidean_native_voxel_indices',
        anchor='episode_initial_prediction_never_GT',fixed_across_edits=True,
        initial_sha256=hashlib.sha256(probabilities.tobytes()).hexdigest(),
        support_sha256=hashlib.sha256(support_array.tobytes()).hexdigest(),entities=rows,
        initial_probabilities_modified=False,empty_seed_is_not_localization_success=True)
    return torch.from_numpy(support_array),candidates,specification
