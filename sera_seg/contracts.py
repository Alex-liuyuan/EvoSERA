"""Typed boundaries: questions contain requests, never asserted image findings."""
from dataclasses import asdict, dataclass, field
import json
import re

MEASUREMENTS = {'voxel_count', 'component_count', 'volume_ml', 'area_mm2',
                'centroid', 'extent', 'mean_intensity', 'mean_hu', 'median_hu', 'image_fraction', 'mask',
                'surface_area_mm2', 'maximum_3d_diameter_mm', 'sphericity',
                'elongation', 'flatness', 'firstorder', 'texture_glcm',
                'texture_glrlm', 'texture_glszm', 'circularity', 'perimeter'}
RELATIONS = {'contains', 'overlap_allowed', 'exclusive', 'near'}
RELATION_MEASUREMENTS = {'intersection_count', 'intersection_volume_ml',
                         'burden_fraction', 'volume_ratio', 'surface_distance_mm'}
ATTRIBUTE_ROLES = {'appearance', 'density', 'shape', 'boundary', 'texture', 'location'}


def identifier(value):
    if not isinstance(value, str) or not re.fullmatch(r'[a-zA-Z][a-zA-Z0-9_]{0,63}', value):
        raise ValueError('Invalid concept/entity identifier')
    return value


def text(value):
    if not isinstance(value, str) or not 1 <= len(value.strip()) <= 2000:
        raise ValueError('Expected nonempty bounded text')
    return value.strip()


@dataclass(frozen=True)
class Entity:
    id: str
    name: str
    description: str
    operations: tuple = ('mask',)
    scope: str = 'whole_target'
    size_hint: str | None = None
    position_hint: str | None = None

    def __post_init__(self):
        identifier(self.id); text(self.name); text(self.description)
        if not self.operations or len(set(self.operations)) != len(self.operations) or not set(self.operations) <= MEASUREMENTS:
            raise ValueError('Unknown/duplicate measurement; attributes require separate requests')
        if self.scope not in {'whole_target', 'each_component'}:
            raise ValueError('Unknown analysis scope')
        if self.size_hint is not None:
            text(self.size_hint)
        if self.position_hint is not None:
            text(self.position_hint)


@dataclass(frozen=True)
class Attribute:
    id: str
    name: str
    role: str
    targets: tuple
    description: str
    counter_description: str
    use: str = 'assessment'

    def __post_init__(self):
        identifier(self.id); text(self.name); text(self.description); text(self.counter_description)
        if self.role not in ATTRIBUTE_ROLES or self.use not in {'assessment', 'search_constraint'}:
            raise ValueError('Invalid attribute role/use')
        if self.description == self.counter_description or not self.targets or len(set(self.targets)) != len(self.targets):
            raise ValueError('Distinct opposing descriptions and target references required')


@dataclass(frozen=True)
class Relation:
    subject: str
    object: str
    kind: str
    operations: tuple = ()

    def __post_init__(self):
        if self.subject == self.object or self.kind not in RELATIONS:
            raise ValueError('Invalid relation')
        if not set(self.operations) <= RELATION_MEASUREMENTS or len(set(self.operations)) != len(self.operations):
            raise ValueError('Unsupported relation measurement')


@dataclass(frozen=True)
class Plan:
    question: str
    entities: tuple
    attributes: tuple = ()
    relations: tuple = ()
    unresolved: tuple = ()

    def __post_init__(self):
        text(self.question)
        ids = [e.id for e in self.entities]
        attribute_ids = [a.id for a in self.attributes]
        if len(set(ids + attribute_ids)) != len(ids + attribute_ids):
            raise ValueError('Globally distinct concept IDs required')
        for a in self.attributes:
            if not set(a.targets) <= set(ids): raise ValueError('Attribute refers to missing entity')
        seen = set()
        for r in self.relations:
            if r.subject not in ids or r.object not in ids: raise ValueError('Relation refers to missing entity')
            key = (r.subject, r.object)
            if key in seen: raise ValueError('Duplicate/conflicting directed relation')
            seen.add(key)
        if any(not isinstance(v, str) or not v.strip() for v in self.unresolved):
            raise ValueError('Unresolved requests must retain explicit text')

    @classmethod
    def from_dict(cls, data):
        allowed = {'question', 'entities', 'attributes', 'relations', 'unresolved'}
        if not isinstance(data, dict) or set(data) - allowed:
            raise ValueError('A plan contains requests only, never diagnostic results or values')
        if not isinstance(data.get('entities'), list): raise ValueError('Entity list required')
        if any(not isinstance(data.get(key,[]),list) for key in ('attributes','relations','unresolved')):
            raise ValueError('Attributes, relations and unresolved requests must be lists')
        def instantiate(kind, row, tuple_fields):
            if not isinstance(row, dict): raise ValueError('Expected structured concept')
            value = dict(row)
            for key in tuple_fields:
                if key in value:
                    if not isinstance(value[key], list): raise ValueError('Expected list: '+key)
                    value[key] = tuple(value[key])
            try: return kind(**value)
            except TypeError as error: raise ValueError('Unexpected concept fields') from error
        return cls(question=data['question'],
            entities=tuple(instantiate(Entity, r, ('operations',)) for r in data['entities']),
            attributes=tuple(instantiate(Attribute, r, ('targets',)) for r in data.get('attributes', [])),
            relations=tuple(instantiate(Relation, r, ('operations',)) for r in data.get('relations', [])),
            unresolved=tuple(data.get('unresolved', [])))

    def to_dict(self):
        data = asdict(self)
        # Preserve exact serialized schema for legacy plans when optional CARE spatial hints are unset.
        for entity in data['entities']:
            if entity.get('size_hint') is None:
                entity.pop('size_hint', None)
            if entity.get('position_hint') is None:
                entity.pop('position_hint', None)
        return json.loads(json.dumps(data, ensure_ascii=False, allow_nan=False))

    def search_descriptions(self):
        return [e.description + ''.join(' '+a.description for a in self.attributes
            if a.use == 'search_constraint' and e.id in a.targets) for e in self.entities]

    def graph(self):
        nodes = [{'id':e.id, 'kind':'entity', 'name':e.name, 'description':e.description}
                 for e in self.entities]
        nodes += [dict(asdict(a), kind='attribute') for a in self.attributes]
        edges = [dict(asdict(r), role='region_game') for r in self.relations]
        edges += [dict(subject=a.id, object=t, kind=a.use, role='concept_region_binding')
                  for a in self.attributes for t in a.targets]
        return dict(nodes=nodes, edges=edges, findings_asserted=False)


@dataclass(frozen=True)
class Action:
    kind: str
    entity: int = 0
    region: tuple | None = None
    amplitude: float = 1.
    exploration_level: int = 0

    def __post_init__(self):
        if self.kind not in {'STOP', 'UNDO', 'JOIN', 'LEAVE', 'REESTIMATE'}:
            raise ValueError('Unknown action')
        if self.kind not in {'STOP', 'UNDO'} and not (0 < self.amplitude <= 1):
            raise ValueError('Editing amplitude must lie in (0,1]')
        if isinstance(self.exploration_level,bool) or not isinstance(self.exploration_level,int) or self.exploration_level<0:
            raise ValueError('Exploration level must be a nonnegative integer')


@dataclass
class Evidence:
    id: str
    concept: str
    operation: str
    status: str
    value: object = None
    unit: str | None = None
    region_ids: list = field(default_factory=list)
    source: dict = field(default_factory=dict)
    reason: str | None = None

    def __post_init__(self):
        if self.status not in {'measured', 'provisional', 'uncalibrated', 'unavailable'}:
            raise ValueError('Unknown evidence status')
        if self.status == 'unavailable' and self.value is not None:
            raise ValueError('Unavailable evidence cannot assert a value')
        json.dumps(asdict(self), allow_nan=False)
