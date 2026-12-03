from attrs_gen.configs.base import DatasetReader, DatasetSpec
from attrs_gen.configs import cub

REGISTRY = {cub.SPEC.name: cub.SPEC}


def get_spec(name):
    try:
        return REGISTRY[name]
    except KeyError:
        raise ValueError(f"Unknown dataset {name!r}; registered: {sorted(REGISTRY)}")
