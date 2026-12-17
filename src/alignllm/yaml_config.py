"""YAML-backed, field-level overrides for the public alignment API."""
from copy import deepcopy
from pathlib import Path

from .config import load_yaml
from .paths import config_paths, local_path
from .public_config import model_ref


def _merge(base, overrides):
    result = deepcopy(base)
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _merge(result[key], value)
        else:
            result[key] = deepcopy(value)
    return result


class Config:
    """Read YAML once and merge explicit overrides before stage defaults apply.

    Nested mappings merge by key. Lists, scalars and None replace the YAML
    value. Paths supplied in Python are relative to the caller's directory.
    """

    def __init__(self, yaml_path: str | Path, **overrides):
        self.yaml_path = Path(yaml_path).expanduser().resolve()
        base = load_yaml(self.yaml_path)
        cwd = Path.cwd()
        if 'pipeline' in base:
            public = overrides.keys() & {'method', 'model', 'dataset', 'training', 'reference_model', 'output_dir'}
            if public:
                raise ValueError("Use the public method YAML for overrides " + ", ".join(sorted(public)))
        for key in ('model', 'reference_model'):
            if key not in overrides or overrides[key] is None:
                continue
            value = overrides[key]
            if isinstance(value, str):
                overrides[key] = model_ref(value, cwd)
                base.pop(key, None)
            else:
                if isinstance(base.get(key), str):
                    base[key] = model_ref(base[key], self.yaml_path.parent)
                ref = model_ref(value, cwd)
                if 'id' in ref and 'source' not in ref and (base.get(key) or {}).get('source') == 'local':
                    ref['source'] = 'local'
                overrides[key] = ref
            refs = config_paths({'models': {key: overrides[key]}}, cwd)
            overrides[key] = refs['models'][key]
        if isinstance(overrides.get('dataset'), dict):
            dataset = deepcopy(overrides['dataset'])
            # Partial JSON source overrides can omit the inherited type.
            items = dataset.values() if base.get("method") == "rlhf" else [dataset]
            for item in items:
                source = item.get("source") if isinstance(item, dict) else None
                if isinstance(source, dict) and source.get("path"):
                    source["path"] = str(local_path(source["path"], cwd))
            if base.get('method') == 'rlhf':
                overrides['dataset'] = config_paths({'datasets': dataset}, cwd)['datasets']
            else:
                overrides['dataset'] = config_paths({'datasets': {'data': dataset}}, cwd)['datasets']['data']
        if 'output_dir' in overrides:
            overrides['output_dir'] = str(local_path(overrides['output_dir'], cwd))
        self._values = _merge(base, config_paths(overrides, cwd))

    def to_dict(self) -> dict:
        """Return an independent copy before trainer normalization."""
        return deepcopy(self._values)
