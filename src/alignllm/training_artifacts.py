"""Durable records of effective configuration and stage input/output paths."""
from copy import deepcopy
from enum import Enum
import json
import os
from pathlib import Path
import tempfile


def _atomic_text(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix='.' + path.name, dir=path.parent)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as handle:
            handle.write(text)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _json_value(value):
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, (set, frozenset)):
        return sorted(value)
    return str(value)


class StageArtifacts:
    def __init__(self, spec, stage, output_dir, *, original_models, inputs):
        self.directory = Path(output_dir)
        self.config = deepcopy(spec.raw)
        self.config['models'] = deepcopy(spec.models)
        self.manifest = {
            'schema_version': 1,
            'pipeline': spec.name,
            'stage': stage.stage_id,
            'method': stage.method,
            'status': 'running',
            'model_path': str(self.directory),
            'config_path': str(self.directory / 'training_config.yaml'),
            'original_models': deepcopy(original_models),
            'inputs': deepcopy(inputs),
            'dataset': deepcopy(spec.raw['resolved_datasets'][stage.dataset]),
            'training': deepcopy(stage.training),
        }

    def __enter__(self):
        import yaml
        from .paths import config_paths
        _atomic_text(self.directory / 'training_config.yaml', yaml.safe_dump(
            config_paths(self.config,self.directory,portable=True), sort_keys=False, allow_unicode=True))
        self._save()
        return self

    def record_trainer(self, args):
        _atomic_text(self.directory / 'trainer_config.json', json.dumps(args.to_dict(), indent=2, ensure_ascii=False, default=_json_value) + '\n')
        self.manifest['trainer_config_path'] = str(self.directory / 'trainer_config.json')
        self._save()

    def record_lora(self, peft_config, *, adapter_disabled, merge_lora):
        self.manifest['lora'] = peft_config.to_dict() if peft_config is not None else None
        self.manifest['adapter_disabled'] = adapter_disabled
        self.manifest['merge_lora'] = merge_lora
        self._save()

    def complete(self, artifact):
        self.manifest.update(status='succeeded', model_path=artifact['model_path'])
        self._save()

    def _save(self):
        from .paths import manifest_paths
        _atomic_text(self.directory / 'training_manifest.json', json.dumps(
            manifest_paths(self.manifest,self.directory), indent=2, ensure_ascii=False, default=_json_value) + '\n')

    def __exit__(self, kind, error, traceback):
        if error is not None:
            self.manifest.update(status='interrupted' if isinstance(error, KeyboardInterrupt) else 'failed', error=str(error))
            self._save()
        return False
