"""Load full checkpoints or portable local adapters without changing HF caching."""
import json
from pathlib import Path
from .paths import model_path


def checked_source(source):
    source=model_path(source)
    if Path(source).is_absolute() and not Path(source).is_dir():
        raise FileNotFoundError('Local model directory does not exist: '+source)
    return source


def load_pretrained(model_cls, source, **kwargs):
    source=checked_source(source)
    adapter_path=Path(source)/'adapter_config.json'
    if not adapter_path.is_file():return model_cls.from_pretrained(source,**kwargs)
    from peft import PeftModel
    adapter=json.loads(adapter_path.read_text())
    base=checked_source(model_path(adapter['base_model_name_or_path'],Path(source)))
    base_options=dict(kwargs)
    base_options.pop('revision',None)
    if adapter.get('revision'):base_options['revision']=adapter['revision']
    model=model_cls.from_pretrained(base,**base_options)
    return PeftModel.from_pretrained(model,source,is_trainable=False)
