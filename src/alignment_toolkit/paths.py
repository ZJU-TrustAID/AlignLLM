"""Paths have an explicit entry-point base; stage IDs and Hub IDs stay logical."""
from copy import deepcopy
import os
from pathlib import Path


def local_path(value, base=None):
    path = Path(value).expanduser()
    return (path if path.is_absolute() else Path(base or Path.cwd()) / path).resolve()


def model_path(value, base=None):
    value = str(value)
    return str(local_path(value, base)) if value.startswith(('/', '.', '~')) or local_path(value, base).exists() else value


def config_paths(config, base, *, portable=False):
    result = deepcopy(config)
    base = Path(base).resolve()
    def disk(mapping, key):
        if not isinstance(mapping, dict) or not mapping.get(key):return
        path = local_path(mapping[key], base)
        relative = os.path.relpath(path, base)
        mapping[key] = (relative if relative.startswith('.') else './' + relative) if portable else str(path)
    def model(mapping):
        if not isinstance(mapping, dict):return
        if mapping.get('source') == 'local':disk(mapping, 'id')
        for key in ('cache_dir','local_dir'):disk(mapping,key)
    def source(mapping):
        if not isinstance(mapping, dict):return
        if mapping.get('type') == 'json':disk(mapping,'path')
        disk(mapping,'cache_dir')
    for mapping in (result.get('models') or {}).values():model(mapping)
    for key in ('datasets','resolved_datasets'):
        definitions=result.get(key)
        if isinstance(definitions,dict):
            disk(definitions,'registry')
            for definition in definitions.values():
                if isinstance(definition,dict):source(definition.get('source'))
    for stage in (result.get('pipeline') or {}).get('stages',[]):
        for key in ('output_dir','logging_dir'):disk(stage.get('training'),key)
    disk(result.get('output'),'root')
    evaluation=result.get('evaluation')
    if isinstance(evaluation,dict):
        disk(evaluation,'registry')
        selection=evaluation.get('model')
        if isinstance(selection,str):evaluation['model']=selection={'path':selection}
        disk(selection,'path')
        for suite in evaluation.get('suites') or []:source(suite.get('source'))
    return result


def manifest_paths(manifest, base):
    """Portable stage records, with runtime trainer settings kept separately."""
    result=deepcopy(manifest)
    def relative(value):
        path=Path(str(value))
        if not path.is_absolute():return value
        text=os.path.relpath(path,base)
        return text if text.startswith('.') else './'+text
    for key in ('model_path','config_path','trainer_config_path'):
        if result.get(key):result[key]=relative(result[key])
    for key in ('output_dir','logging_dir'):
        if result.get('training',{}).get(key):result['training'][key]=relative(result['training'][key])
    for model in result.get('original_models',{}).values():
        if not isinstance(model,dict):continue
        for key in ('id','local_dir','cache_dir'):
            if model.get(key):model[key]=relative(model[key])
    def input_path(value):
        if isinstance(value,str):return relative(value)
        if isinstance(value,dict):return {key:input_path(item) for key,item in value.items()}
        return value
    result['inputs']=input_path(result.get('inputs',{}))
    source=(result.get('dataset') or {}).get('source') or {}
    for key in ('path','cache_dir'):
        if source.get(key):source[key]=relative(source[key])
    return result
