"""Real CPU pipelines and saved stage references survive deployment moves."""
from copy import deepcopy
import json
from pathlib import Path
import shutil

import pytest
import yaml

from alignment_toolkit import Aligner,load_experiment
from alignment_toolkit.cli import main
from alignment_toolkit.evaluation import resolve_evaluation_model,load_evaluation_profile
from alignment_toolkit.paths import config_paths
from test_public_training import tiny


@pytest.mark.parametrize('method,adapter',[('sft',False),('dpo',False),('rlhf',False),('sft',True)])
def test_train_move_reload_and_evaluate(tiny,tmp_path,monkeypatch,capsys,method,adapter):
    import torch
    torch.set_num_threads(1)
    model,data=tiny
    project=tmp_path/'original deployment'
    (project/'models').mkdir(parents=True);(project/'data').mkdir();(project/'configs').mkdir()
    shutil.move(model,project/'models/base')
    shutil.move(data['source']['path'],project/'data/train.jsonl')
    dataset={'source':{'type':'json','path':'../data/train.jsonl','split':'train'}}
    options={'bf16':False,'max_length':32,'max_steps':1}
    if adapter:options['lora']={'r':2,'lora_alpha':4,'target_modules':['c_attn']}
    raw={'method':method,'model':'../models/base',
         'dataset':{role:deepcopy(dataset) for role in ('sft','preference','prompts')} if method=='rlhf' else dataset,
         'training':{'sft':options,'reward':options,'ppo':{'bf16':False,'total_episodes':2,'response_length':4}} if method=='rlhf' else options,
         'output_dir':'../outputs/run',
         'evaluation':{'profile':'local','model':{'stage':'ppo' if method=='rlhf' else method},
                       'suites':[{'name':'local','source':{'type':'json','path':'../data/train.jsonl','split':'train'},
                                  'prompt_field':'prompt','max_new_tokens':2,'batch_size':1}]}}
    if method=='dpo':raw['reference_model']='../models/base'
    if adapter:
        from alignment_toolkit.public_config import normalize
        raw=normalize(raw,project/'configs')
        raw['pipeline']['stages'][0]['training']['merge_lora']=False
        raw=config_paths(raw,project/'configs',portable=True)
    (project/'configs/train.yaml').write_text(yaml.safe_dump(raw))
    moved=tmp_path/'renamed deployment';project.rename(moved)
    unrelated=tmp_path/'elsewhere';unrelated.mkdir();monkeypatch.chdir(unrelated)
    for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS'):monkeypatch.setenv(key,'1')
    monkeypatch.setenv('USE_TF','0');monkeypatch.setenv('CUDA_VISIBLE_DEVICES','')
    path=moved/'configs/train.yaml'
    if method=='rlhf' or adapter:
        with Aligner(config=path) as aligner:
            result=aligner.train()
            assert len(result.stages)==(3 if method=='rlhf' else 1)
    else:assert main(['train','--config',str(path)])==0
    run=moved/'outputs/run'
    stages=['sft','reward_model','ppo'] if method=='rlhf' else [method]
    for name in stages:
        saved=yaml.safe_load((run/name/'training_config.yaml').read_text())
        assert not Path(saved['models']['base']['id']).is_absolute()
        assert saved['pipeline']['stages'][0]['input']['model']=='base'
        assert all(not Path(stage['training']['output_dir']).is_absolute() for stage in saved['pipeline']['stages'])
    final=tmp_path/'moved again';moved.rename(final);run=final/'outputs/run'
    for name in stages:
        spec=load_experiment(run/name/'training_config.yaml')
        assert spec.models['base']['id']==str(final/'models/base')
        for stage in spec.stages:assert stage.training['output_dir']==str(run/stage.stage_id)
    if method=='rlhf':
        for name,key,target in [('reward_model','model','sft'),('ppo','policy','sft'),('ppo','reward_model','reward_model'),('ppo','reference','sft')]:
            manifest=json.loads((run/name/'training_manifest.json').read_text())
            assert (run/name/manifest['inputs'][key]).resolve()==run/target
        from transformers import AutoModelForSequenceClassification
        reward=AutoModelForSequenceClassification.from_pretrained(run/'reward_model')
        assert reward.config.num_labels==1
    if adapter:
        config=json.loads((run/method/'adapter_config.json').read_text())
        assert not Path(config['base_model_name_or_path']).is_absolute()
        assert (run/method/config['base_model_name_or_path']).resolve()==final/'models/base'
    path=run/stages[-1]/'training_config.yaml'
    spec=load_experiment(path)
    assert resolve_evaluation_model(spec,path)[0]==str(run/stages[-1])
    capsys.readouterr()
    assert main(['evaluate','--config',str(path),'--max-samples','1'])==0
    report=json.loads(capsys.readouterr().out)
    assert report['suites'][0]['summary']['sample_count']==1


def test_registry_paths_have_independent_bases(tmp_path,monkeypatch):
    registry=tmp_path/'catalog';registry.mkdir()
    configs=tmp_path/'configs';configs.mkdir()
    definition={'kind':'instruction','source':{'type':'json','path':'./rows.jsonl','cache_dir':'./cache'}}
    (registry/'data.yaml').write_text(yaml.safe_dump({'datasets':{'train':definition}}))
    (registry/'eval.yaml').write_text(yaml.safe_dump({'profiles':{'local':{'suites':[{'name':'local','source':{'type':'json','path':'./questions.jsonl'}}]}}}))
    raw={'models':{'base':{'source':'local','id':'../models/base','cache_dir':'./model-cache','local_dir':'./downloads'}},
         'datasets':{'registry':'../catalog/data.yaml'},
         'pipeline':{'name':'run','stages':[{'id':'sft','method':'sft','model':'base','dataset':'train'}]},
         'output':{'root':'../outputs'},'evaluation':{'registry':'../catalog/eval.yaml','profile':'local'}}
    path=configs/'train.yaml';path.write_text(yaml.safe_dump(raw))
    monkeypatch.chdir(tmp_path.parent)
    spec=load_experiment(path)
    source=spec.raw['resolved_datasets']['train']['source']
    assert source['path']==str(registry/'rows.jsonl') and source['cache_dir']==str(registry/'cache')
    assert spec.models['base']['cache_dir']==str(configs/'model-cache')
    assert spec.models['base']['local_dir']==str(configs/'downloads')
    assert load_evaluation_profile(path)['suites'][0]['source']['path']==str(registry/'questions.jsonl')


def test_python_path_overrides_use_creation_directory(tmp_path,monkeypatch):
    configs=tmp_path/'configs';configs.mkdir();caller=tmp_path/'caller';caller.mkdir()
    path=configs/'train.yaml'
    path.write_text(yaml.safe_dump({'method':'sft','model':'../base','dataset':{'source':{'type':'json','path':'./yaml.jsonl'}},'output_dir':'./yaml-out'}))
    monkeypatch.chdir(caller)
    with Aligner(config=path,dataset={'source':{'type':'json','path':'./explicit.jsonl'}},output_dir='./python-out') as aligner:
        assert aligner.config['models']['base']['id']==str(tmp_path/'base')
        assert aligner.config['resolved_datasets']['sft']['source']['path']==str(caller/'explicit.jsonl')
        monkeypatch.chdir(tmp_path)
        assert Path(aligner.config['output']['root'])/aligner.validate().name==caller/'python-out'
        aligner.save_config(tmp_path/'saved/config.yaml')
        assert load_experiment(tmp_path/'saved/config.yaml').raw==aligner.config


def test_web_and_hub_local_data_do_not_depend_on_cwd(tmp_path,monkeypatch):
    from test_console import server
    from alignment_toolkit import hub_adapter
    root=Path(__file__).resolve().parents[1]
    monkeypatch.chdir(tmp_path)
    config=server.build_training_config({'model_source':'local','model':'./models/base',
        'datasets':{'sft':{'type':'json','path':'examples/data/instruction.jsonl'}},'output_auto':False,'output_root':'./outputs/web'},'test')
    assert config['models']['base']['id']==str(root/'models/base')
    assert config['datasets']['sft']['source']['path']==str(root/'examples/data/instruction.jsonl')
    source=hub_adapter._dataset_ref('train','instruction','examples/data/instruction.jsonl','train')
    assert source['source']['path']==config['datasets']['sft']['source']['path']


def test_missing_explicit_local_model_never_downloads(tmp_path,monkeypatch):
    from alignment_toolkit.model_loading import checked_source
    monkeypatch.chdir(tmp_path)
    with pytest.raises(FileNotFoundError):checked_source('./missing/model')
    assert checked_source('Org/Model')=='Org/Model'


@pytest.mark.parametrize('integrated',[False,True])
def test_http_path_preview_model_scan_and_concurrent_validation(tmp_path,monkeypatch,integrated):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Thread
    from urllib.request import ProxyHandler,Request,build_opener
    from test_console import server
    root=tmp_path/'renamed toolkit';root.mkdir()
    if integrated:(tmp_path/'hub').mkdir()
    directory=(tmp_path if integrated else root)/'models/org/local'
    directory.mkdir(parents=True);(directory/'config.json').write_text('{"model_type":"test"}')
    (directory/'tokenizer_config.json').write_text('{}')
    monkeypatch.setattr(server,'PROJECT_ROOT',root)
    monkeypatch.chdir(tmp_path)
    http=server.ThreadingHTTPServer(('127.0.0.1',0),server.Handler)
    thread=Thread(target=http.serve_forever,daemon=True);thread.start()
    base=f'http://127.0.0.1:{http.server_port}'
    def call(endpoint,payload=None):
        request=Request(base+endpoint,data=json.dumps(payload).encode() if payload else None,
                        headers={'Content-Type':'application/json'})
        with build_opener(ProxyHandler({})).open(request) as response:return json.load(response)
    payload={'workflow':'sft','model_source':'local',
             'model':'../models/org/local' if integrated else './models/org/local'}
    try:
        assert str(directory) in [model['path'] for model in call('/api/models/local')]
        assert call('/api/train/paths',payload)['model_entry']['path']==str(directory)
        with ThreadPoolExecutor(max_workers=2) as pool:
            results=list(pool.map(lambda method:call('/api/train/validate',{**payload,'workflow':method}),['sft','dpo']))
        assert [item['stages'] for item in results]==[['sft'],['dpo']]
        assert results[0]['config_path']!=results[1]['config_path']
        assert all(Path(item['config_path']).parent==root/'.runs' for item in results)
    finally:http.shutdown();http.server_close();thread.join()


def test_shipped_yaml_output_locations_are_portable(tmp_path,monkeypatch):
    root=Path(__file__).resolve().parents[1]
    monkeypatch.chdir(tmp_path)
    for folder in ('examples','docs/book_practice','configs/experiments'):
        for path in (root/folder).rglob('*.yaml'):
            spec=load_experiment(path)
            assert Path(spec.output['root']).is_relative_to(root),path
            for definition in spec.raw['resolved_datasets'].values():
                source=definition['source']
                if source.get('type')=='json':assert Path(source['path']).is_file(),path
