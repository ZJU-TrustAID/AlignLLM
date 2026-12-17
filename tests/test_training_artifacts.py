"""Durable effective configurations and independently runnable Python examples."""
from copy import deepcopy
import json
from pathlib import Path
import runpy
from types import SimpleNamespace

import pytest
import yaml

from alignllm import Aligner, SFTConfig
from alignllm import output_paths, trl_runner


@pytest.mark.parametrize('name,method',[('train_sft.py','sft'),('train_dpo.py','dpo'),('train_rlhf.py','rlhf')])
def test_python_examples_need_no_arguments_and_close(monkeypatch,name,method):
    import alignllm
    path=Path(__file__).parents[1]/'examples'/name
    calls=[]
    class ExampleAligner:
        def __init__(self,**kwargs):
            config = kwargs['config']
            assert isinstance(config, alignllm.Config)
            assert config.yaml_path == path.with_suffix('.yaml')
            resolved = Aligner(config=config)
            assert resolved.method == method
            assert resolved.config['gpus'] == [4, 5]
            assert all(stage.training['lora'] for stage in resolved.validate().stages)
            calls.append('init')
        def __enter__(self):return self
        def __exit__(self,*args):self.close()
        def train(self,**kwargs):calls.append('train');return SimpleNamespace(model_path='model')
        def close(self):calls.append('close')
    monkeypatch.setattr(alignllm,'Aligner',ExampleAligner)
    runpy.run_path(str(path),run_name='__main__')
    assert calls==['init','train','close']
    def fail(self,**kwargs):raise RuntimeError('example failure')
    monkeypatch.setattr(ExampleAligner,'train',fail)
    with pytest.raises(RuntimeError,match='example failure'):runpy.run_path(str(path),run_name='__main__')
    assert calls[-1]=='close'


@pytest.mark.parametrize('error,status',[(ValueError('dataset unavailable'),'failed'),(KeyboardInterrupt(),'interrupted')])
def test_failure_records_effective_models_without_mutating_requested_config(monkeypatch,tmp_path,error,status):
    base=tmp_path/'cached-model'
    aligner=Aligner(method='sft',model='Org/Model',training=SFTConfig(learning_rate=3e-6,bf16=False),output_dir=tmp_path/'run')
    original=deepcopy(aligner.config)
    monkeypatch.setattr(output_paths,'materialize_models',lambda models:{'base':{'source':'local','id':str(base)}})
    def fail(*args,**kwargs):raise error
    monkeypatch.setattr(trl_runner,'load_dataset_from_definition',fail)
    runner=trl_runner.TRLRunner()
    with pytest.raises(type(error)):runner.run(aligner.validate())
    path=tmp_path/'run/sft'
    from alignllm import load_experiment
    config=load_experiment(path/'training_config.yaml').raw
    manifest=json.loads((path/'training_manifest.json').read_text())
    assert config['models']['base']['id']==str(base)
    assert config['pipeline']['stages'][0]['training']['learning_rate']==3e-6
    assert config['pipeline']['stages'][0]['training']['output_dir']==str(path)
    assert manifest['original_models']==original['models']
    assert manifest['status']==status
    assert aligner.config==original
    assert runner._stage_record is None


def test_ppo_full_reference_uses_sft_policy_not_original_base(monkeypatch,tmp_path):
    from alignllm import RLHFConfig
    aligner=Aligner(method='rlhf',model='Org/Base',training=RLHFConfig())
    spec=aligner.validate();stage=spec.stages[-1]
    artifacts={'sft':{'model_path':str(tmp_path/'sft')},'reward_model':{'model_path':str(tmp_path/'reward_model')}}
    runner=trl_runner.TRLRunner();loads=[];captured={}
    monkeypatch.setattr(trl_runner,'load_tokenizer',lambda *a,**k:None)
    monkeypatch.setattr(trl_runner,'prepare_prompt_dataset',lambda *a,**k:None)
    monkeypatch.setattr(trl_runner,'make_training_args',lambda *a,**k:None)
    monkeypatch.setattr(trl_runner,'load_causal_model',lambda _,ref,**kwargs:(loads.append(ref) or ref))
    monkeypatch.setattr(trl_runner,'load_reward_model',lambda _,ref,**kwargs:ref)
    monkeypatch.setattr(trl_runner,'save_trained_model',lambda *a,**k:None)
    def trainer(**kwargs):captured.update(kwargs);return SimpleNamespace(train=lambda:None)
    runner._run_ppo(spec,stage,None,tmp_path/'ppo',{},artifacts,None,None,None,None,trainer,None,False,False)
    assert loads==[str(tmp_path/'sft'),str(tmp_path/'sft')]
    assert captured['reward_model']==str(tmp_path/'reward_model')
    assert captured['ref_model']==str(tmp_path/'sft')
    assert runner._recorded_inputs(spec,stage,artifacts)['reference']==str(tmp_path/'sft')


def test_overwrite_cannot_remove_explicit_hf_snapshot_before_loading(tmp_path):
    from alignllm import resolve_experiment
    cache=tmp_path/'cached-model';cache.mkdir();marker=cache/'keep';marker.write_text('weights')
    aligner=Aligner(method='sft',model={'source':'huggingface','id':'Org/Model','local_dir':str(cache)})
    config=aligner.config
    config['output']['collision']='overwrite'
    config['pipeline']['stages'][0]['training']['output_dir']=str(cache)
    with pytest.raises(ValueError,match='input model'):
        trl_runner.TRLRunner().run(resolve_experiment(config))
    assert marker.read_text()=='weights'
