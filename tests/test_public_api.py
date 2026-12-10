from copy import deepcopy
from pathlib import Path
import json
import os
import subprocess
import sys
import pytest
import yaml
from alignment_toolkit import Aligner,SFTConfig,DPOConfig,RLHFConfig,RewardModelConfig,PPOConfig,load_experiment


def test_explicit_method_and_wrong_config():
    with pytest.raises(ValueError,match='method is required'):Aligner(model='Org/Model')
    with pytest.raises(ValueError,match='DPOConfig'):Aligner(method='dpo',model='Org/Model',training=SFTConfig())
    with pytest.raises(ValueError,match='instruction'):Aligner(method='sft',model='Org/Model',dataset='ultrafeedback_dpo')


def test_public_yaml_and_objects_are_equivalent(tmp_path):
    cfg={'method':'dpo','model':'Org/Model','dataset':'ultrafeedback_dpo','training':{'beta':.2,'learning_rate':1e-5},'gpus':[4,5]}
    left=Aligner(config=cfg).config
    right=Aligner(method='dpo',model='Org/Model',dataset='ultrafeedback_dpo',training=DPOConfig(beta=.2,learning_rate=1e-5),gpus=[4,5]).config
    assert left==right
    p=tmp_path/'saved.yaml';Aligner(config=cfg).save_config(p)
    assert Aligner(config=p).config==left
    overridden=Aligner(config=p,training=DPOConfig(),gpus=[])
    assert overridden.config['pipeline']['stages'][0]['training']['beta']==.1
    assert overridden.config['gpus']==[]
    with pytest.raises(ValueError,match='conflicts'):Aligner(config=p,method='sft')


def test_rlhf_has_independent_parameters_and_artifact_links():
    a=Aligner(method='rlhf',model='Org/Model',training=RLHFConfig(
        sft=SFTConfig(learning_rate=1e-5),reward=RewardModelConfig(learning_rate=2e-5),ppo=PPOConfig(learning_rate=3e-5)))
    stages=a.validate().stages
    assert [s.method for s in stages]==['sft','reward_model','ppo']
    assert [s.training['learning_rate'] for s in stages]==[1e-5,2e-5,3e-5]
    assert stages[1].input=={'model':'sft'}
    assert stages[2].input=={'policy':'sft','reward_model':'reward_model'}
    assert not stages[1].training.get('merge_lora') and not stages[2].training.get('merge_lora')
    assert 'local_dir' not in a.config['models']['base']


def test_pipeline_yaml_override_preserves_unrelated_settings():
    config=Aligner(method='rlhf',model='Org/Model').config
    config['models']['base']['revision']='tag'
    config['pipeline']['stages'][0]['training']['learning_rate']=.004
    a=Aligner(config=config,training=RLHFConfig(ppo=PPOConfig(kl_coef=0)),gpus=[5])
    assert a.config['models']['base']['revision']=='tag'
    assert a.config['pipeline']['stages'][0]['training']['learning_rate']==.004
    assert a.config['pipeline']['stages'][2]['training']['kl_coef']==0


@pytest.mark.parametrize('kwargs',[{'learning_rate':0},{'epochs':float('nan')},{'batch_size':0},{'bf16':True,'fp16':True}])
def test_invalid_sft_config(kwargs):
    with pytest.raises(ValueError):SFTConfig(**kwargs)


def test_train_cli_only_yaml():
    env={**os.environ,'PYTHONPATH':str(Path(__file__).resolve().parents[1]/'src')}
    result=subprocess.run([sys.executable,'-m','alignment_toolkit.cli','train','--config','unused','--model','Org/Other'],env=env,capture_output=True,text=True)
    assert result.returncode==2 and 'unrecognized arguments' in result.stderr


def test_partial_rlhf_override_keeps_public_yaml_stages():
    config={'method':'rlhf','model':'Org/Model','training':{
        'sft':{'learning_rate':.004},'reward':{'learning_rate':.005},'ppo':{'learning_rate':.006}}}
    a=Aligner(config=config,training=RLHFConfig(ppo=PPOConfig(learning_rate=.007)))
    assert [s.training['learning_rate'] for s in a.validate().stages]==[.004,.005,.007]


def test_local_paths_survive_saved_config_and_worker_directory(tmp_path):
    folder=tmp_path/'experiment';folder.mkdir()
    config={'method':'sft','model':'./model','dataset':{'source':{'type':'json','path':'data.json','split':'train'}}}
    path=folder/'config.yaml';path.write_text(yaml.safe_dump(config))
    a=Aligner(config=path)
    assert a.config['models']['base']['id']==str(folder/'model')
    assert next(iter(a.config['resolved_datasets'].values()))['source']['path']==str(folder/'data.json')
    saved=tmp_path/'elsewhere.yaml';a.save_config(saved)
    assert Aligner(config=saved).config['models']==a.config['models']


def test_output_collision_rejected_before_imports_or_loading(tmp_path):
    from alignment_toolkit import TRLRunner
    a=Aligner(method='sft',model='Org/Model',output_dir=tmp_path/'out')
    destination=tmp_path/'out/sft';destination.mkdir(parents=True);(destination/'keep').write_text('preserve')
    with pytest.raises(FileExistsError):TRLRunner().run(a.validate())
    assert (destination/'keep').read_text()=='preserve'


def test_native_registry_yaml_becomes_self_contained(tmp_path,monkeypatch):
    root=Path(__file__).resolve().parents[1]
    a=Aligner(config=root/'configs/experiments/sft.yaml')
    assert 'registry' not in a.config['datasets']
    saved=tmp_path/'saved.yaml';a.save_config(saved)
    monkeypatch.chdir(tmp_path)
    assert Aligner(config=saved).config==a.config
