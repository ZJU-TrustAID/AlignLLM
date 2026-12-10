"""Real local CPU trainer smoke tests. No model downloads or GPU use."""
import json
from pathlib import Path
import pytest

from alignment_toolkit import Aligner,SFTConfig,DPOConfig,TrainingCancelled


@pytest.fixture
def tiny(tmp_path):
    pytest.importorskip('trl');pytest.importorskip('peft')
    import torch
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import GPT2Config,GPT2LMHeadModel,PreTrainedTokenizerFast
    path=tmp_path/'model'
    vocab={word:i for i,word in enumerate(['[PAD]','[UNK]','[EOS]','Hello','world','Good','Bad','Question','Answer',':'])}
    backend=Tokenizer(WordLevel(vocab,unk_token='[UNK]'));backend.pre_tokenizer=Whitespace()
    tokenizer=PreTrainedTokenizerFast(tokenizer_object=backend,pad_token='[PAD]',unk_token='[UNK]',eos_token='[EOS]')
    tokenizer.chat_template="{% for message in messages %}{{ message['role'] + ': ' + message['content'] + '\\n' }}{% endfor %}"
    model=GPT2LMHeadModel(GPT2Config(vocab_size=len(vocab),n_embd=16,n_layer=1,n_head=2,n_positions=64,eos_token_id=2,pad_token_id=0))
    model.save_pretrained(path);tokenizer.save_pretrained(path)
    data=tmp_path/'train.jsonl';data.write_text('\n'.join(json.dumps({'prompt':'Hello','completion':'world','chosen':'Good','rejected':'Bad','text':'Hello world'}) for _ in range(4)))
    return str(path),{'source':{'type':'json','path':str(data),'split':'train'}}


@pytest.mark.parametrize('method',['sft','dpo'])
def test_real_owned_worker_training(tiny,tmp_path,method,monkeypatch):
    model,data=tiny
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES','');monkeypatch.setenv('USE_TF','0');monkeypatch.setenv('OMP_NUM_THREADS','1');monkeypatch.setenv('MKL_NUM_THREADS','1')
    config=(SFTConfig if method=='sft' else DPOConfig)(bf16=False,max_length=32,max_steps=1)
    events=[]
    with Aligner(method=method,model=model,dataset=data,training=config,output_dir=tmp_path/method) as aligner:
        result=aligner.train(on_event=events.append)
        assert Path(result.model_path,'config.json').is_file()
        assert events and Path(result.config_path).is_file()
        import yaml
        assert Path(result.config_path).parent==Path(result.model_path)
        assert Path(result.log_path).parent==Path(result.model_path)
        saved=yaml.safe_load(Path(result.config_path).read_text())
        assert saved['pipeline']['stages'][0]['training']['learning_rate']==config.learning_rate
        trainer=json.loads((Path(result.model_path)/'trainer_config.json').read_text())
        assert trainer['learning_rate']==config.learning_rate
        manifest=json.loads((Path(result.model_path)/'training_manifest.json').read_text())
        assert manifest['status']=='succeeded'
        assert (Path(result.model_path)/manifest['inputs']['model']['id']).resolve()==Path(model)
        assert aligner._process is None
        assert str(result).startswith('Training complete\nModel artifacts: ')
    assert len(result.stages)==1


def test_cancel_and_callback_failure_cleanup(tiny,tmp_path,monkeypatch):
    model,data=tiny;monkeypatch.setenv('CUDA_VISIBLE_DEVICES','');monkeypatch.setenv('USE_TF','0')
    aligner=Aligner(method='sft',model=model,dataset=data,training=SFTConfig(bf16=False,max_steps=1),output_dir=tmp_path/'out')
    pids=[]
    def cancel(event):pids.append(aligner._process.pid);aligner.cancel()
    with pytest.raises(TrainingCancelled):aligner.train(on_event=cancel)
    assert pids and all(not Path('/proc',str(pid)).exists() for pid in pids)
    assert aligner._process is None
    with pytest.raises(RuntimeError,match='callback'):
        aligner.train(on_event=lambda event:(_ for _ in ()).throw(RuntimeError('callback')))
    assert aligner._process is None


def test_real_rlhf_three_stage_pipeline(tiny,tmp_path,monkeypatch):
    from alignment_toolkit import RLHFConfig,RewardModelConfig,PPOConfig
    model,data=tiny
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES','');monkeypatch.setenv('USE_TF','0');monkeypatch.setenv('OMP_NUM_THREADS','1');monkeypatch.setenv('MKL_NUM_THREADS','1')
    options=RLHFConfig(sft=SFTConfig(bf16=False,max_length=32,max_steps=1),
        reward=RewardModelConfig(bf16=False,max_length=32,max_steps=1),
        ppo=PPOConfig(bf16=False,total_episodes=2,response_length=4))
    a=Aligner(method='rlhf',model=model,dataset={'sft':data,'preference':data,'prompts':data},training=options,output_dir=tmp_path/'rlhf')
    result=a.train()
    assert [s['stage'] for s in result.stages]==['sft','reward_model','ppo']
    assert all(Path(s['model_path'],'config.json').is_file() for s in result.stages)
    manifests={s['stage']:json.loads(Path(s['manifest_path']).read_text()) for s in result.stages}
    paths={s['stage']:s['model_path'] for s in result.stages}
    assert (Path(paths['reward_model'])/manifests['reward_model']['inputs']['model']).resolve()==Path(paths['sft'])
    assert (Path(paths['ppo'])/manifests['ppo']['inputs']['policy']).resolve()==Path(paths['sft'])
    assert (Path(paths['ppo'])/manifests['ppo']['inputs']['reward_model']).resolve()==Path(paths['reward_model'])
    assert (Path(paths['ppo'])/manifests['ppo']['inputs']['reference']).resolve()==Path(paths['sft'])
    assert all(m['status']=='succeeded' for m in manifests.values())
    assert Path(result.config_path).parent==Path(paths['ppo'])
