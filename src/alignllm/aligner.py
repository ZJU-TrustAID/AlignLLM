"""Configuration-first public facade with an owned training process."""
from copy import deepcopy
from dataclasses import dataclass
import json
import os
from pathlib import Path
import signal
import shutil
import subprocess
import sys
import tempfile
import threading
from .yaml_config import Config
from .public_config import UNSET,normalize,model_ref,infer_method,training_config,gpu_ids

_PROCESS_TYPE=subprocess.Popen


class TrainingCancelled(RuntimeError):
    pass


@dataclass(frozen=True)
class TrainingResult:
    model_path: str
    stages: tuple
    config_path: str
    log_path: str
    status: str='succeeded'
    def __str__(self):return 'Training complete\nModel artifacts: '+self.model_path


class Aligner:
    """Explicit arguments > YAML > defaults. Stage objects replace stage settings."""
    def __init__(self,config=None,*,method=UNSET,model=UNSET,dataset=UNSET,training=UNSET,
                 gpus=UNSET,output_dir=UNSET,reference_model=UNSET):
        from .config import load_yaml,resolve_experiment
        from .paths import config_paths
        caller=Path.cwd()
        if isinstance(config, Config):
            self._path = config.yaml_path
            raw = config.to_dict()
        elif isinstance(config,(str,Path)):
            self._path=Path(config).expanduser().resolve();raw=load_yaml(self._path)
        elif config is None or isinstance(config,dict):
            self._path=Path.cwd()/'<memory>';raw=deepcopy(config or {})
        else:raise TypeError('config must be a Config, YAML path or mapping')
        if model is not UNSET:
            model=config_paths({'models':{'base':model_ref(model)}},caller)['models']['base']
        if reference_model is not UNSET:
            reference_model=config_paths({'models':{'base':model_ref(reference_model)}},caller)['models']['base']
        if dataset is not UNSET and isinstance(dataset,dict):
            if 'source' in dataset:
                dataset=config_paths({'datasets':{'data':dataset}},caller)['datasets']['data']
            else:
                dataset=config_paths({'datasets':dataset},caller)['datasets']
        if 'pipeline' in raw:
            previous=infer_method(raw['pipeline']['stages'])
            selected=previous if method is UNSET else method
            if selected!=previous:raise ValueError('Explicit method conflicts with YAML pipeline; provide a matching configuration')
            if training is not UNSET:
                values=training_config(training,selected)
                options=[values.sft,values.reward,values.ppo] if selected=='rlhf' else [values]
                for stage,option in zip(raw['pipeline']['stages'],options):
                    if option is None:continue
                    stage['training']=option.to_dict()
                    if option.lora:stage['training']['merge_lora']=True
            if model is not UNSET:
                base=next(iter(raw.get('models',{})),None)
                if base is None:raise ValueError('YAML has no base model')
                raw['models'][base]=model_ref(model)
            if reference_model is not UNSET:
                if selected!='dpo':raise ValueError('reference_model applies to DPO only')
                raw['models']['reference']=model_ref(reference_model)
                raw['pipeline']['stages'][0].setdefault('input',{})['reference']='reference'
            if dataset is not UNSET:
                probe=normalize({'method':selected,'model':'unused/model','dataset':dataset})
                raw['datasets']=probe['datasets']
                for stage,replacement in zip(raw['pipeline']['stages'],probe['pipeline']['stages']):stage['dataset']=replacement['dataset']
        else:
            if training is not UNSET and getattr(training,'method',None)=='rlhf' and raw.get('method')=='rlhf' and 'training' in raw:
                from .configs import RLHFConfig
                previous=training_config(raw['training'],'rlhf')
                training=RLHFConfig(sft=training.sft if training.sft is not None else previous.sft,
                                    reward=training.reward if training.reward is not None else previous.reward,
                                    ppo=training.ppo if training.ppo is not None else previous.ppo)
            for key,value in [('method',method),('model',model),('dataset',dataset),('training',training),('reference_model',reference_model)]:
                if value is not UNSET:raw[key]=value
            if 'method' not in raw:raise ValueError('method is required: sft, dpo or rlhf')
            raw=normalize(raw,self._path.parent)
        if gpus is not UNSET:raw['gpus']=gpu_ids(gpus)
        if output_dir is not UNSET:
            path=Path(output_dir).expanduser().resolve()
            raw.setdefault('output',{})['root']=str(path.parent);raw['pipeline']['name']=path.name
            for stage in raw['pipeline']['stages']:stage['training'].pop('output_dir',None)
        self._raw=raw
        self._spec=resolve_experiment(raw,config_path=self._path)
        self.method=infer_method(raw['pipeline']['stages'])
        self._lock=threading.Lock();self._running=False;self._process=None;self._closed=False
        self._cancel=threading.Event()

    @property
    def config(self):return deepcopy(self._spec.raw)

    def validate(self):return self._spec

    def save_config(self,path):
        import yaml
        from .paths import config_paths
        path=Path(path).expanduser().resolve();path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text(yaml.safe_dump(config_paths(self.config,path.parent,portable=True),sort_keys=False,allow_unicode=True),encoding='utf-8')

    @staticmethod
    def _stop(process):
        if not isinstance(process,_PROCESS_TYPE):return
        try:os.killpg(process.pid,signal.SIGTERM)
        except ProcessLookupError:pass
        try:process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            try:os.killpg(process.pid,signal.SIGKILL)
            except ProcessLookupError:pass
            process.wait(timeout=5)
        try:os.killpg(process.pid,signal.SIGKILL)
        except ProcessLookupError:pass

    def cancel(self):
        with self._lock:
            if not self._running:return
            self._cancel.set();process=self._process
        self._stop(process)

    def close(self):self.cancel();self._closed=True
    def __enter__(self):
        if self._closed:raise RuntimeError('Aligner is closed')
        return self
    def __exit__(self,*exc):self.close()

    def train(self,*,on_event=None):
        import yaml
        with self._lock:
            if self._closed:raise RuntimeError('Aligner is closed')
            if self._running:raise BlockingIOError('Training is already running')
            self._running=True;self._cancel.clear()
        process=None
        try:
            task=Path(tempfile.mkdtemp(prefix='alignment-training-'))
            path=task/'training.yaml';log=task/'train.log';result_path=task/'result.json'
            path.write_text(yaml.safe_dump(self.config,sort_keys=False,allow_unicode=True),encoding='utf-8')
            env={**os.environ,'PYTHONUNBUFFERED':'1','ALIGNMENT_RESULT_FILE':str(result_path)}
            env['PYTHONPATH']=str(Path(__file__).resolve().parents[1])+os.pathsep+env.get('PYTHONPATH','')
            ids=self.config.get('gpus',[])
            if ids:env['CUDA_VISIBLE_DEVICES']=','.join(map(str,ids))
            with self._lock:
                if self._cancel.is_set():raise TrainingCancelled('Training cancelled')
                process=subprocess.Popen([sys.executable,'-u','-m','alignllm.cli','train','--config',str(path)],
                    env=env,cwd=Path.cwd(),stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1,start_new_session=True)
                self._process=process
            with log.open('w',encoding='utf-8') as output:
                for line in process.stdout:
                    output.write(line);output.flush()
                    if on_event:on_event({'type':'log','line':line.rstrip('\r\n')})
            code=process.wait()
            if self._cancel.is_set():raise TrainingCancelled('Training cancelled')
            if code:raise RuntimeError(f'Training failed (exit {code}); log: {log}')
            result=json.loads(result_path.read_text())
            final = result['stages'][-1]
            config_path = Path(final.get('config_path') or Path(final['model_path']) / 'training_config.yaml')
            if not config_path.is_file():
                raise RuntimeError('Training finished without a persisted training_config.yaml: ' + str(config_path))
            durable_log = Path(final['model_path']) / 'train.log'
            shutil.copyfile(log, durable_log)
            training_result = TrainingResult(final['model_path'], tuple(result['stages']), str(config_path), str(durable_log))
            shutil.rmtree(task)
            return training_result
        finally:
            self._stop(process)
            if process and process.stdout:process.stdout.close()
            with self._lock:self._running=False;self._process=None
