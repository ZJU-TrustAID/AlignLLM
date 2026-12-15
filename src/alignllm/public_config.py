"""Public task configuration normalization, shared by YAML and Python."""
from copy import deepcopy
from pathlib import Path
from .configs import SFTConfig,DPOConfig,RewardModelConfig,PPOConfig,RLHFConfig
from .registry import DATASETS

UNSET=object()
CONFIGS={'sft':SFTConfig,'dpo':DPOConfig,'reward_model':RewardModelConfig,'ppo':PPOConfig,'rlhf':RLHFConfig}


def gpu_ids(value):
    if not isinstance(value,(list,tuple)) or any(type(i) is not int or i<0 for i in value) or len(value)!=len(set(value)):
        raise ValueError('gpus must be a list of unique nonnegative physical GPU indices')
    return list(value)


def model_ref(value, directory=None):
    if isinstance(value,dict):return deepcopy(value)
    if not isinstance(value,str) or not value.strip():raise ValueError('model must be a local path, Hub ID or model mapping')
    return {'source':'local' if value.startswith(('/','.','~')) or (Path(directory or Path.cwd())/value).is_dir() else 'huggingface','id':value}


def training_config(value,method):
    expected=CONFIGS[method]
    if value is UNSET:return expected()
    if isinstance(value,dict):
        value=deepcopy(value)
        if method=='rlhf':
            for key,cls in [('sft',SFTConfig),('reward',RewardModelConfig),('ppo',PPOConfig)]:
                if key in value and isinstance(value[key],dict):value[key]=cls(**value[key])
        value=expected(**value)
    if type(value) is not expected:raise ValueError(f'method={method!r} requires {expected.__name__}')
    return value


def infer_method(stages):
    names=[s.get('method') if isinstance(s.get('method'),str) else (s.get('method') or {}).get('name') for s in stages]
    if names==['sft','reward_model','ppo']:return 'rlhf'
    if len(names)==1 and names[0] in {'sft','dpo'}:return names[0]
    raise ValueError('Aligner supports one SFT/DPO stage or the SFT -> reward_model -> PPO pipeline')


def normalize(config, directory=None):
    raw=deepcopy(config)
    if 'method' not in raw:
        if 'gpus' in raw:raw['gpus']=gpu_ids(raw['gpus'])
        return raw
    method=raw.pop('method')
    if method not in {'sft','dpo','rlhf'}:raise ValueError('method must be sft, dpo or rlhf')
    if 'pipeline' in raw:raise ValueError('Do not mix public method configuration with pipeline.stages')
    model=model_ref(raw.pop('model'),directory)
    training=training_config(raw.pop('training',UNSET),method)
    dataset=raw.pop('dataset',None)
    reference=raw.pop('reference_model',None)
    stages=[];definitions={};models={'base':model}
    def data(role,value,kind):
        if value is None:value={'sft':'ultrachat_sft','preference':'ultrafeedback_dpo','prompts':'ultrachat_prompts'}[role]
        if isinstance(value,str):
            definition=DATASETS.get(value)
            if definition.kind!=kind:raise ValueError(f'{role} requires {kind} data')
            definitions[value]=deepcopy(definition.__dict__);definitions[value].pop('name',None)
            return value
        if not isinstance(value,dict):raise ValueError('dataset must be a registered name or definition mapping')
        definition=deepcopy(value)
        definition.setdefault('kind',kind);definition.setdefault('adapter','huggingface')
        if definition['kind']!=kind:raise ValueError(f'{role} requires {kind} data')
        definitions[role]=definition
        return role
    def stage(id,method,ds,options,inputs):
        values=options.to_dict()
        if options.lora:values.update(merge_lora=True)
        stages.append({'id':id,'method':method,'dataset':ds,'input':inputs,'training':values})
    if method=='rlhf':
        if reference is not None:raise ValueError('RLHF uses the SFT snapshot as its policy reference; reference_model is DPO-only')
        if dataset is None:dataset={}
        if not isinstance(dataset,dict) or set(dataset)-{'sft','preference','prompts'}:
            raise ValueError('RLHF dataset must have sft, preference and prompts entries')
        stage('sft','sft',data('sft',dataset.get('sft'),'instruction'),training.sft or SFTConfig(),{'model':'base'})
        stage('reward_model','reward_model',data('preference',dataset.get('preference'),'preference'),training.reward or RewardModelConfig(),{'model':'sft'})
        stage('ppo','ppo',data('prompts',dataset.get('prompts'),'prompt'),training.ppo or PPOConfig(),{'policy':'sft','reward_model':'reward_model'})
    else:
        inputs={'model':'base'}
        if reference is not None:
            if method!='dpo':raise ValueError('reference_model applies to DPO only')
            models['reference']=model_ref(reference,directory);inputs['reference']='reference'
        stage(method,method,data('sft' if method=='sft' else 'preference',dataset,'instruction' if method=='sft' else 'preference'),training,inputs)
    name=raw.pop('name','alignment_'+method)
    output=raw.pop('output',{'root':'outputs','collision':'error'})
    if 'output_dir' in raw:
        from .paths import local_path
        path=local_path(raw.pop('output_dir'),directory)
        output={**output,'root':str(path.parent)};name=path.name
    allowed={'version','gpus','evaluation'}
    if set(raw)-allowed:raise ValueError('Unknown public config fields: '+', '.join(sorted(set(raw)-allowed)))
    return {**raw,'models':models,'datasets':definitions,'pipeline':{'name':name,'stages':stages},'output':output,
            **({'gpus':gpu_ids(raw['gpus'])} if 'gpus' in raw else {})}
