"""Model-free public training configurations; independent of TRL imports."""
from dataclasses import dataclass, asdict
import math


@dataclass(frozen=True)
class SFTConfig:
    learning_rate: float = 2e-5
    epochs: float = 1
    batch_size: int = 1
    gradient_accumulation_steps: int = 1
    max_length: int = 512
    seed: int = 0
    lora: dict | bool | None = None
    bf16: bool = True
    fp16: bool = False
    max_steps: int = -1
    method = 'sft'

    def __post_init__(self):
        for name in ('learning_rate','epochs'):
            value=getattr(self,name)
            if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or value<=0:
                raise ValueError(f'{name} must be positive and finite')
        for name in ('batch_size','gradient_accumulation_steps','max_length'):
            value=getattr(self,name)
            if type(value) is not int or value<(2 if name=='max_length' else 1):raise ValueError(f'Invalid {name}')
        if type(self.seed) is not int or self.seed<0:raise ValueError('seed must be a nonnegative integer')
        if type(self.max_steps) is not int or self.max_steps < -1:raise ValueError('max_steps must be -1 or nonnegative')
        if type(self.bf16) is not bool or type(self.fp16) is not bool or self.bf16 and self.fp16:raise ValueError('Choose at most one of bf16/fp16')
        if self.lora is not None and not isinstance(self.lora,(dict,bool)):raise ValueError('lora must be a mapping, boolean or None')

    def to_dict(self):
        values=asdict(self)
        values['num_train_epochs']=values.pop('epochs')
        values['per_device_train_batch_size']=values.pop('batch_size')
        values.update(report_to=[],logging_strategy='no',save_strategy='no')
        return values


@dataclass(frozen=True)
class DPOConfig(SFTConfig):
    beta: float = .1
    method = 'dpo'
    def __post_init__(self):
        super().__post_init__()
        if isinstance(self.beta,bool) or not isinstance(self.beta,(int,float)) or not math.isfinite(self.beta) or self.beta<=0:raise ValueError('beta must be positive and finite')


@dataclass(frozen=True)
class RewardModelConfig(SFTConfig):
    method = 'reward_model'


@dataclass(frozen=True)
class PPOConfig:
    learning_rate: float = 1e-5
    batch_size: int = 1
    gradient_accumulation_steps: int = 1
    total_episodes: int = 16
    response_length: int = 64
    num_ppo_epochs: int = 1
    num_mini_batches: int = 1
    local_rollout_forward_batch_size: int = 1
    kl_coef: float = .05
    gamma: float = 1.0
    lam: float = .95
    vf_coef: float = .1
    cliprange: float = .2
    seed: int = 0
    bf16: bool = True
    fp16: bool = False
    lora: dict | bool | None = None
    method = 'ppo'
    def __post_init__(self):
        if isinstance(self.learning_rate,bool) or not isinstance(self.learning_rate,(int,float)) or not math.isfinite(self.learning_rate) or self.learning_rate<=0:raise ValueError('learning_rate must be positive and finite')
        for name in ('batch_size','gradient_accumulation_steps','total_episodes','response_length','num_ppo_epochs','num_mini_batches','local_rollout_forward_batch_size'):
            if type(getattr(self,name)) is not int or getattr(self,name)<1:raise ValueError(f'Invalid {name}')
        for name in ('kl_coef','gamma','lam','vf_coef','cliprange'):
            value=getattr(self,name)
            if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or value<0:raise ValueError(f'Invalid {name}')
        if not 0<=self.gamma<=1 or not 0<=self.lam<=1:raise ValueError('gamma/lam must be in [0, 1]')
        if type(self.seed) is not int or self.seed<0:raise ValueError('Invalid seed')
        if type(self.bf16) is not bool or type(self.fp16) is not bool or self.bf16 and self.fp16:raise ValueError('Choose at most one of bf16/fp16')
        if self.lora is not None and not isinstance(self.lora,(dict,bool)):raise ValueError('Invalid lora')
    def to_dict(self):
        values=asdict(self);values['per_device_train_batch_size']=values.pop('batch_size')
        values.update(report_to=[],logging_strategy='no',save_strategy='no')
        return values


@dataclass(frozen=True)
class RLHFConfig:
    sft: SFTConfig | None = None
    reward: RewardModelConfig | None = None
    ppo: PPOConfig | None = None
    method = 'rlhf'
    def __post_init__(self):
        for value,expected in [(self.sft,SFTConfig),(self.reward,RewardModelConfig),(self.ppo,PPOConfig)]:
            if value is not None and type(value) is not expected:
                raise ValueError('RLHFConfig requires SFTConfig, RewardModelConfig and PPOConfig')
