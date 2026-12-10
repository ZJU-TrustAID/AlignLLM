"""Run from the toolkit root: python examples/train_rlhf.py"""
from alignment_toolkit import (
    Aligner, RLHFConfig, SFTConfig, RewardModelConfig, PPOConfig,
)


def show_log(event):
    print(event["line"], flush=True)


def main():
    model = 'Qwen/Qwen2.5-7B-Instruct'
    dataset = {
        'sft': 'ultrachat_sft',
        'preference': 'ultrafeedback_dpo',
        'prompts': 'ultrachat_prompts',
    }
    gpus = [4, 5]
    lora = {
        'r': 16, 'lora_alpha': 32, 'lora_dropout': 0.05,
        'target_modules': ['q_proj', 'k_proj', 'v_proj', 'o_proj'],
    }
    # Each stage has its own settings. Set lora=None for full fine-tuning.
    training = RLHFConfig(
        sft=SFTConfig(
            learning_rate=2e-5, epochs=1, batch_size=1,
            gradient_accumulation_steps=1, max_length=512, lora=dict(lora),
        ),
        reward=RewardModelConfig(
            learning_rate=1e-5, epochs=1, batch_size=1,
            gradient_accumulation_steps=1, max_length=512, lora=dict(lora),
        ),
        ppo=PPOConfig(
            learning_rate=5e-6, batch_size=1, gradient_accumulation_steps=1,
            total_episodes=16, response_length=64,
            num_ppo_epochs=1, kl_coef=0.05,
            cliprange=0.2, gamma=1.0, lam=0.95, vf_coef=0.1,
            lora=dict(lora),
        ),
    )
    with Aligner(
        method='rlhf', model=model, dataset=dataset, training=training,
        gpus=gpus, output_dir='outputs/python_rlhf',
    ) as aligner:
        result = aligner.train(on_event=show_log)
        print(result)
        return result


if __name__ == '__main__':
    main()
