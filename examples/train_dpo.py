"""Run from the toolkit root: python examples/train_dpo.py"""
from alignllm import Aligner, DPOConfig


def show_log(event):
    print(event["line"], flush=True)


def main():
    model = 'Qwen/Qwen2.5-7B-Instruct'
    dataset = 'ultrafeedback_dpo'
    gpus = [4, 5]
    training = DPOConfig(
        beta=0.1,
        learning_rate=1e-5,
        epochs=1,
        batch_size=1,
        gradient_accumulation_steps=1,
        max_length=512,
        lora={
            'r': 16, 'lora_alpha': 32, 'lora_dropout': 0.05,
            'target_modules': ['q_proj', 'k_proj', 'v_proj', 'o_proj'],
        },
    )
    aligner = Aligner(
        method='dpo', model=model, dataset=dataset, training=training,
        gpus=gpus, output_dir='outputs/python_dpo',
    )

    try:
        result = aligner.train(on_event=show_log)
        print(result)
        return result
    finally:
        aligner.close()


if __name__ == '__main__':
    main()
