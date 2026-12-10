"""Run from the toolkit root: python examples/train_sft.py"""
from alignment_toolkit import Aligner, SFTConfig


def show_log(event):
    print(event["line"], flush=True)


def main():
    # Edit these values directly. A local model directory also works.
    model = 'Qwen/Qwen2.5-7B-Instruct'
    dataset = 'ultrachat_sft'
    gpus = [4, 5]
    training = SFTConfig(
        learning_rate=2e-5,
        epochs=1,
        batch_size=1,
        gradient_accumulation_steps=1,
        max_length=512,
        lora={
            'r': 16, 'lora_alpha': 32, 'lora_dropout': 0.05,
            'target_modules': ['q_proj', 'k_proj', 'v_proj', 'o_proj'],
        },
    )
    with Aligner(
        method='sft', model=model, dataset=dataset, training=training,
        gpus=gpus, output_dir='outputs/python_sft',
    ) as aligner:
        result = aligner.train(on_event=show_log)
        print(result)
        return result


if __name__ == '__main__':
    main()
