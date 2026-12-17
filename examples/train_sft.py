from pathlib import Path

from alignllm import Config, Aligner


def show_log(event):
    print(event["line"], flush=True)


def main():
    config = Config(
        yaml_path=Path(__file__).with_name("train_sft.yaml"),
        training={
            "learning_rate": 2e-5,
        },
        gpus=[4, 5],
        output_dir="outputs/python_sft",
    )
    aligner = Aligner(config=config)
    try:
        result = aligner.train(on_event=show_log)
        print(result.model_path)
        return result
    finally:
        aligner.close()


if __name__ == "__main__":
    main()
