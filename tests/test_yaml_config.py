from pathlib import Path

import pytest
import yaml

from alignllm import Aligner, Config

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


@pytest.mark.parametrize("method", ["sft", "dpo", "rlhf"])
def test_yaml_only_is_equivalent_to_existing_path_api(method):
    path = EXAMPLES / f"train_{method}.yaml"
    assert Aligner(config=Config(yaml_path=path)).config == Aligner(config=path).config


def test_field_overrides_do_not_replace_lora_or_mutate_inputs(tmp_path, monkeypatch):
    path = EXAMPLES / "train_sft.yaml"
    original = path.read_bytes()
    patch = {"learning_rate": 1e-5, "epochs": 3, "lora": {"r": 32}}
    monkeypatch.chdir(tmp_path)
    config = Config(yaml_path=path, training=patch, model="Org/Small", gpus=[0], output_dir="run")
    patch["lora"]["r"] = 64
    config.to_dict()["training"]["lora"].clear()
    monkeypatch.chdir(EXAMPLES)
    trainer = Aligner(config=config)
    stage = trainer.validate().stages[0].training
    assert stage["learning_rate"] == 1e-5 and stage["num_train_epochs"] == 3
    assert stage["lora"] == {**yaml.safe_load(original)["training"]["lora"], "r": 32}
    assert trainer.config["models"]["base"]["id"] == "Org/Small"
    assert trainer.config["output"]["root"] == str(tmp_path)
    assert trainer.config["gpus"] == [0]
    assert Aligner(config=config, gpus=[]).config["gpus"] == []
    assert path.read_bytes() == original


def test_nested_rlhf_and_explicit_falsey_overrides():
    path = EXAMPLES / "train_rlhf.yaml"
    config = Config(path, training={"sft": {"lora": None}, "ppo": {"kl_coef": 0, "bf16": False}})
    sft, reward, ppo = Aligner(config=config).validate().stages
    before = Aligner(config=path).validate().stages
    assert sft.training["lora"] is None and not sft.training.get("merge_lora")
    assert reward.training == before[1].training
    assert ppo.training == {**before[2].training, "kl_coef": 0, "bf16": False}


def test_paths_and_validation(tmp_path, monkeypatch):
    path = EXAMPLES / "train_sft_local.yaml"
    monkeypatch.chdir(tmp_path)
    config = Config(path, model="./local", training={"lora": {"target_modules": ["k_proj"]}})
    spec = Aligner(config=config).validate()
    assert spec.models["base"]["id"] == str(tmp_path / "local")
    assert spec.stages[0].training["lora"]["target_modules"] == ["k_proj"]
    assert spec.raw["resolved_datasets"]["sft"]["source"]["path"] == str(EXAMPLES / "data/instruction.jsonl")
    with pytest.raises((ValueError, TypeError), match="learning_rae"):
        Aligner(config=Config(path, training={"learning_rae": 1e-5}))


def test_partial_dataset_override_uses_python_base(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    config = Config(EXAMPLES / "train_sft_local.yaml", dataset={"source": {"path": "new.jsonl"}})
    source = Aligner(config=config).config["resolved_datasets"]["sft"]["source"]
    assert source["path"] == str(tmp_path / "new.jsonl")
    assert source["type"] == "json"
