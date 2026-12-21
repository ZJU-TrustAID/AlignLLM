import subprocess
from unittest.mock import patch

import pytest

from alignllm import device_inventory as devices


CARDS = '02:00.0, GPU-bbbb, L40, 0, 46080, 5\n01:00.0, GPU-aaaa, RTX, 5000, 16000, N/A\n'


def test_mps_is_verified_in_the_worker(monkeypatch):
    from unittest.mock import Mock

    torch = Mock()
    monkeypatch.setitem(devices.sys.modules, 'torch', torch)
    monkeypatch.setattr(devices.sys, 'platform', 'darwin')
    torch.backends.mps.is_available.return_value = False
    assert devices.resolve_training_device('auto') == 'cpu'
    with pytest.raises(ValueError, match='MPS'):
        devices.resolve_training_device('mps')
    torch.backends.mps.is_available.return_value = True
    assert devices.resolve_training_device('auto') == devices.resolve_training_device('mps') == 'mps'
    assert devices.resolve_training_device('cpu') == 'cpu'


@pytest.mark.parametrize('workflow', ['sft', 'dpo', 'rlhf'])
def test_mps_training_config_and_placement(tmp_path, workflow):
    from unittest.mock import Mock
    from test_console import server, PAYLOAD
    from test_hub_adapter import make_hub_config
    from alignllm import hub_adapter, trl_runner

    payload = {**PAYLOAD, 'workflow': workflow, 'device': 'mps'}
    config = server.build_training_config(payload, 'preview')
    assert config['device'] == 'mps' and config['gpus'] == []
    for stage in config['pipeline']['stages']:
        assert trl_runner.training_dtype(stage['training']) == 'float32'
        assert stage['training']['optim'] == 'adamw_torch'
    hub, _ = make_hub_config(tmp_path, workflow)
    hub['common']['device'] = 'mps'
    assert hub_adapter.build_experiment_config(hub, tmp_path)['device'] == 'mps'
    with pytest.raises(ValueError):
        server.build_training_config({**payload, 'gpus': [0]}, 'preview')
    for load in (trl_runner.load_causal_model, trl_runner.load_reward_model):
        model_cls = Mock()
        load(model_cls, 'org/model', dtype='float32', device='mps')
        assert model_cls.from_pretrained.call_args.kwargs['device_map'] == {'': 'mps'}


@pytest.mark.parametrize('mask, indexes', [(None, [0, 1]), ('1,0', [1, 0]), ('GPU-bb', [1]), ('0,-1,1', [0])])
def test_gpu_visibility_and_order(monkeypatch, mask, indexes):
    monkeypatch.setattr(devices.sys, 'platform', 'linux')
    monkeypatch.delenv('CUDA_VISIBLE_DEVICES', raising=False)
    if mask is not None:
        monkeypatch.setenv('CUDA_VISIBLE_DEVICES', mask)
    with patch('subprocess.run') as probe:
        probe.return_value.stdout = CARDS
        cards = devices.inventory()['gpus']
        assert [card['index'] for card in cards] == indexes
        assert all(card['memory_free_mb'] == (0 if card['index'] else 5000) for card in cards)
        devices.check_selection(indexes)
        with pytest.raises(ValueError):
            devices.check_selection([2])


@pytest.mark.parametrize('mask', ['', '-1'])
def test_disabled_gpu_cannot_be_reenabled_by_form(monkeypatch, mask):
    monkeypatch.setattr(devices.sys, 'platform', 'linux')
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', mask)
    with patch('subprocess.run') as probe:
        assert devices.inventory()['cuda_disabled']
        with pytest.raises(ValueError):
            devices.check_selection([0])
        devices.check_selection([])
        probe.assert_not_called()


def test_apple_silicon_is_only_a_hardware_hint(monkeypatch):
    monkeypatch.setattr(devices.sys, 'platform', 'darwin')
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '-1')
    devices.apple_silicon.cache_clear()
    with patch('platform.machine', return_value='arm64'), patch('subprocess.run') as probe:
        assert devices.inventory() == {'gpus': [], 'mps': True}
        probe.assert_not_called()
    devices.apple_silicon.cache_clear()


def test_no_driver_and_failed_probe_are_distinct(monkeypatch):
    monkeypatch.setattr(devices.sys, 'platform', 'linux')
    monkeypatch.delenv('CUDA_VISIBLE_DEVICES', raising=False)
    with patch('subprocess.run', side_effect=FileNotFoundError):
        assert devices.inventory() == {'gpus': [], 'mps': False}
    with patch('subprocess.run', side_effect=subprocess.TimeoutExpired('nvidia-smi', 5)):
        assert devices.inventory()['warning'] == 'probe_failed'
