"""A few hundred steps of training per algorithm / observation path, wandb disabled."""
import pytest

from bpminigrid.training.config import make_config, resolve_run, load_variants
from pathlib import Path

ENV = "MiniGrid-DoorKey-6x6-v0"
COMMON = dict(env_id=ENV, num_envs=2, total_timesteps=256, max_steps_per_episode=50, eval_freq=128,
              wandb_mode="disabled", progress_bar=False, feature_extractor_final_dim=32,
              bp_hidden_layer=16, bp_features_dim=16, network_architecture="[32]")
SMALL = {"ppo": dict(n_steps=64, batch_size=32, n_epochs=1), "a2c": dict(n_steps=8),
         "dqn": dict(learning_starts=64, buffer_size=500, batch_size=32, train_freq=4)}

CASES = [
    ("ppo", {}),
    ("ppo", {"frame_stack": 2}),
    ("ppo", {"use_bp": True, "add_general_BT": True}),
    ("ppo", {"custom_bp_env": True}),
    ("ppo", {"custom_bp_env": True, "use_bthreads_state": True}),
    ("ppo", {"custom_bp_env": True, "use_bthreads_state": True, "use_bp": True, "add_general_BT": True}),
    ("ppo", {"custom_bp_env": True, "use_bthreads_state": True, "use_only_bp_obs": True}),
    ("ppo", {"rppo": True, "custom_bp_env": True, "use_bthreads_state": True}),
    ("a2c", {"custom_bp_env": True, "use_bthreads_state": True}),
    ("dqn", {}),
]


@pytest.fixture(autouse=True)
def _outputs(tmp_path, monkeypatch):
    monkeypatch.setenv("BPM_OUTPUT_DIR", str(tmp_path))
    monkeypatch.setenv("WANDB_MODE", "disabled")
    monkeypatch.setenv("WANDB_SILENT", "true")


@pytest.mark.slow
@pytest.mark.parametrize("algo,flags", CASES, ids=[f"{a}-{'-'.join(f) or 'plain'}" for a, f in CASES])
def test_train_runs(algo, flags, tmp_path):
    from bpminigrid.training.train import train
    cfg = make_config(algo, {**COMMON, **SMALL[algo], **flags, "save_model": True})
    model = train(cfg)
    assert model.num_timesteps >= cfg.total_timesteps
    assert list((tmp_path / "models").rglob("final_model.zip"))


def test_cli_values_are_typed():
    cfg = make_config("ppo", {"learning_rate": "1e-4", "frame_stack": "null", "use_bp": "true",
                              "network_architecture": "[64,64]", "exp_name": "123"})
    assert cfg.learning_rate == 1e-4 and cfg.frame_stack is None and cfg.use_bp is True
    assert cfg.network_architecture == "[64,64]" and cfg.exp_name == "123"
    assert make_config("ppo", {"learning_rate": "linear"}).learning_rate == "linear"


def test_unknown_key_rejected():
    with pytest.raises(KeyError):
        make_config("ppo", {"learning_rte": 1e-4})


EXPERIMENTS = sorted((Path(__file__).parents[1] / "configs" / "experiments").rglob("*.yaml"))


@pytest.mark.parametrize("path", EXPERIMENTS, ids=[p.parent.name + "/" + p.stem for p in EXPERIMENTS])
def test_experiment_configs_resolve(path):
    import yaml
    exp = yaml.safe_load(path.read_text())
    variants = load_variants()
    for v in exp.get("variants") or [None]:
        cfg = resolve_run(path, variant=v, seed=0)
        assert cfg.algo == exp["algo"]
        if v is not None:
            expected = {**variants[v]["flags"], **(exp.get("variant_config") or {}).get(v, {})}
            for k, val in expected.items():
                assert getattr(cfg, k) == val, (path.name, v, k)
    assert set(exp.get("variant_config") or {}) <= set(exp.get("variants") or []), "variant_config names unknown variants"
