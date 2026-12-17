"""Analysis helpers that don't need wandb or cached data."""
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parents[1] / "analysis"))


def test_drop_mislabeled(tmp_path, monkeypatch):
    monkeypatch.setenv("BPM_OUTPUT_DIR", str(tmp_path))
    import data
    runs = [
        {"id": "ok_bp", "config": {"use_bthreads_state": True, "custom_bp_env": True}},
        {"id": "bad", "config": {"use_bthreads_state": True, "custom_bp_env": False}},
        {"id": "plain", "config": {"use_bthreads_state": False, "custom_bp_env": False}},
        {"id": "empty", "config": {}},
    ]
    (tmp_path / "cache" / "configs").mkdir(parents=True)
    (tmp_path / "cache" / "configs" / "PPO_Unlock_final.json").write_text(json.dumps(runs))
    assert data.mislabeled_run_ids("rontoh1/PPO_Unlock_final") == {"bad"}
    df = pd.DataFrame({"run_id": ["ok_bp", "bad", "bad", "plain"], "x": [1, 2, 3, 4]})
    assert list(data.drop_mislabeled(df, "PPO_Unlock_final")["run_id"]) == ["ok_bp", "plain"]
