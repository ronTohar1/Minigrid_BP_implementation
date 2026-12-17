"""BP-implemented envs must behave exactly like real MiniGrid on the same layout and actions."""
import pytest

from equivalence_check import ENV_IDS, check_env


@pytest.mark.parametrize("env_id", ENV_IDS)
def test_bp_env_matches_minigrid(env_id):
    steps_ok, failures = check_env(env_id, episodes=10)
    assert not failures, failures[:5]
    assert steps_ok > 0
