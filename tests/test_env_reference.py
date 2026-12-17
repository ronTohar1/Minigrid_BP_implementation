"""Current env code must reproduce the trajectories recorded from the original code.

References: tests/reference/*.npz, produced by tests/record_reference.py from GitHub main
(commit 73fc416) in the cluster BPM env. See tests/reference/README.md.
"""
import json
from pathlib import Path

import numpy as np
import pytest

from record_reference import all_cases, get_factories, run_case

REF_DIR = Path(__file__).parent / "reference"
INDEX = json.loads((REF_DIR / "index.json").read_text()) if (REF_DIR / "index.json").exists() else {}
CASES = [c for c in all_cases() if c[0] in INDEX]


def test_reference_present():
    assert INDEX, f"no reference index in {REF_DIR}"
    assert len(CASES) == len(INDEX)


@pytest.mark.parametrize("case,env_id,factory_name,kwargs", CASES, ids=[c[0] for c in CASES])
def test_matches_reference(case, env_id, factory_name, kwargs):
    entry = INDEX[case]
    factory = get_factories()[factory_name]
    if "error" in entry:
        with pytest.raises(Exception) as exc:
            run_case(factory, env_id, kwargs)
        assert type(exc.value).__name__ == entry["error"].split(":")[0]
        return
    ref = np.load(REF_DIR / f"{case}.npz")
    got = run_case(factory, env_id, kwargs)
    assert sorted(got) == sorted(ref.files), "observation keys changed"
    for key in ("actions", "is_reset", "terminated", "truncated"):
        np.testing.assert_array_equal(got[key], ref[key], err_msg=f"{case}: {key}")
    np.testing.assert_allclose(got["rewards"], ref["rewards"], rtol=0, atol=1e-12, err_msg=f"{case}: rewards")
    for key in ref.files:
        if key.startswith("obs/"):
            assert got[key].shape == ref[key].shape, f"{case}: {key} shape"
            assert got[key].dtype == ref[key].dtype, f"{case}: {key} dtype"
            np.testing.assert_array_equal(got[key], ref[key], err_msg=f"{case}: {key}")
