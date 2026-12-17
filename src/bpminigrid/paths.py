"""Where outputs go. One setting: BPM_OUTPUT_DIR (environment variable or the repo's .env file).

Defaults to ~/bpminigrid_outputs. Nothing is ever written inside the repository.
"""
from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT_DIR = Path.home() / "bpminigrid_outputs"


def _read_dotenv(path: Path) -> dict[str, str]:
    values = {}
    if path.is_file():
        for line in path.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                values[k.strip()] = v.strip().strip('"').strip("'")
    return values


def load_dotenv() -> None:
    """Set variables from <repo>/.env that are not already in the environment."""
    for k, v in _read_dotenv(REPO_ROOT / ".env").items():
        os.environ.setdefault(k, v)


def output_dir(create: bool = True) -> Path:
    load_dotenv()
    d = Path(os.path.expanduser(os.path.expandvars(os.environ.get("BPM_OUTPUT_DIR", str(DEFAULT_OUTPUT_DIR)))))
    if create:
        d.mkdir(parents=True, exist_ok=True)
    return d


def sub_dir(name: str) -> Path:
    d = output_dir() / name
    d.mkdir(parents=True, exist_ok=True)
    return d
