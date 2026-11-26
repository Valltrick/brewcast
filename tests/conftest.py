import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data import build_daily_grid, load_config, load_transactions  # noqa: E402


@pytest.fixture(scope="session")
def cfg():
    return load_config()


@pytest.fixture(scope="session")
def transactions(cfg):
    return load_transactions(cfg)


@pytest.fixture(scope="session")
def grid(transactions, cfg):
    return build_daily_grid(transactions, cfg)
