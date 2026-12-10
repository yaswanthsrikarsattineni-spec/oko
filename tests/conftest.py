from pathlib import Path
import pytest
from wardrl.config import WardConfig

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def cfg():
    return WardConfig.load(ROOT / "configs" / "synthetic_v0.yaml")


@pytest.fixture(scope="module")
def cfg_stress():
    return WardConfig.load(ROOT / "configs" / "synthetic_v0_stress.yaml")