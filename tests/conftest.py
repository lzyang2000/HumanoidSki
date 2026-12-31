from pathlib import Path

import pytest
import torch

from skiing.course import BIG_AIR, CARVING, DOWNHILL, MOGULS, SLALOM
from skiing.sim.rig import Rig


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--training-dir",
        type=Path,
        help="Run instructor checks on the intermediates produced by scripts/train.sh",
    )


@pytest.fixture(scope="module")
def instructor(request: pytest.FixtureRequest) -> Path:
    """Use pre-calibration weights for tests that change instructor parameters."""
    root = request.config.getoption("--training-dir")
    if root is None:
        pytest.skip("Pass --training-dir to test the training intermediates")
    return root / request.param


@pytest.fixture(scope="session", autouse=True)
def single_thread() -> None:
    torch.set_num_threads(1)


@pytest.fixture(scope="module")
def carving() -> Rig:
    return Rig("g1", CARVING)


@pytest.fixture(scope="module")
def downhill() -> Rig:
    return Rig("g1", DOWNHILL)


@pytest.fixture(scope="module")
def jump() -> Rig:
    return Rig("g1", BIG_AIR)


@pytest.fixture(scope="module")
def slalom() -> Rig:
    return Rig("g1", SLALOM)


@pytest.fixture(scope="module")
def moguls() -> Rig:
    return Rig("g1", MOGULS)
