# SPDX-FileCopyrightText: 2024-present Proxima Fusion GmbH <info@proximafusion.com>
#
# SPDX-License-Identifier: MIT
"""Shared pytest fixtures for the VMEC++ test suite."""

import importlib.util
from collections.abc import Callable
from pathlib import Path
from types import ModuleType

import pytest

import vmecpp

_JOINT_EXAMPLE = (
    Path(__file__).resolve().parents[1] / "examples" / "joint_optimization.py"
)


@pytest.fixture(scope="session")
def joint_example() -> ModuleType:
    """Load examples/joint_optimization.py without mutating sys.path."""
    spec = importlib.util.spec_from_file_location("_joint_example", _JOINT_EXAMPLE)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="session")
def rotating_ellipse(joint_example: ModuleType) -> Callable[..., vmecpp.VmecInput]:
    """Return the rotating-ellipse input builder from examples/joint_optimization.py."""
    return joint_example.rotating_ellipse
