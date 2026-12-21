# Copyright (c) 2026 TheHPXProject
#
# SPDX-License-Identifier: BSL-1.0
# Distributed under the Boost Software License, Version 1.0. (See accompanying
# file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

"""Attaches these tests to tt-llk's test harness, as its documentation asks of
suites outside of tt-llk (docs/tests/getting_started.md, "Out-of-tree /
proprietary kernels"). LLK_HOME is tt_metal/tt-llk in a checkout of tt-metal,
see run_kernels.sh."""

import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(os.environ["LLK_HOME"]) / "tests" / "python_tests"))

pytest_plugins = ["tt_llk_harness.plugin"]

import tt_llk_harness  # noqa: E402
from tt_llk_harness import TestConfig  # noqa: E402

tt_llk_harness.require_version(1, 1)

# libs/core/tensix_algorithms/tests/kernels/conftest.py
_core = Path(__file__).resolve().parents[3]
TestConfig.add_include_dirs(
    _core / "tensix_execution" / "include",
    _core / "tensix_algorithms" / "include",
)


@pytest.fixture(scope="session", autouse=True)
def cxx20():
    """The tile pack needs C++20, the harness compiles with C++17."""
    options = TestConfig.OPTIONS_ALL
    TestConfig.OPTIONS_ALL = options.replace("-std=c++17 ", "-std=c++20 ")
    assert "-std=c++20 " in TestConfig.OPTIONS_ALL
    yield
    TestConfig.OPTIONS_ALL = options
