# Copyright (c) 2026 TheHPXProject
#
# SPDX-License-Identifier: BSL-1.0
# Distributed under the Boost Software License, Version 1.0. (See accompanying
# file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

# The cmake-format configuration for the CMake files of these modules: that of
# HPX, which this file includes, and the functions that the modules add.
#
# HPX's .cmake-format.py is taken from the HPX sources in HPX_SOURCE_DIR, or
# else from a directory hpx next to this repository:
#
#   HPX_SOURCE_DIR=<hpx> cmake-format -i <file>
#
# cmake-format merges the included file into this one, and the included one
# wins where both set the same: this file only adds commands.

# Every name that this file sets becomes a setting, so the helpers are removed
# again at the end
import os as _os

_hpx_candidates = [
    _os.environ.get("HPX_SOURCE_DIR", ""),
    _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "hpx"),
]
_hpx_config = [
    _os.path.join(d, ".cmake-format.py")
    for d in _hpx_candidates
    if d and _os.path.isfile(_os.path.join(d, ".cmake-format.py"))
]
if not _hpx_config:
    raise RuntimeError(
        "can't find HPX's .cmake-format.py: set HPX_SOURCE_DIR to the HPX "
        "sources")

include = [_os.path.abspath(_hpx_config[0])]

del _os, _hpx_candidates, _hpx_config

with section("parse"):

    # The functions of these modules, see cmake/HPX_SetupTensix.cmake
    additional_commands = {
        'add_hpx_tensix_program': {
            'kwargs': {
                'SOURCES': '+',
                'HEADER': 1,
                'NAMESPACE': 1,
                'CALL': '+',
                'FUNCTION': '+',
                'TARGET': 1,
                'IMAGE': 1,
                'DEPENDS': '+',
                'LINKER_SCRIPT': 1,
                'COMPILE_FLAGS': '+'
            },
            'pargs': {
                'flags': ['VECTOR_UNIT'],
                'nargs': '1+'
            }
        },

        # HPX's own, whose keywords HPX's file doesn't list (yet)
        'add_hpx_example_test': {
            'kwargs': {
                'ARGS': '+',
                'EXECUTABLE': 1,
                'LOCALITIES': 1,
                'PSEUDO_DEPS_NAME': 1,
                'THREADS_PER_LOCALITY': 1
            },
            'pargs': {
                'nargs': 2
            }
        },
    }
