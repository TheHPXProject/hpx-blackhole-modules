#!/usr/bin/env bash
# Copyright (c) 2026 TheHPXProject
#
# SPDX-License-Identifier: BSL-1.0
# Distributed under the Boost Software License, Version 1.0. (See accompanying
# file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

# Runs the kernels in sources/ on a Tensix core in Tenstorrent's simulator, with
# the test harness of tt-llk. The first run gets what is missing in <directory>:
# tt-llk with the headers it needs (a part of tt-metal), the version of
# Tenstorrent's compiler that goes with it, and its Python packages.
#
# usage: TTSIM_ROOT=<directory of libttsim_bh.so> \
#            run_kernels.sh <directory> [arguments of pytest]
# for instance: run_kernels.sh ~/tt-llk -n 8 -k "reduce or search"
#
# LLK_SFPI_ROOT names a compiler to use instead of the one it would install. The
# one for Red Hat's distributions needs glibc 2.35, which AlmaLinux 9 doesn't
# have; the one for Debian (sfpi_8.6.0_x86_64_debian.txz) runs there.
#
# Needs x86_64 Linux, git, wget, xz and Python 3.10 or newer with venv.

set -euo pipefail

# v0.85.0-rc1
commit=e92523a87503cb99a64c72cadb8f886449848662

here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
mkdir -p "${1:?usage: run_kernels.sh <directory> [arguments of pytest]}"
top=$(cd "$1" && pwd)
shift
ttsim=${TTSIM_ROOT:?set TTSIM_ROOT to the directory of libttsim_bh.so}

src=$top/tt-metal
if [[ $(git -C "$src" rev-parse HEAD 2> /dev/null) != "$commit" ]]; then
    git init -q "$src"
    git -C "$src" remote get-url origin > /dev/null 2>&1 ||
        git -C "$src" remote add origin \
            https://github.com/tenstorrent/tt-metal.git
    git -C "$src" sparse-checkout set tt_metal/tt-llk tt_metal/hw \
        tt_metal/hostdevcommon tt_metal/soc_descriptors \
        ttnn/cpp/ttnn/operations/experimental
    git -C "$src" fetch -q --depth 1 --filter=blob:none origin "$commit"
    git -C "$src" checkout -q --detach "$commit"
fi
export LLK_HOME=$src/tt_metal/tt-llk

# checks the digest of the compiler; does nothing if it is there already
if [[ -z ${LLK_SFPI_ROOT:-} ]]; then
    "$LLK_HOME/tests/install_sfpi.sh"
fi

if [[ ! -f $top/venv/complete ]]; then
    python3 -m venv --clear "$top/venv"
    "$top/venv/bin/pip" install -q -r "$LLK_HOME/tests/requirements.txt"
    touch "$top/venv/complete"
fi

# the simulator reads the description of the card from its own directory
mkdir -p "$top/ttsim" "$top/build"
cp "$ttsim/libttsim_bh.so" "$top/ttsim/"
cp "$src/tt_metal/soc_descriptors/blackhole_140_arch.yaml" \
    "$top/ttsim/soc_descriptor.yaml"
export TT_METAL_SIMULATOR=$top/ttsim/libttsim_bh.so
# not in the simulator
export TT_METAL_DISABLE_SFPLOADMACRO=1
# for the compiled kernels
export RUNNER_TEMP=$top/build

unset PYTHONPATH PYTHONHOME
cd "$here"
exec "$top/venv/bin/python" -m pytest -p no:sugar -p no:cacheprovider \
    --run-simulator --timeout=900 "$@"
