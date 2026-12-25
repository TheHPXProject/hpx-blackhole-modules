# Copyright (c) 2026 TheHPXProject
#
# SPDX-License-Identifier: BSL-1.0
# Distributed under the Boost Software License, Version 1.0. (See accompanying
# file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

"""Runs the datapar loops and the tile pack on a simulated Tensix core.

Each kernel in sources/ gets a buffer of random numbers and has to write the
same numbers to the output. A kernel that finds a wrong result inside spoils
the output. With TEST_CONTROL 1 a kernel makes such a mistake on purpose: it has
to run to its end and write something else, or it couldn't find a mistake.
"""

from dataclasses import dataclass
from pathlib import Path

import pytest
import torch
from tt_llk_harness import (
    BlocksCalculationAlgorithm,
    DataFormat,
    DestAccumulation,
    DestSync,
    StimuliConfig,
    TestConfig,
    format_dict,
    generate_stimuli,
    get_num_blocks_and_num_tiles_in_block,
    input_output_formats,
    params,
    passed_test,
)

SOURCES = Path(__file__).resolve().parent / "sources"

# the kernels, and how many operations each has (TEST_OPERATION)
KERNELS = {
    "for_each": range(1),
    "transform": range(1),
    "transform2": range(1),
    "reduce": range(4),
    "transform_reduce": range(4),
    "fill_copy": range(3),
    "search": range(6),
    "ops": range(1, 15),
}
OPERATIONS = [
    pytest.param(kernel, operation, id=f"{kernel}-{operation}")
    for kernel, operations in KERNELS.items()
    for operation in operations
]

# the shape of the input in elements; half of Dst at a time or all of it
SIZES = [
    pytest.param([128, 256], DestSync.Half, id="32-tiles"),
    pytest.param([64, 64], DestSync.Half, id="4-tiles"),
    pytest.param([128, 32], DestSync.Half, id="4-tiles-in-a-column"),
    pytest.param([64, 64], DestSync.Full, id="4-tiles-full-sync"),
]


@dataclass
class DEFINE(params.TemplateParameter):
    """A macro for the kernel, in the header the harness generates for it."""

    name: str
    value: int

    def convert_to_cpp(self) -> str:
        return f"#define {self.name} {self.value}"


def run(kernel, operation, control, dimensions, dest_sync):
    """The input and the output of a kernel."""
    formats = input_output_formats([DataFormat.Float32])[0]
    dest_acc = DestAccumulation.Yes

    src_a, tiles, src_b, _ = generate_stimuli(
        stimuli_format_A=formats.input_format,
        input_dimensions_A=dimensions,
        stimuli_format_B=formats.input_format,
        input_dimensions_B=dimensions,
    )
    blocks, tiles_in_block = get_num_blocks_and_num_tiles_in_block(
        dest_sync,
        dest_acc,
        formats,
        dimensions,
        [32, 32],
        BlocksCalculationAlgorithm.Standard,
    )

    result = TestConfig(
        test_name=str(SOURCES / f"{kernel}.cpp"),
        formats=formats,
        templates=[
            params.generate_input_dim(dimensions, dimensions),
            params.DEST_SYNC(dest_sync),
            DEFINE("TEST_OPERATION", operation),
            DEFINE("TEST_CONTROL", int(control)),
            # the tile of lane indices and the scratch tile of partial tiles,
            # whose places in HPX's programs hold TRISC1's code here: after
            # the device print buffer (0x15000 to 0x19000), away from the end
            # of the free memory under the runtime arguments (0x20000), as a
            # store of part of a tile at 0x1EFF0 or above spoils the run
            DEFINE("TENSIX_SIMD_LANE_INDEX_ADDRESS", 0x1A000),
            DEFINE("TENSIX_SIMD_PARTIAL_TILE_ADDRESS", 0x1B000),
        ],
        runtimes=[
            params.TILE_COUNT(tiles),
            params.NUM_FACES(4),
            params.NUM_BLOCKS(blocks),
            params.NUM_TILES_IN_BLOCK(tiles_in_block),
        ],
        variant_stimuli=StimuliConfig(
            src_a,
            formats.input_format,
            src_b,
            formats.input_format,
            formats.output_format,
            tile_count_A=tiles,
            tile_count_B=tiles,
            tile_count_res=tiles,
            num_faces=4,
        ),
        dest_acc=dest_acc,
        unpack_to_dest=True,
    ).run()

    output = torch.tensor(
        result.result, dtype=format_dict[formats.output_format]
    )
    assert len(output) == len(src_a) == tiles * 1024
    return src_a, output


@pytest.mark.parametrize("dimensions, dest_sync", SIZES)
@pytest.mark.parametrize("kernel, operation", OPERATIONS)
def test_kernel(kernel, operation, dimensions, dest_sync):
    expected, output = run(kernel, operation, False, dimensions, dest_sync)
    assert passed_test(expected, output, DataFormat.Float32)


# A kernel that doesn't compile or doesn't finish raises an exception in run
# and fails here, too.
@pytest.mark.parametrize("kernel, operation", OPERATIONS)
def test_control(kernel, operation):
    expected, output = run(kernel, operation, True, [64, 64], DestSync.Half)
    assert not passed_test(expected, output, DataFormat.Float32)
