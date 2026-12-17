/*  Copyright (c) 2026 TheHPXProject
 *
 *  SPDX-License-Identifier: BSL-1.0
 *  Distributed under the Boost Software License, Version 1.0. (See accompanying
 *  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)
 */
ENTRY(_start)
SECTIONS
{
    . = 0;
    .text : { KEEP(*(.start)) *(.text .text.*) *(.rodata .rodata.* .srodata .srodata.*) . = ALIGN(4); }
    ASSERT(. <= 0x8000, "the program overlaps the mailbox")
    .data : { *(.data .data.* .sdata .sdata.* .bss .bss.* .sbss .sbss.*) }
    ASSERT(SIZEOF(.data) == 0, "the program must not have global data")
    /DISCARD/ : { *(.comment) *(.riscv.attributes) *(.note*) *(.eh_frame*) }
}
