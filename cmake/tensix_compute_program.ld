/*  Copyright (c) 2026 TheHPXProject
 *
 *  SPDX-License-Identifier: BSL-1.0
 *  Distributed under the Boost Software License, Version 1.0. (See accompanying
 *  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)
 *
 * The program of a compute processor: the code in L1 at program_address
 * (--defsym), the initial values of the global data behind it (the sizes of
 * compute_program_size in protocol.hpp). boot.h's
 * do_crt0 copies them to the processor's local memory (4 KB, 512 bytes of it
 * for the stack, as in tt-llk's memory.blackhole.ld).
 */
ENTRY(_start)
MEMORY
{
    CODE  : ORIGIN = program_address, LENGTH = 32K
    INIT  : ORIGIN = program_address + 32K, LENGTH = 4K
    LOCAL : ORIGIN = 0xffb00000, LENGTH = 3584
}
__stack_top = 0xffb01000;
__instrn_buffer = 0xffe40000;
SECTIONS
{
    .text : { KEEP(*(.init)) *(.text .text.*) . = ALIGN(16); } > CODE
    .ldm_data :
    {
        . = ALIGN(4);
        __ldm_data_start = .;
        *(.rodata .rodata.* .srodata .srodata.*)
        __init_array_start = .;
        KEEP(*(SORT_BY_INIT_PRIORITY(.init_array.*))) KEEP(*(.init_array))
        __init_array_end = .;
        *(.data .data.* .sdata .sdata.*)
        . = ALIGN(4);
        __ldm_data_end = .;
    } > LOCAL AT> INIT
    __loader_init_start = LOADADDR(.ldm_data);
    __loader_init_end = LOADADDR(.ldm_data) + SIZEOF(.ldm_data);
    __global_pointer$ = 0xffb00800;
    .bss (NOLOAD) :
    {
        __ldm_bss_start = .;
        *(.sbss .sbss.* .bss .bss.* COMMON)
        . = ALIGN(4);
        __ldm_bss_end = .;
    } > LOCAL
    /DISCARD/ : { *(.comment) *(.riscv.attributes) *(.note*) *(.eh_frame*) }
}
