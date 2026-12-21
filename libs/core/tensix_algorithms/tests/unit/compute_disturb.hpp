//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// Another program for the compute processors, for compute_kernels.cpp: leaves
// the coprocessor in a state that the tile pack doesn't use (values of 16 bits,
// broadcasts by columns, constants of the vector unit, remapped Dst, packing
// that adds to L1). A reset keeps this.

#pragma once

#include <hpx/async_tensix/kernel/kernel_list.hpp>

#include <cstdint>

namespace disturb {

    struct change_state
    {
        std::uint32_t unused = 0;

        void operator()() const
        {
#if defined(COMPILE_FOR_TRISC)
            constexpr auto f16 =
                static_cast<std::uint32_t>(DataFormat::Float16_b);
            [[maybe_unused]] constexpr auto half = ckernel::DstSync::SyncHalf;
#if defined(LLK_TRISC_UNPACK)
            _llk_unpack_hw_configure_<false>(f16, f16, f16, f16, 4, 4, 1, 1);
            _llk_unpack_A_init_<BroadcastType::NONE, false,
                EltwiseBinaryReuseDestType::NONE, false>(
                1, 0, ckernel::DEFAULT_TENSOR_SHAPE, f16, f16);
            switch_config_context(unp_cfg_context);
#elif defined(LLK_TRISC_MATH)
            _llk_math_pack_sync_init_<half, false>();
            _llk_math_hw_configure_<false>(f16, f16);
            _llk_math_reconfig_remap_(true);
            TTI_SFPLOADI(0, 0, 0x4567);
            TTI_SFPCONFIG(0, 11, 0);
            TTI_SFPCONFIG(0, 12, 0);
            TTI_SFPCONFIG(0, 13, 0);
            TTI_SFPCONFIG(0, 14, 0);
            TTI_SFPENCC(0, 0, 0, 10);
            TTI_SETRWC(ckernel::p_setrwc::CLR_NONE, 0, 5, 3, 9, 0xf);
            _llk_math_wait_for_dest_available_<half>();
            _llk_math_dest_section_done_<half, false>();
#else
            _llk_pack_hw_configure_<false, PackMode::Default>(f16, f16, 128);
            _llk_pack_init_<PackMode::Default, false>(
                f16, ckernel::FACE_R_DIM, ckernel::TILE_C_DIM, 4, 1, false);
            _llk_pack_dest_init_<half, false>();
            _llk_pack_reconfig_l1_acc_(1);
            ckernel::packer::select_packer_dest_registers<half>();
#endif
#endif
        }
    };

    HPX_TENSIX_KERNELS(change_state);
}    // namespace disturb
