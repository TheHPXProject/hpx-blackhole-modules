# Copyright (c) 2026 TheHPXProject
#
# SPDX-License-Identifier: BSL-1.0
# Distributed under the Boost Software License, Version 1.0. (See accompanying
# file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

if(HPX_WITH_TESTS AND HPX_WITH_TESTS_HEADERS)
  add_hpx_header_tests(
    modules.tensix_execution
    HEADERS ${tensix_execution_headers}
    HEADER_ROOT ${PROJECT_SOURCE_DIR}/include
    DEPENDENCIES hpx_tensix_execution
  )
endif()
