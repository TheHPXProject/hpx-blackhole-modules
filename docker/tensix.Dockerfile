# Copyright (c) 2026 TheHPXProject
#
# SPDX-License-Identifier: BSL-1.0
# Distributed under the Boost Software License, Version 1.0. (See accompanying
# file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

# Images for building and testing with the Tensix cores of Blackhole cards
# without a card, in Tenstorrent's simulator. Built by the workflow
# .github/workflows/tensix_image.yml, two targets:
#
# build-env  Ubuntu 24.04 with what HPX needs to build, Tenstorrent's compiler
#            for the Tensix cores (sfpi, in /opt/tenstorrent/sfpi), its
#            simulator (ttsim, in /opt/tenstorrent/ttsim) and the headers of
#            tt-metal for the compute processors (tt_metal_llk, in
#            /opt/tenstorrent/tt-metal). The CI of this repository builds HPX
#            with the modules in it.
# hpx        build-env and HPX with the distributed runtime, the TCP
#            parcelport and supervision, built with the modules of this
#            repository (the build context) and installed in /opt/hpx.
#            Applications that use the modules, like AccretiX, build and run
#            their tests in it.
#
# Ubuntu 24.04, as sfpi and ttsim need a newer glibc than HPX's own build
# images have.

ARG BASE_IMAGE=ubuntu:24.04

###############################################################################
FROM ${BASE_IMAGE} AS build-env

# the version of sfpi that tt-metal v0.85.0-rc1 uses (tt_metal/sfpi-version)
ARG SFPI_VERSION=8.6.0
ARG SFPI_SHA256=e24625f15442b4a14974bfc511fb0f4e93d8501dc1ac06eeb84bf8d2cb258c38
ARG TTSIM_VERSION=1.19.0
ARG TTSIM_SHA256=8213c41249872cfc7f582b4cf6fa4a85df4958d337fb6f4e9dfdd34e7501a215

ENV DEBIAN_FRONTEND=noninteractive

# python3 runs hpxrun.py, which starts several localities for the tests.
# Of Boost, HPX needs only the headers here: libboost-all-dev would bring MPI
# and ssh along. (Boost.Context is needed on the RISC-V cores of the card,
# not on x86, where HPX switches contexts itself.)
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        build-essential ca-certificates ccache cmake curl git \
        libboost-dev libhwloc-dev ninja-build python3 xz-utils && \
    rm -rf /var/lib/apt/lists/*

# The releases of github.com/tenstorrent/sfpi and github.com/tenstorrent/ttsim,
# checked against the digests of their release pages
RUN set -eu; \
    cd /tmp; \
    curl -fsSL -o sfpi.deb \
        "https://github.com/tenstorrent/sfpi/releases/download/${SFPI_VERSION}/sfpi_${SFPI_VERSION}_x86_64_debian.deb"; \
    echo "${SFPI_SHA256}  sfpi.deb" | sha256sum --check --strict; \
    apt-get update; \
    apt-get install -y --no-install-recommends ./sfpi.deb; \
    rm -rf sfpi.deb /var/lib/apt/lists/*; \
    mkdir -p /opt/tenstorrent/ttsim; \
    curl -fsSL -o /opt/tenstorrent/ttsim/libttsim_bh.so \
        "https://github.com/tenstorrent/ttsim/releases/download/v${TTSIM_VERSION}/libttsim_bh.so"; \
    echo "${TTSIM_SHA256}  /opt/tenstorrent/ttsim/libttsim_bh.so" \
        | sha256sum --check --strict; \
    /opt/tenstorrent/sfpi/compiler/bin/riscv-tt-elf-g++ --version | head -n 1

# found by cmake/HPX_SetupTensix.cmake
ENV SFPI_ROOT=/opt/tenstorrent/sfpi
ENV TTSIM_ROOT=/opt/tenstorrent/ttsim

# The headers of tt-llk and of tt-metal's LLK API, for programs that run on the
# compute processors: the CMake package tt_metal_llk of our fork of tt-metal,
# which installs them from v0.85.0-rc1. Only headers, tt-metal isn't built.
ARG TT_METAL_REF=a75cf7f58848b1345a3569ca3d998478f754ca38
RUN set -eu; \
    git init -q /tmp/tt-metal; \
    cd /tmp/tt-metal; \
    git remote add origin https://github.com/TheHPXProject/tt-metal.git; \
    git sparse-checkout set --no-cone /LICENSE /tt_metal/sfpi-version \
        /tt_metal/llk_headers/ /tt_metal/tt-llk/ /tt_metal/hw/ \
        /tt_metal/hostdevcommon/; \
    git fetch -q --depth 1 --filter=blob:none origin "${TT_METAL_REF}"; \
    git checkout -q FETCH_HEAD; \
    grep -q "^sfpi_version='${SFPI_VERSION}'" tt_metal/sfpi-version; \
    cmake -S tt_metal/llk_headers -B build \
        -DCMAKE_INSTALL_PREFIX=/opt/tenstorrent/tt-metal; \
    cmake --install build; \
    cd /; \
    rm -rf /tmp/tt-metal

# found by find_package(tt_metal_llk)
ENV tt_metal_llk_ROOT=/opt/tenstorrent/tt-metal

LABEL org.opencontainers.image.description="Build environment for HPX with the Tensix cores of Blackhole cards, simulated (sfpi ${SFPI_VERSION}, ttsim ${TTSIM_VERSION}, headers of tt-metal ${TT_METAL_REF})"

###############################################################################
FROM build-env AS hpx

ARG HPX_REF=master
ARG HPX_REPOSITORY=https://github.com/TheHPXProject/hpx.git
ARG BUILD_JOBS=4

# The modules of this repository, kept in the image: HPX's package refers to
# them for nothing at run time, but their sources show what the image has
COPY . /opt/src/hpx-blackhole-modules

# A commit or a branch; a commit can't be cloned directly
RUN set -eu; \
    git init -q /tmp/hpx; \
    cd /tmp/hpx; \
    git remote add origin "${HPX_REPOSITORY}"; \
    git fetch -q --depth 1 origin "${HPX_REF}"; \
    git checkout -q FETCH_HEAD; \
    cmake -S . -B build -G Ninja \
        -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_INSTALL_PREFIX=/opt/hpx \
        -DHPX_WITH_EXTERNAL_MODULES=/opt/src/hpx-blackhole-modules \
        -DHPX_WITH_TENSIX=ON \
        -DHPX_WITH_DISTRIBUTED_RUNTIME=ON \
        -DHPX_WITH_NETWORKING=ON \
        -DHPX_WITH_PARCELPORT_TCP=ON \
        -DHPX_WITH_SUPERVISION=ON \
        -DHPX_WITH_FETCH_ASIO=ON \
        -DHPX_WITH_MALLOC=system \
        -DHPX_WITH_EXAMPLES=OFF \
        -DHPX_WITH_TESTS=OFF; \
    cmake --build build -j "${BUILD_JOBS}"; \
    cmake --install build; \
    git rev-parse HEAD > /opt/hpx/hpx-revision; \
    cd /; \
    rm -rf /tmp/hpx

ENV CMAKE_PREFIX_PATH=/opt/hpx
ENV PATH=/opt/hpx/bin:${PATH}
ENV LD_LIBRARY_PATH=/opt/hpx/lib

LABEL org.opencontainers.image.description="HPX with the modules for Blackhole cards and the Tensix cores, simulated"
