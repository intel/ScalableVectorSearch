/*
 * Copyright 2025 Intel Corporation
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#pragma once

// Invoke a provided macro for all SVS-supported datatype combinations
// Used to initialize compute kernels (inner product, l2, cosine) ahead of time
// for multi-arch dispatching
// Important: If a project uses SVS and calls compute kernels on datatype
// combinations not in this list, they will be compiled with their project
// and won't support multi-arch dispatching
#define SVS_FOR_EACH_TYPE_PAIR(M, ...)             \
    M(float, float, __VA_ARGS__)                   \
    M(float, int8_t, __VA_ARGS__)                  \
    M(float, uint8_t, __VA_ARGS__)                 \
    M(float, svs::float16::Float16, __VA_ARGS__)   \
    M(int8_t, float, __VA_ARGS__)                  \
    M(int8_t, int8_t, __VA_ARGS__)                 \
    M(int8_t, uint8_t, __VA_ARGS__)                \
    M(int8_t, svs::float16::Float16, __VA_ARGS__)  \
    M(uint8_t, float, __VA_ARGS__)                 \
    M(uint8_t, int8_t, __VA_ARGS__)                \
    M(uint8_t, uint8_t, __VA_ARGS__)               \
    M(uint8_t, svs::float16::Float16, __VA_ARGS__) \
    M(svs::float16::Float16, float, __VA_ARGS__)   \
    M(svs::float16::Float16, int8_t, __VA_ARGS__)  \
    M(svs::float16::Float16, uint8_t, __VA_ARGS__) \
    M(svs::float16::Float16, svs::float16::Float16, __VA_ARGS__)

// Alias macro for each ISA level to support targeted combinations per ISA
#define SVS_TYPE_PAIRS_AVX2 SVS_FOR_EACH_TYPE_PAIR
#define SVS_TYPE_PAIRS_AVX512 SVS_FOR_EACH_TYPE_PAIR
// AMX has no per-dimension L2/IP/cosine kernels; listing pairs here would declare
// extern templates that no translation unit defines.
#define SVS_TYPE_PAIRS_AMX(M, ...)

// Unpack LEVEL from macro arguments
#define SVS_TYPE_PAIRS_FOR_(LEVEL) SVS_TYPE_PAIRS_##LEVEL
#define SVS_TYPE_PAIRS_FOR(LEVEL, M, ...) SVS_TYPE_PAIRS_FOR_(LEVEL)(M, __VA_ARGS__)

// SPEC wrapper for definition and declaration
#define SVS_DECLARE_ONE_L2(Ea, Eb, SPEC, N, AVX) SPEC struct L2Impl<N, Ea, Eb, AVX>;
#define SVS_DECLARE_ONE_IP(Ea, Eb, SPEC, N, AVX) SPEC struct IPImpl<N, Ea, Eb, AVX>;
#define SVS_DECLARE_ONE_CS(Ea, Eb, SPEC, N, AVX) \
    SPEC struct CosineSimilarityImpl<N, Ea, Eb, AVX>;

// SPEC is `template` for a definition or `extern template` for a declaration.
#define SVS_INSTANTIATE_L2(SPEC, N, LEVEL) \
    SVS_TYPE_PAIRS_FOR(LEVEL, SVS_DECLARE_ONE_L2, SPEC, N, AVX_AVAILABILITY::LEVEL)
#define SVS_INSTANTIATE_IP(SPEC, N, LEVEL) \
    SVS_TYPE_PAIRS_FOR(LEVEL, SVS_DECLARE_ONE_IP, SPEC, N, AVX_AVAILABILITY::LEVEL)
#define SVS_INSTANTIATE_CS(SPEC, N, LEVEL) \
    SVS_TYPE_PAIRS_FOR(LEVEL, SVS_DECLARE_ONE_CS, SPEC, N, AVX_AVAILABILITY::LEVEL)

// All distances are available for the same <SPEC, N, LEVEL> combinations
// We therefore use one macro to do all three in one go
#define SVS_INSTANTIATE_DISTANCES(SPEC, N, LEVEL) \
    SVS_INSTANTIATE_L2(SPEC, N, LEVEL)            \
    SVS_INSTANTIATE_IP(SPEC, N, LEVEL)            \
    SVS_INSTANTIATE_CS(SPEC, N, LEVEL)

// Kept for downstream code that instantiates kernels itself; they cover all type pairs
// regardless of level.
#define DISTANCE_L2_INSTANTIATE_TEMPLATE(N, AVX) \
    SVS_FOR_EACH_TYPE_PAIR(SVS_DECLARE_ONE_L2, template, N, AVX)
#define DISTANCE_L2_EXTERN_TEMPLATE(N, AVX) \
    SVS_FOR_EACH_TYPE_PAIR(SVS_DECLARE_ONE_L2, extern template, N, AVX)
#define DISTANCE_IP_INSTANTIATE_TEMPLATE(N, AVX) \
    SVS_FOR_EACH_TYPE_PAIR(SVS_DECLARE_ONE_IP, template, N, AVX)
#define DISTANCE_IP_EXTERN_TEMPLATE(N, AVX) \
    SVS_FOR_EACH_TYPE_PAIR(SVS_DECLARE_ONE_IP, extern template, N, AVX)
#define DISTANCE_CS_INSTANTIATE_TEMPLATE(N, AVX) \
    SVS_FOR_EACH_TYPE_PAIR(SVS_DECLARE_ONE_CS, template, N, AVX)
#define DISTANCE_CS_EXTERN_TEMPLATE(N, AVX) \
    SVS_FOR_EACH_TYPE_PAIR(SVS_DECLARE_ONE_CS, extern template, N, AVX)
