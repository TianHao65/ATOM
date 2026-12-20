// SPDX-License-Identifier: MIT
#include <hip/hip_runtime.h>

namespace {
using Bf16x8 = short __attribute__((ext_vector_type(8)));
using Float4 = float __attribute__((ext_vector_type(4)));
constexpr int kRows = 32320;
constexpr int kHidden = 5120;

// The reference gfx942 GEMM splits each 256 columns into four 64-wide
// partials. Keep that order even when a single wave computes the whole tile.
__global__ void v41_lm_head_ordered(const Bf16x8* __restrict__ x,
                                    const Bf16x8* __restrict__ weight,
                                    unsigned short* __restrict__ logits) {
    const int lane = threadIdx.x;
    const int tile = blockIdx.x;
    Float4 accum[4] = {};
    #pragma unroll 2
    for (int block = 0; block < kHidden / 256; ++block) {
        #pragma unroll
        for (int part = 0; part < 4; ++part) {
            #pragma unroll
            for (int half = 0; half < 2; ++half) {
                const int t = block * 8 + part * 2 + half;
                Bf16x8 a = x[t * 4 + lane / 16];
                Bf16x8 b = weight[(tile * (kHidden / 32) + t) * 64 + lane];
                accum[part] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(
                    a.lo, b.lo, accum[part], 0, 0, 0);
                accum[part] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(
                    a.hi, b.hi, accum[part], 0, 0, 0);
            }
        }
    }
    if (lane < 16) {
        const float sum = accum[0][0] + accum[1][0] + accum[2][0] + accum[3][0];
        const unsigned bits = __float_as_uint(sum);
        logits[tile * 16 + lane] = (bits + 0x7fffu + ((bits >> 16) & 1)) >> 16;
    }
}
}  // namespace

extern "C" int lm_head_mi308x(const Bf16x8* x, const Bf16x8* weight,
                              unsigned short* logits, hipStream_t stream) {
    v41_lm_head_ordered<<<kRows / 16, 64, 0, stream>>>(x, weight, logits);
    return hipGetLastError();
}
