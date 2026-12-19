// SPDX-License-Identifier: MIT
// One 16-expert tile per CTA. The contiguous groups of 256 columns and
// increasing order of the six partials reproduce the tested MI308X GEMM.
#include <hip/hip_runtime.h>
using b16 = unsigned short;
using b8 = short __attribute__((ext_vector_type(8)));
using f4 = float __attribute__((ext_vector_type(4)));

__global__ void gate_mi308x_six_way(
    const b16* __restrict__ x, const b16* __restrict__ w, b16* y) {
    int lane = threadIdx.x % 64;
    int part = threadIdx.x / 64;
    int tile = blockIdx.x;
    int n = 3 + (part < 2);
    int first = part * 3 + min(part, 2);
    f4 acc = {};
    #pragma unroll
    for (int b = 0; b < 4; ++b) {
        if (b < n) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                int k = (first + b) * 256 + i * 32 + lane / 16 * 8;
                int wk = ((tile * 160 + k / 32) * 64 + lane) * 8;
                b8 v = *reinterpret_cast<const b8*>(x + k);
                b8 r = *reinterpret_cast<const b8*>(w + wk);
                acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(v.lo, r.lo, acc, 0, 0, 0);
                acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(v.hi, r.hi, acc, 0, 0, 0);
            }
        }
    }
    __shared__ float values[6][16];
    if (lane < 16) values[part][lane] = acc[0];
    __syncthreads();
    if (threadIdx.x < 16) {
        float total = 0.f;
        #pragma unroll
        for (int j = 0; j < 6; j++) total += values[j][lane];
        unsigned u = __float_as_uint(total);
        y[tile * 16 + lane] = (u + 0x7fffu + ((u >> 16) & 1)) >> 16;
    }
}

extern "C" int router_mi308x(const b16* x, const b16* w, b16* y, hipStream_t stream) {
    gate_mi308x_six_way<<<24, 384, 0, stream>>>(x, w, y);
    return hipGetLastError();
}
