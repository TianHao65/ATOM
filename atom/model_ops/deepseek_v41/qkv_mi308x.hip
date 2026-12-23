// SPDX-License-Identifier: MIT
// MI308X FP8 M=1 projection in AITER's pre-shuffled [N/16,K/16,16,16] layout.
#include <hip/hip_runtime.h>

namespace {
using U16 = unsigned short;
using Vec = long __attribute__((ext_vector_type(2)));
using Acc = float __attribute__((ext_vector_type(4)));
constexpr int N = 1792;
constexpr int K = 5120;

__device__ __forceinline__ U16 to_bf16(float value) {
    unsigned bits = __float_as_uint(value);
    return (bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16;
}

template<int Waves, int Depth>
__global__ __launch_bounds__(64 * Waves) void wqkv_a_mi308x(
    const Vec* __restrict__ x, const Vec* __restrict__ w,
    const float* __restrict__ xs, const float* __restrict__ ws,
    U16* __restrict__ out) {
    constexpr int loops = K / 64 / Waves;
    static_assert(loops % Depth == 0);
    const int lane = threadIdx.x % 64;
    const int wave = threadIdx.x / 64;
    const int tile = blockIdx.x;
    __shared__ Vec input[K / 16];
    {
        constexpr int per = (K / 16 + Waves * 64 - 1) / (Waves * 64);
        Vec data[per];
        #pragma unroll
        for (int i = 0; i < per; ++i) {
            int j = threadIdx.x + i * Waves * 64;
            if (j < K / 16) data[i] = x[j];
        }
        __builtin_amdgcn_sched_barrier(0);
        #pragma unroll
        for (int i = 0; i < per; ++i) {
            int j = threadIdx.x + i * Waves * 64;
            if (j < K / 16) input[j] = data[i];
        }
        __syncthreads();
    }
    const float xscale = xs[0];
    const float wscale = ws[tile * 16 + lane % 16];
    // Each 64-wide K tile follows FlyDSL's (8,4,2) permutation with
    // strides (1,16,8). For Waves=1 the 160 MFMAs update one FP32
    // accumulator in order, then scale by x and finally by the weight.
    Acc c = {};
    #pragma unroll 1
    for (int i = 0; i < loops; i += Depth) {
        Vec wx[Depth], xx[Depth];
        #pragma unroll
        for (int j = 0; j < Depth; ++j) {
            int t = i + j + loops * wave;
            wx[j] = w[(tile * (K / 64) + t) * 64 + lane];
        }
        // Keep all independent weight loads ahead of the MFMA dependency chain.
        // This is a compiler scheduling barrier, not a device fence.
        __builtin_amdgcn_sched_barrier(0);
        #pragma unroll
        for (int j = 0; j < Depth; ++j) {
            int t = i + j + loops * wave;
            int row = t * 4 + lane / 16;
            xx[j] = input[row];
        }
        #pragma unroll
        for (int j = 0; j < Depth; ++j) {
            c = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(
                xx[j][0], wx[j][0], c, 0, 0, 0);
            c = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(
                xx[j][1], wx[j][1], c, 0, 0, 0);
        }
    }
    if constexpr (Waves == 1) {
        if (lane < 16)
            out[tile * 16 + lane] = to_bf16((c[0] * xscale) * wscale);
    } else {
        // These variants change the accumulation order. Qualify separately.
        __shared__ float part[Waves][16];
        if (lane < 16) part[wave][lane] = c[0];
        __syncthreads();
        if (threadIdx.x < 16) {
            float total = part[0][lane];
            #pragma unroll
            for (int i = 1; i < Waves; ++i) total += part[i][lane];
            out[tile * 16 + lane] = to_bf16((total * xscale) * wscale);
        }
    }
}
} // namespace

extern "C" int qkv_mi308x(int split, const Vec* x, const Vec* w, const float* xs,
                          const float* ws, U16* y, hipStream_t stream) {
    if (split == 1) {
        wqkv_a_mi308x<1, 40><<<N / 16, 64, 0, stream>>>(x, w, xs, ws, y);
    } else if (split == 8) {
        wqkv_a_mi308x<8, 10><<<N / 16, 512, 0, stream>>>(x, w, xs, ws, y);
    } else {
        return hipErrorInvalidValue;
    }
    return hipGetLastError();
}
