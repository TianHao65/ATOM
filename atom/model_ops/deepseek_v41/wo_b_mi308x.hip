// SPDX-License-Identifier: MIT
// One CTA reconstructs the two wo_a partials and feeds one or more wo_b tiles.
// Keep the base BF16 boundary, the per-token reciprocal and the MFMA K order.
#include <hip/hip_runtime.h>
namespace {
using V = long __attribute__((ext_vector_type(2)));
using A = float __attribute__((ext_vector_type(4)));
using U = unsigned short;
constexpr int K = 2048;
constexpr int N = 5120;
__device__ __forceinline__ U bf(float x) {
    unsigned bits = __float_as_uint(x);
    return (bits + 0x7fffU + ((bits >> 16) & 1U)) >> 16;
}
__device__ __forceinline__ float amax(float x) {
#pragma unroll
    for (int i = 32; i; i /= 2)
        x = fmaxf(x, __shfl_xor(x, i));
    return x;
}
constexpr int W = 4;
__global__ __launch_bounds__(W * 64) void wo_b_mi308x(const A *__restrict__ part,
                                                      const V *__restrict__ weight,
                                                      const float *__restrict__ sw,
                                                      U *__restrict__ result) {
    constexpr int T = W * 64;
    constexpr int P = K / 4 / T;
    const int tid = threadIdx.x, lane = tid % 64, wave = tid / 64;
    const int tile = blockIdx.x * W + wave;
    __shared__ float maxima[W];
    __shared__ __align__(16) unsigned q[K / 4];
    A x[P], y[P];
    V w[32];
#pragma unroll
    for (int i = 0; i < P; ++i) {
        x[i] = part[i * T + tid];
        y[i] = part[i * T + tid + K / 4];
    }
    __builtin_amdgcn_sched_barrier(0);
#pragma unroll
    for (int j = 0; j < 32; ++j)
        w[j] = weight[(tile * 32 + j) * 64 + lane];
    float ws = sw[tile * 16 + lane % 16];
    __builtin_amdgcn_sched_barrier(0);
    float hi = 0;
#pragma unroll
    for (int i = 0; i < P; ++i) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            x[i][j] = __uint_as_float(unsigned(bf(x[i][j] + y[i][j])) << 16);
            hi = fmaxf(hi, fabsf(x[i][j]));
        }
    }
    hi = amax(hi);
    if (lane == 0)
        maxima[wave] = hi;
    __syncthreads();
#pragma unroll
    for (int i = 0; i < W; ++i)
        hi = fmaxf(hi, maxima[i]);
    const float scale = hi * (1.f / 240.f);
    const float inv = hi > 0 ? __builtin_amdgcn_rcpf(scale) : 0;
#pragma unroll
    for (int i = 0; i < P; ++i) {
        A z = x[i] * inv;
        unsigned a = __builtin_amdgcn_cvt_pk_fp8_f32(z[0], z[1], 0, false);
        q[i * T + tid] = __builtin_amdgcn_cvt_pk_fp8_f32(z[2], z[3], a, true);
    }
    __syncthreads();
    A acc = {};
#pragma unroll
    for (int j = 0; j < 32; ++j) {
        V v = reinterpret_cast<const V *>(q)[j * 4 + lane / 16];
        acc = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(v[0], w[j][0], acc, 0, 0, 0);
        acc = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(v[1], w[j][1], acc, 0, 0, 0);
    }
    if (lane < 16)
        result[tile * 16 + lane] = bf((acc[0] * scale) * ws);
}
} // namespace
extern "C" int launch_wo_b(const A *partial, const V *weight, const float *scale, U *out,
                           hipStream_t stream) {
    wo_b_mi308x<<<N / (16 * W), 64 * W, 0, stream>>>(partial, weight, scale, out);
    return hipGetLastError();
}
