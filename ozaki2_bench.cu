// =====================================================================================================================
// ozaki2_bench.cu -- Standalone single-source Ozaki Scheme II benchmark (FP32 & FP64 via INT8 matrix cores)
// =====================================================================================================================
//
// Compiles cleanly on both AMD ROCm (HIP) and NVIDIA CUDA via nobcpp.cpp, or directly:
//   AMD:    hipcc -std=c++20 -O3 -x hip --offload-arch=gfx1201 -DOZ2_GPU_HIP -DOZ2_HAS_HIPBLASLT \
//                 ozaki2_bench.cu -lamdhip64 -lrocblas -lhipblaslt -lpthread -o ozaki2_bench
//   NVIDIA: nvcc  -std=c++20 -O3 -arch=sm_80 -DOZ2_GPU_CUDA \
//                 ozaki2_bench.cu -lcublas -lpthread -o ozaki2_bench
//
// Overview (5-phase Residue Number System / CRT GEMM, all inputs/outputs row-major):
//   Phase 1 - Scale       Choose per-row power-of-2 shift s^A_i and per-col shift s^B_j so scaled entries fit in
//                         p bits (p = 24 for FP32, p = 53 for FP64). Truncating to integers is the ONLY lossy step.
//   Phase 2 - Reduce      Map each scaled integer mod m_c into balanced INT8 [-128, 127] via division-free Barrett.
//   Phase 3 - INT8 GEMMs  Run Q exact INT8 x INT8 -> INT32 GEMMs (Q = 8 for FP32, Q = 15..16 for FP64).
//                         Since |u*v| <= 128^2 = 16384, INT32 accumulation is 100% exact for K <= 131,071.
//   Phase 4 - Epilogue    Reduce each INT32 GEMM output mod m_c into 1-byte unsigned residues in [0, m_c).
//   Phase 5 - Reconstruct Combine residues via CRT (128-bit for FP32, 256-bit for FP64), round ONCE to IEEE
//                         FP32/FP64 (ties-to-even), and undo the power-of-2 shift 2^{-(s^A_i + s^B_j)}.
//
// References:
//   [1] Ozaki, Uchino & Imamura (2025), "Ozaki Scheme II", arXiv:2504.08009
//   [2] Mazumder, Calotoiu & Hoefler (2026), "FP64 Is All You Want, INT8 Is All You Need", arXiv:2609.37693

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <type_traits>
#include <vector>

// =====================================================================================================================
// 1. HIP / CUDA portability layer & minimal RAII device buffer
// =====================================================================================================================
#if defined(OZ2_GPU_HIP)
#include <hip/hip_runtime.h>
#if __has_include(<rocblas/rocblas.h>)
#include <rocblas/rocblas.h>
#else
#include <rocblas.h>
#endif
#if defined(OZ2_HAS_HIPBLASLT)
#include <hipblaslt/hipblaslt.h>
#endif
using gpuError_t    = hipError_t;
using gpuDeviceProp = hipDeviceProp_t;
using blasHandle    = rocblas_handle;
#define GPU_SUCCESS            hipSuccess
#define gpuGetErrorString      hipGetErrorString
#define gpuMalloc              hipMalloc
#define gpuFree                hipFree
#define gpuMemset              hipMemset
#define gpuMemcpy              hipMemcpy
#define gpuMemcpyHostToDevice  hipMemcpyHostToDevice
#define gpuMemcpyDeviceToHost  hipMemcpyDeviceToHost
#define gpuDeviceSynchronize   hipDeviceSynchronize
#define gpuGetLastError        hipGetLastError
#define gpuGetDeviceProperties hipGetDeviceProperties
#elif defined(OZ2_GPU_CUDA)
#include <cublas_v2.h>
#include <cuda_runtime.h>
using gpuError_t    = cudaError_t;
using gpuDeviceProp = cudaDeviceProp;
using blasHandle    = cublasHandle_t;
#define GPU_SUCCESS            cudaSuccess
#define gpuGetErrorString      cudaGetErrorString
#define gpuMalloc              cudaMalloc
#define gpuFree                cudaFree
#define gpuMemset              cudaMemset
#define gpuMemcpy              cudaMemcpy
#define gpuMemcpyHostToDevice  cudaMemcpyHostToDevice
#define gpuMemcpyDeviceToHost  cudaMemcpyDeviceToHost
#define gpuDeviceSynchronize   cudaDeviceSynchronize
#define gpuGetLastError        cudaGetLastError
#define gpuGetDeviceProperties cudaGetDeviceProperties
#else
#error "Define OZ2_GPU_HIP or OZ2_GPU_CUDA"
#endif

using u64 = unsigned long long;

static void check_gpu(gpuError_t e, const char* what) {
    if (e != GPU_SUCCESS) throw std::runtime_error(std::string(what) + ": " + gpuGetErrorString(e));
}

#if defined(OZ2_GPU_HIP)
static void check_blas(rocblas_status s, const char* what) {
    if (s != rocblas_status_success) throw std::runtime_error(std::string(what) + ": " + rocblas_status_to_string(s));
}
#if defined(OZ2_HAS_HIPBLASLT)
static void check_blaslt(hipblasStatus_t s, const char* what) {
    if (s != HIPBLAS_STATUS_SUCCESS)
        throw std::runtime_error(std::string(what) + ": hipBLASLt status " + std::to_string((int)s));
}
#endif
#else
static void check_blas(cublasStatus_t s, const char* what) {
    if (s != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error(std::string(what) + ": cuBLAS status " + std::to_string((int)s));
}
#endif

static double now_sec() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

template <class T> struct GpuBuf {
    T* ptr = nullptr;
    size_t count = 0;

    explicit GpuBuf(size_t n) : count(n) { check_gpu(gpuMalloc(&ptr, n * sizeof(T)), "gpuMalloc"); }
    ~GpuBuf() { if (ptr) (void)gpuFree(ptr); }
    GpuBuf(const GpuBuf&) = delete;
    GpuBuf& operator=(const GpuBuf&) = delete;

    void copy_from(const std::vector<T>& h) {
        check_gpu(gpuMemcpy(ptr, h.data(), h.size() * sizeof(T), gpuMemcpyHostToDevice), "H2D");
    }
    void copy_to(std::vector<T>& h) const {
        check_gpu(gpuMemcpy(h.data(), ptr, h.size() * sizeof(T), gpuMemcpyDeviceToHost), "D2H");
    }
};

// =====================================================================================================================
// 2. Pairwise-coprime INT8 moduli (m <= 256) & host-side CRT precomputation
// =====================================================================================================================
// Dynamic range condition: product P = prod(m_c) must exceed 2 * K * (2^p - 1)^2 so every signed inner product
// in [-K*(2^p - 1)^2, +K*(2^p - 1)^2] is uniquely represented modulo P.
//   FP32 (p = 24), Q = 8:  P = 1.359e19 < 2^64 (fits in 1 uint64!), exact for K <= 25,063.
//   FP64 (p = 53), Q = 15: log2(P) = 118.00, exact for K <= 2,052.
//   FP64 (p = 53), Q = 16: log2(P) = 125.63, exact for K <= 131,071 (INT32 GEMM accumulator ceiling).
static constexpr int kModuliFP32[8]  = {256, 253, 251, 249, 247, 245, 241, 239};
static constexpr int kModuliFP64[16] = {256, 253, 251, 249, 247, 241, 239, 235,
                                        233, 229, 227, 223, 217, 211, 199, 197};

static constexpr int kBatch   = 8;  // 8 channels per pass avoids 16-way L2/TLB write thrashing at N=12288
static constexpr int kMaxCh64 = 16;
static constexpr int kLimbs64 = 4;  // 4 x 64-bit = 256-bit exact integer CRT for FP64

struct ChannelBatch {
    int count;
    uint32_t m[kBatch];
    uint32_t mu[kBatch];          // Barrett reciprocal: floor(2^32 / m)
    uint32_t two32_mod_m[kBatch]; // 2^32 mod m (splits 53-bit reduction into two 32-bit Barrett steps)
    int half[kBatch];             // (m - 1) / 2: threshold mapping [0, m) -> balanced INT8 [-128, 127]
};

struct CrtParams32 {
    int channels; // 8
    u64 P;        // Product of moduli (< 2^64)
    u64 C[8];     // CRT basis C_c = (P / m_c) * ((P / m_c)^{-1} mod m_c)
    float f[8];   // C_c / P for fast quotient estimate q = round(sum r_c * f_c)
};

struct CrtParams64 {
    int channels; // 15 or 16
    u64 P[kLimbs64];
    u64 C[kMaxCh64][kLimbs64];
    float f[kMaxCh64]; // FP32 C_c / P: q < 4096 so float error < 0.004, repaired by crt_center (ZERO FP64 ops!)
};

static int64_t inv_mod(int64_t a, int64_t m) {
    int64_t g = m, a1 = ((a % m) + m) % m, x = 0, x1 = 1;
    while (a1) {
        int64_t q = g / a1;
        std::tie(g, a1) = std::make_pair(a1, g - q * a1);
        std::tie(x, x1) = std::make_pair(x1, x - q * x1);
    }
    if (g != 1) throw std::runtime_error("Moduli are not pairwise coprime");
    return ((x % m) + m) % m;
}

static void host_mul_u64(u64 x[kLimbs64], u64 mult) {
    __extension__ typedef unsigned __int128 u128;
    u128 carry = 0;
    for (int k = 0; k < kLimbs64; k++) {
        u128 p = (u128)x[k] * mult + carry;
        x[k] = (u64)p;
        carry = p >> 64;
    }
}

static double host_to_double(const u64 x[kLimbs64]) {
    double v = 0.0;
    for (int k = kLimbs64 - 1; k >= 0; k--) v = v * 18446744073709551616.0 + (double)x[k];
    return v;
}

static CrtParams32 build_crt32() {
    CrtParams32 cp{};
    cp.channels = 8;
    cp.P = 1;
    for (int i = 0; i < 8; i++) cp.P *= (u64)kModuliFP32[i];
    for (int i = 0; i < 8; i++) {
        u64 mi = (u64)kModuliFP32[i];
        u64 Pi = cp.P / mi;
        cp.C[i] = Pi * (u64)inv_mod((int64_t)(Pi % mi), (int64_t)mi);
        cp.f[i] = (float)((double)cp.C[i] / (double)cp.P);
    }
    return cp;
}

static CrtParams64 build_crt64(int K) {
    if (K > 131071) throw std::runtime_error("K exceeds INT32 accumulator exactness limit (131,071)");
    CrtParams64 cp{};
    cp.channels = (K <= 2052) ? 15 : 16;
    cp.P[0] = 1;
    for (int i = 0; i < cp.channels; i++) host_mul_u64(cp.P, (u64)kModuliFP64[i]);

    const double P_d = host_to_double(cp.P);
    for (int i = 0; i < cp.channels; i++) {
        u64 mi = (u64)kModuliFP64[i];
        cp.C[i][0] = 1;
        int64_t Pi_mod = 1;
        for (int j = 0; j < cp.channels; j++) {
            if (j != i) {
                host_mul_u64(cp.C[i], (u64)kModuliFP64[j]);
                Pi_mod = (Pi_mod * kModuliFP64[j]) % (int64_t)mi;
            }
        }
        host_mul_u64(cp.C[i], (u64)inv_mod(Pi_mod, (int64_t)mi));
        cp.f[i] = (float)(host_to_double(cp.C[i]) / P_d);
    }
    return cp;
}

static ChannelBatch make_batch(const int* moduli, int c0, int count) {
    ChannelBatch cb{};
    cb.count = count;
    for (int c = 0; c < count; c++) {
        uint32_t m = (uint32_t)moduli[c0 + c];
        cb.m[c]           = m;
        cb.mu[c]          = (uint32_t)((1ULL << 32) / m);
        cb.two32_mod_m[c] = (uint32_t)((1ULL << 32) % m);
        cb.half[c]        = (int)((m - 1) / 2);
    }
    return cb;
}

// =====================================================================================================================
// 3. Device arithmetic helpers: 32-bit Barrett reduction, multi-limb CRT, and ties-to-even rounding
// =====================================================================================================================
// Exact u mod m in [0, m) for 32-bit unsigned u and 2 <= m <= 256 using only integer multiply-high (zero divisions).
__device__ __forceinline__ uint32_t barrett_u32(uint32_t u, uint32_t m, uint32_t mu) {
    uint32_t r = u - __umulhi(u, mu) * m;
    return r >= m ? r - m : r;
}

__device__ __forceinline__ uint8_t mod_i32_unsigned(int32_t x, uint32_t m, uint32_t mu) {
    const bool neg = x < 0;
    uint32_t r = barrett_u32(neg ? (0u - (uint32_t)x) : (uint32_t)x, m, mu);
    if (neg && r) r = m - r;
    return (uint8_t)r;
}

// Signed x mod m mapped to balanced INT8 in [-floor(m/2), floor((m-1)/2)] subset [-128, 127].
__device__ __forceinline__ int8_t to_balanced_i8(uint32_t r, bool neg, uint32_t m, int half) {
    if (neg && r) r = m - r;
    const int ri = (int)r;
    return (int8_t)(ri > half ? ri - (int)m : ri);
}

__device__ __forceinline__ int8_t mod_i32_balanced(int32_t x, uint32_t m, uint32_t mu, int half) {
    const bool neg = x < 0;
    const uint32_t r = barrett_u32(neg ? (0u - (uint32_t)x) : (uint32_t)x, m, mu);
    return to_balanced_i8(r, neg, m, half);
}

// Exact 53-bit signed integer mod m using two 32-bit Barrett steps (avoids slow FP64 division on consumer GPUs).
__device__ __forceinline__ int8_t mod_i53_balanced(int64_t x, uint32_t m, uint32_t mu, uint32_t two32_mod_m, int half) {
    const bool neg = x < 0;
    const u64 u = neg ? (0ULL - (u64)x) : (u64)x;
    const uint32_t r_lo = barrett_u32((uint32_t)u, m, mu);
    const uint32_t comb = (uint32_t)(u >> 32) * two32_mod_m + r_lo; // < 2^21 * 256 + 256 < 2^30
    return to_balanced_i8(barrett_u32(comb, m, mu), neg, m, half);
}

template <int L> __device__ __forceinline__ void big_mac(u64 x[L], const u64 c[L], u64 r) {
    u64 carry = 0;
#pragma unroll
    for (int k = 0; k < L; k++) {
        u64 lo = c[k] * r, hi = __umul64hi(c[k], r);
        u64 s = x[k] + lo;  hi += (s < lo);
        u64 s2 = s + carry; hi += (s2 < s);
        x[k] = s2;
        carry = hi;
    }
}

template <int L> __device__ __forceinline__ void big_add(u64 x[L], const u64 y[L]) {
    u64 carry = 0;
#pragma unroll
    for (int k = 0; k < L; k++) {
        u64 s = x[k] + y[k];   u64 c1 = s < y[k];
        u64 s2 = s + carry;    u64 c2 = s2 < s;
        x[k] = s2;
        carry = c1 | c2;
    }
}

template <int L> __device__ __forceinline__ void big_sub(u64 x[L], const u64 y[L]) {
    u64 borrow = 0;
#pragma unroll
    for (int k = 0; k < L; k++) {
        u64 d = x[k] - y[k];   u64 b1 = x[k] < y[k];
        u64 d2 = d - borrow;   u64 b2 = d < borrow;
        x[k] = d2;
        borrow = b1 | b2;
    }
}

template <int L> __device__ __forceinline__ bool big_neg(const u64 x[L]) { return (x[L - 1] >> 63) != 0; }

// Repair any off-by-one in the floating-point quotient q so X lands in the balanced interval [-P/2, +P/2].
template <int L> __device__ __forceinline__ void crt_center(u64 X[L], const u64 P[L]) {
    for (int it = 0; it < 4; it++) {
        u64 t[L];
#pragma unroll
        for (int k = 0; k < L; k++) t[k] = P[k];
        big_sub<L>(t, X);
        big_sub<L>(t, X); // t = P - 2X; negative iff X > P/2
        if (!big_neg<L>(t)) break;
        big_sub<L>(X, P);
    }
    for (int it = 0; it < 4; it++) {
        u64 t[L];
#pragma unroll
        for (int k = 0; k < L; k++) t[k] = P[k];
        big_add<L>(t, X);
        big_add<L>(t, X); // t = P + 2X; negative iff X < -P/2
        if (!big_neg<L>(t)) break;
        big_add<L>(X, P);
    }
}

// Convert exact signed 256-bit integer X * 2^e2 to IEEE FP64 with a single round-to-nearest-even (ZERO FP64 ALU ops!).
__device__ __forceinline__ double big256_to_double(u64 x[kLimbs64], int e2) {
    const bool neg = big_neg<kLimbs64>(x);
    if (neg) {
        u64 zero[kLimbs64] = {0, 0, 0, 0};
        big_sub<kLimbs64>(zero, x);
#pragma unroll
        for (int k = 0; k < kLimbs64; k++) x[k] = zero[k];
    }
    int top = -1;
    for (int k = kLimbs64 - 1; k >= 0; k--) {
        if (x[k]) { top = 64 * k + 63 - __clzll((long long)x[k]); break; }
    }
    if (top < 0) return 0.0;

    u64 mant;
    int exp;
    if (top < 53) {
        int lz = 52 - top;
        mant = x[0] << lz;
        exp = -lz;
    } else {
        const int sh = top - 52;
        const int limb = sh / 64, off = sh % 64;
        u64 bits = x[limb] >> off;
        if (off && limb + 1 < kLimbs64) bits |= x[limb + 1] << (64 - off);
        mant = bits & ((1ULL << 53) - 1);

        const int rb = sh - 1;
        const bool round_bit = (x[rb / 64] >> (rb % 64)) & 1;
        bool sticky = false;
        for (int k = 0; k < kLimbs64 && 64 * k < rb; k++) {
            const int nb = (rb - 64 * k < 64) ? (rb - 64 * k) : 64;
            sticky |= (x[k] & (nb == 64 ? ~0ULL : ((1ULL << nb) - 1))) != 0;
        }
        exp = sh;
        if (round_bit && (sticky || (mant & 1))) {
            mant++;
            if (mant >> 53) { mant >>= 1; exp++; }
        }
    }
    // mant is normalized in [2^52, 2^53 - 1]; pack IEEE-754 bits directly without FP64 ldexp!
    const int bexp = exp + e2 + 52 + 1023;
    if (bexp >= 1 && bexp <= 2046) {
        const u64 bits = ((u64)neg << 63) | ((u64)bexp << 52) | (mant & ((1ULL << 52) - 1));
        return __longlong_as_double((long long)bits);
    }
    const double r = ldexp((double)mant, exp + e2);
    return neg ? -r : r;
}

// =====================================================================================================================
// 4. Ozaki Scheme II GPU Kernels (Zero-FP64 Phase 1/2/5 + Vectorized Phase 4 + Fused Final Epilogue)
// =====================================================================================================================
static constexpr int kTileMN = 128; // Padding multiple for INT8 matrix cores
static constexpr int kTileK  = 32;
static int round_up(int x, int to) { return (x + to - 1) / to * to; }

// ---- Phase 1: Zero-FP64 bit-level biased exponent extraction & parallel 2D column scaling
template <class T> __device__ __forceinline__ uint32_t biased_exp(T v);
template <> __device__ __forceinline__ uint32_t biased_exp<float>(float v) {
    return (__float_as_uint(v) >> 23) & 0xFFu;
}
template <> __device__ __forceinline__ uint32_t biased_exp<double>(double v) {
    return (uint32_t)(((u64)__double_as_longlong(v) >> 52) & 0x7FFULL);
}

template <class T> __device__ __forceinline__ int shift_from_bexp(uint32_t bexp) {
    if (bexp == 0) return 0;
    if constexpr (std::is_same_v<T, float>) return 150 - (int)bexp;  // 23 - (bexp - 127)
    else                                    return 1075 - (int)bexp; // 52 - (bexp - 1023)
}

template <class T> __global__ void scale_rows_kernel(const T* A, int K, int* shift) {
    __shared__ uint32_t partial[256];
    const int i = blockIdx.x;
    uint32_t best = 0;
    for (int h = threadIdx.x; h < K; h += blockDim.x) {
        uint32_t e = biased_exp(A[(size_t)i * K + h]);
        if (e > best) best = e;
    }
    partial[threadIdx.x] = best;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s /= 2) {
        if ((int)threadIdx.x < s && partial[threadIdx.x + s] > partial[threadIdx.x])
            partial[threadIdx.x] = partial[threadIdx.x + s];
        __syncthreads();
    }
    if (threadIdx.x == 0) shift[i] = shift_from_bexp<T>(partial[0]);
}

// Coalesced 2D parallel column max-exponent scan over B (K x N, row-major).
template <class T> __global__ void scale_cols_maxexp_kernel(const T* B, int K, int N, unsigned int* max_exp) {
    __shared__ uint32_t smax[8][32];
    const int j = blockIdx.x * 32 + threadIdx.x;
    const int stride = blockDim.y * gridDim.y;
    uint32_t best = 0;
    if (j < N) {
        for (int h = blockIdx.y * blockDim.y + threadIdx.y; h < K; h += stride) {
            uint32_t e = biased_exp(B[(size_t)h * N + j]);
            if (e > best) best = e;
        }
    }
    smax[threadIdx.y][threadIdx.x] = best;
    __syncthreads();
    for (int s = 4; s > 0; s >>= 1) {
        if (threadIdx.y < (unsigned)s && smax[threadIdx.y + s][threadIdx.x] > smax[threadIdx.y][threadIdx.x])
            smax[threadIdx.y][threadIdx.x] = smax[threadIdx.y + s][threadIdx.x];
        __syncthreads();
    }
    if (threadIdx.y == 0 && j < N && smax[0][threadIdx.x] > 0)
        atomicMax(&max_exp[j], smax[0][threadIdx.x]);
}

template <class T> __global__ void scale_cols_finalize_kernel(int N, int* shift_io) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j < N) shift_io[j] = shift_from_bexp<T>((uint32_t)shift_io[j]);
}

// ---- Phase 2: Reduce (Zero-FP64 integer IEEE-754 bit-extraction + single-pass Q-channel Barrett reduction)
template <class T> using IntFor = std::conditional_t<std::is_same_v<T, float>, int32_t, int64_t>;

template <class T> __device__ __forceinline__ IntFor<T> scale_trunc(T v, int shift) {
    if constexpr (std::is_same_v<T, float>) {
        const uint32_t bits = __float_as_uint(v);
        const int bexp = (int)((bits >> 23) & 0xFFu);
        if (bexp == 0) return (int32_t)truncf(ldexpf(v, shift));
        const int rsh = (150 - bexp) - shift;
        if (rsh >= 24) return 0;
        const uint32_t mag = ((1u << 23) | (bits & 0x7FFFFFu)) >> rsh;
        return (bits >> 31) ? -(int32_t)mag : (int32_t)mag;
    } else {
        const u64 bits = (u64)__double_as_longlong(v);
        const int bexp = (int)((bits >> 52) & 0x7FFULL);
        if (bexp == 0) return (int64_t)trunc(ldexp(v, shift));
        const int rsh = (1075 - bexp) - shift;
        if (rsh >= 53) return 0;
        const u64 mag = ((1ULL << 52) | (bits & ((1ULL << 52) - 1))) >> rsh;
        return (bits >> 63) ? -(int64_t)mag : (int64_t)mag;
    }
}

template <class T> __device__ __forceinline__ int8_t reduce_one(IntFor<T> iv, const ChannelBatch& cb, int c) {
    if constexpr (std::is_same_v<T, float>) return mod_i32_balanced(iv, cb.m[c], cb.mu[c], cb.half[c]);
    else                                    return mod_i53_balanced(iv, cb.m[c], cb.mu[c], cb.two32_mod_m[c], cb.half[c]);
}

// U[c, i, h] = A'[i, h] mod m_c (row-major Mp x Kp, zero-padded outside M x K).
template <class T>
__global__ void reduce_A_kernel(const T* A, const int* shiftA, int M, int K, int Kp, size_t plane_size,
                                ChannelBatch cb, int8_t* U) {
    const int i = blockIdx.y;
    const int h = blockIdx.x * blockDim.x + threadIdx.x;
    if (h >= Kp) return;
    const IntFor<T> iv = (i < M && h < K) ? scale_trunc(A[(size_t)i * K + h], shiftA[i]) : 0;
    for (int c = 0; c < cb.count; c++)
        U[c * plane_size + (size_t)i * Kp + h] = reduce_one<T>(iv, cb, c);
}

// V[c, h, j] = B'[h, j] mod m_c (non-transposed row-major Kp x Np, coalesced reads & writes for NN INT8 GEMM).
template <class T>
__global__ void reduce_B_nn_kernel(const T* B, const int* shiftB, int K, int N, int Np, size_t plane_size,
                                   ChannelBatch cb, int8_t* V) {
    const int h = blockIdx.y;
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= Np) return;
    const IntFor<T> iv = (h < K && j < N) ? scale_trunc(B[(size_t)h * N + j], shiftB[j]) : 0;
    for (int c = 0; c < cb.count; c++)
        V[c * plane_size + (size_t)h * Np + j] = reduce_one<T>(iv, cb, c);
}

// V[c, j, h] = B'[h, j] mod m_c (transposed via 32x32 shared tile so both reads from B and writes to V are coalesced).
template <class T>
__global__ void reduce_B_kernel(const T* B, const int* shiftB, int K, int N, int Kp, size_t plane_size,
                                ChannelBatch cb, int8_t* V) {
    __shared__ IntFor<T> tile[32][33]; // +1 padding avoids shared-memory bank conflicts
    const int j0 = blockIdx.x * 32, h0 = blockIdx.y * 32;
    for (int k = 0; k < 4; k++) {
        int h = h0 + threadIdx.y + 8 * k, j = j0 + threadIdx.x;
        tile[threadIdx.y + 8 * k][threadIdx.x] =
            (h < K && j < N) ? scale_trunc(B[(size_t)h * N + j], shiftB[j]) : 0;
    }
    __syncthreads();
    for (int k = 0; k < 4; k++) {
        int j = j0 + threadIdx.y + 8 * k, h = h0 + threadIdx.x;
        IntFor<T> iv = tile[threadIdx.x][threadIdx.y + 8 * k];
        for (int c = 0; c < cb.count; c++)
            V[c * plane_size + (size_t)j * Kp + h] = reduce_one<T>(iv, cb, c);
    }
}

// ---- Phase 4: Vectorized Epilogue (int4 load -> uchar4 store; scalar fallback for odd N)
__global__ void residue_vec4_kernel(const int32_t* W, int M, int N4, int Np4, uint32_t m, uint32_t mu, uint8_t* R) {
    const int j4 = blockIdx.x * blockDim.x + threadIdx.x, i = blockIdx.y;
    if (j4 >= N4 || i >= M) return;
    const int4 w = reinterpret_cast<const int4*>(W)[(size_t)i * Np4 + j4];
    uchar4 out;
    out.x = mod_i32_unsigned(w.x, m, mu);
    out.y = mod_i32_unsigned(w.y, m, mu);
    out.z = mod_i32_unsigned(w.z, m, mu);
    out.w = mod_i32_unsigned(w.w, m, mu);
    reinterpret_cast<uchar4*>(R)[(size_t)i * N4 + j4] = out;
}

__global__ void residue_kernel(const int32_t* W, int M, int N, int Np, uint32_t m, uint32_t mu, uint8_t* R) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x, i = blockIdx.y;
    if (j >= N || i >= M) return;
    R[(size_t)i * N + j] = mod_i32_unsigned(W[(size_t)i * Np + j], m, mu);
}

// ---- Phase 5: Reconstruct FP32 (FUSED final-channel epilogue + 128-bit CRT, ZERO FP64 instructions)
__global__ void reconstruct_fp32_kernel(const uint8_t* R, const int32_t* W_last, int M, int N, int Np,
                                        uint32_t m_last, uint32_t mu_last, const int* shiftA, const int* shiftB,
                                        CrtParams32 cp, float* C) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x, i = blockIdx.y;
    if (j >= N || i >= M) return;
    const size_t x = (size_t)i * N + j, mn = (size_t)M * N;

    u64 X[2] = {0, 0};
    float s = 0.0f;
#pragma unroll
    for (int c = 0; c < 8; c++) {
        const u64 r = (c < 7) ? (u64)R[c * mn + x]
                              : (u64)mod_i32_unsigned(W_last[(size_t)i * Np + j], m_last, mu_last);
        u64 lo = cp.C[c] * r, hi = __umul64hi(cp.C[c], r);
        u64 sum = X[0] + lo;
        X[0] = sum;
        X[1] += hi + (sum < lo);
        s = fmaf((float)r, cp.f[c], s);
    }
    const u64 q = (u64)rintf(s);
    const u64 P2[2] = {cp.P, 0};
    u64 qP[2] = {cp.P * q, __umul64hi(cp.P, q)};
    big_sub<2>(X, qP);
    crt_center<2>(X, P2);

    C[x] = ldexpf((float)(int64_t)X[0], -(shiftA[i] + shiftB[j]));
}

// ---- Phase 5: Reconstruct FP64 (FUSED final-channel epilogue + 256-bit CRT + FP32 quotient + bit-pack, ZERO FP64!)
__global__ void reconstruct_fp64_kernel(const uint8_t* R, const int32_t* W_last, int M, int N, int Np,
                                        uint32_t m_last, uint32_t mu_last, const int* shiftA, const int* shiftB,
                                        CrtParams64 cp, double* C) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x, i = blockIdx.y;
    if (j >= N || i >= M) return;
    const size_t x = (size_t)i * N + j, mn = (size_t)M * N;

    u64 X[kLimbs64] = {0, 0, 0, 0};
    float s = 0.0f;
    const int last = cp.channels - 1;
    for (int c = 0; c < last; c++) {
        const u64 r = (u64)R[c * mn + x];
        big_mac<kLimbs64>(X, cp.C[c], r);
        s = fmaf((float)r, cp.f[c], s);
    }
    // Fused final channel: consume W_last directly without writing/reading R[Q-1]
    {
        const u64 r = (u64)mod_i32_unsigned(W_last[(size_t)i * Np + j], m_last, mu_last);
        big_mac<kLimbs64>(X, cp.C[last], r);
        s = fmaf((float)r, cp.f[last], s);
    }
    const u64 q = (u64)rintf(s);
    u64 qP[kLimbs64] = {0, 0, 0, 0};
    big_mac<kLimbs64>(qP, cp.P, q);
    big_sub<kLimbs64>(X, qP);
    crt_center<kLimbs64>(X, cp.P);

    C[x] = big256_to_double(X, -(shiftA[i] + shiftB[j]));
}

// =====================================================================================================================
// 5. Unified Vendor BLAS + Ozaki II Engine
// =====================================================================================================================
struct PhaseTimings {
    double scale = 0, reduce = 0, gemm = 0, epilogue = 0, reconstruct = 0;
};

#if defined(OZ2_GPU_HIP) && defined(OZ2_HAS_HIPBLASLT)
// Cached hipBLASLt matmul plan (shared by INT8->INT32, FP32, and FP64 without duplicating descriptor boilerplate).
struct LtPlan {
    hipblasLtMatmulDesc_t desc = nullptr;
    hipblasLtMatrixLayout_t layA = nullptr, layB = nullptr, layC = nullptr;
    hipblasLtMatmulAlgo_t algo{};
    hipblasOperation_t opA_cached = HIPBLAS_OP_N, opB_cached = HIPBLAS_OP_N;
    int M = 0, N = 0, K = 0;

    void clear() {
        if (layA) hipblasLtMatrixLayoutDestroy(layA);
        if (layB) hipblasLtMatrixLayoutDestroy(layB);
        if (layC) hipblasLtMatrixLayoutDestroy(layC);
        if (desc) hipblasLtMatmulDescDestroy(desc);
        layA = layB = layC = nullptr;
        desc = nullptr;
        M = N = K = 0;
    }

    // Column-major C(m x n) = opA(A) * opB(B). For row-major C(M x N) = A(M x K) * B(K x N), pass (N, M, K).
    void prepare(hipblasLtHandle_t h, size_t ws_bytes, hipblasComputeType_t compute, hipDataType scale_t,
                 hipDataType ab_t, hipDataType c_t, hipblasOperation_t opA, hipblasOperation_t opB,
                 int m, int n, int k, const char* tag) {
        if (desc && M == m && N == n && K == k && opA_cached == opA && opB_cached == opB) return;
        clear();
        check_blaslt(hipblasLtMatmulDescCreate(&desc, compute, scale_t), tag);
        if (opA != HIPBLAS_OP_N)
            check_blaslt(hipblasLtMatmulDescSetAttribute(desc, HIPBLASLT_MATMUL_DESC_TRANSA, &opA, sizeof(opA)), tag);
        if (opB != HIPBLAS_OP_N)
            check_blaslt(hipblasLtMatmulDescSetAttribute(desc, HIPBLASLT_MATMUL_DESC_TRANSB, &opB, sizeof(opB)), tag);

        const int rA = (opA == HIPBLAS_OP_N) ? m : k, cA = (opA == HIPBLAS_OP_N) ? k : m;
        const int rB = (opB == HIPBLAS_OP_N) ? k : n, cB = (opB == HIPBLAS_OP_N) ? n : k;
        check_blaslt(hipblasLtMatrixLayoutCreate(&layA, ab_t, rA, cA, rA), tag);
        check_blaslt(hipblasLtMatrixLayoutCreate(&layB, ab_t, rB, cB, rB), tag);
        check_blaslt(hipblasLtMatrixLayoutCreate(&layC, c_t,  m,  n,  m),  tag);

        hipblasLtMatmulPreference_t pref = nullptr;
        check_blaslt(hipblasLtMatmulPreferenceCreate(&pref), tag);
        check_blaslt(hipblasLtMatmulPreferenceSetAttribute(pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                                           &ws_bytes, sizeof(ws_bytes)), tag);
        hipblasLtMatmulHeuristicResult_t heur[4];
        int found = 0;
        hipblasStatus_t st = hipblasLtMatmulAlgoGetHeuristic(h, desc, layA, layB, layC, layC, pref, 4, heur, &found);
        hipblasLtMatmulPreferenceDestroy(pref);
        check_blaslt(st, tag);
        if (found == 0) throw std::runtime_error(std::string("hipBLASLt found no heuristic for ") + tag);
        algo = heur[0].algo;
        opA_cached = opA; opB_cached = opB;
        M = m; N = n; K = k;
    }

    void run(hipblasLtHandle_t h, const void* alpha, const void* A, const void* B,
             const void* beta, void* C, void* ws, size_t ws_bytes, const char* tag) const {
        check_blaslt(hipblasLtMatmul(h, desc, alpha, A, layA, B, layB, beta, C, layC, C, layC,
                                     &algo, ws, ws_bytes, 0), tag);
    }
};
#endif

class OzakiEngine {
  public:
    OzakiEngine() {
#if defined(OZ2_GPU_HIP)
        check_blas(rocblas_create_handle(&blas_), "rocblas_create_handle");
#if defined(OZ2_HAS_HIPBLASLT)
        check_blaslt(hipblasLtCreate(&blaslt_), "hipblasLtCreate");
        check_gpu(gpuMalloc(&lt_ws_, lt_ws_bytes_), "hipMalloc lt_ws");
#endif
#else
        check_blas(cublasCreate(&blas_), "cublasCreate");
#endif
    }

    ~OzakiEngine() {
#if defined(OZ2_GPU_HIP)
#if defined(OZ2_HAS_HIPBLASLT)
        lt_i8_.clear();
        lt_f32_.clear();
        lt_f64_.clear();
        if (lt_ws_) (void)gpuFree(lt_ws_);
        if (blaslt_) hipblasLtDestroy(blaslt_);
#endif
        rocblas_destroy_handle(blas_);
#else
        cublasDestroy(blas_);
#endif
        for (void* p : {(void*)U_, (void*)V_, (void*)W_, (void*)R_, (void*)shiftA_, (void*)shiftB_})
            if (p) (void)gpuFree(p);
    }

    // ---- Native BLAS baselines (row-major C = A*B <=> column-major C^T = B^T * A^T)
    void native_gemm(const float* A, const float* B, float* C, int M, int N, int K) {
        const float one = 1.0f, zero = 0.0f;
#if defined(OZ2_GPU_HIP)
        check_blas(rocblas_sgemm(blas_, rocblas_operation_none, rocblas_operation_none,
                                 N, M, K, &one, B, N, A, K, &zero, C, N), "rocblas_sgemm");
#else
        check_blas(cublasSetMathMode(blas_, CUBLAS_DEFAULT_MATH), "cublasSetMathMode");
        check_blas(cublasSgemm(blas_, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &one, B, N, A, K, &zero, C, N), "cublasSgemm");
#endif
    }

    void native_gemm(const double* A, const double* B, double* C, int M, int N, int K) {
        const double one = 1.0, zero = 0.0;
#if defined(OZ2_GPU_HIP)
        check_blas(rocblas_dgemm(blas_, rocblas_operation_none, rocblas_operation_none,
                                 N, M, K, &one, B, N, A, K, &zero, C, N), "rocblas_dgemm");
#else
        check_blas(cublasDgemm(blas_, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &one, B, N, A, K, &zero, C, N), "cublasDgemm");
#endif
    }

#if defined(OZ2_GPU_HIP) && defined(OZ2_HAS_HIPBLASLT)
    void native_gemm_lt(const float* A, const float* B, float* C, int M, int N, int K) {
        const float one = 1.0f, zero = 0.0f;
        lt_f32_.prepare(blaslt_, lt_ws_bytes_, HIPBLAS_COMPUTE_32F, HIP_R_32F, HIP_R_32F, HIP_R_32F,
                        HIPBLAS_OP_N, HIPBLAS_OP_N, N, M, K, "hipBLASLt FP32");
        lt_f32_.run(blaslt_, &one, B, A, &zero, C, lt_ws_, lt_ws_bytes_, "hipBLASLt FP32");
    }

    void native_gemm_lt(const double* A, const double* B, double* C, int M, int N, int K) {
        const double one = 1.0, zero = 0.0;
        lt_f64_.prepare(blaslt_, lt_ws_bytes_, HIPBLAS_COMPUTE_64F, HIP_R_64F, HIP_R_64F, HIP_R_64F,
                        HIPBLAS_OP_N, HIPBLAS_OP_N, N, M, K, "hipBLASLt FP64");
        lt_f64_.run(blaslt_, &one, B, A, &zero, C, lt_ws_, lt_ws_bytes_, "hipBLASLt FP64");
    }
#endif

#if defined(OZ2_GPU_CUDA)
    // NVIDIA Ampere+ TF32 Tensor Core FP32 (fast, but truncates inputs to a 10-bit mantissa)
    void native_sgemm_tf32(const float* A, const float* B, float* C, int M, int N, int K) {
        const float one = 1.0f, zero = 0.0f;
        check_blas(cublasGemmEx(blas_, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &one, B, CUDA_R_32F, N, A, CUDA_R_32F, K,
                                &zero, C, CUDA_R_32F, N, CUBLAS_COMPUTE_32F_FAST_TF32, CUBLAS_GEMM_DEFAULT_TENSOR_OP),
                   "cublasGemmEx (TF32)");
    }
#endif

    // ---- Ozaki Scheme II emulated FP32 (Q = 8) and FP64 (Q = 15..16)
    PhaseTimings ozaki_gemm(const float* A, const float* B, float* C, int M, int N, int K, bool profile = false) {
        if (K > 25063) throw std::runtime_error("FP32 Q=8 exactness limit is K <= 25,063");
        return run_ozaki(A, B, C, M, N, K, kModuliFP32, 8, build_crt32(), profile);
    }

    PhaseTimings ozaki_gemm(const double* A, const double* B, double* C, int M, int N, int K, bool profile = false) {
        CrtParams64 cp = build_crt64(K);
        return run_ozaki(A, B, C, M, N, K, kModuliFP64, cp.channels, cp, profile);
    }

  private:
    blasHandle blas_ = nullptr;
    int8_t *U_ = nullptr, *V_ = nullptr;
    int32_t* W_ = nullptr;
    uint8_t* R_ = nullptr;
    int *shiftA_ = nullptr, *shiftB_ = nullptr;
    size_t capU_ = 0, capV_ = 0, capW_ = 0, capR_ = 0, capSA_ = 0, capSB_ = 0;
    int tuned_M_ = 0, tuned_N_ = 0, tuned_K_ = 0;
    bool use_nn_ = false; // Auto-selected per (Mp, Np, Kp): false = TN (V transposed Np x Kp), true = NN (V row-major Kp x Np)

#if defined(OZ2_GPU_HIP) && defined(OZ2_HAS_HIPBLASLT)
    hipblasLtHandle_t blaslt_ = nullptr;
    void* lt_ws_ = nullptr;
    size_t lt_ws_bytes_ = 32 * 1024 * 1024;
    LtPlan lt_i8_, lt_f32_, lt_f64_;
#endif

    template <class T> static void ensure(T*& p, size_t& cap, size_t count) {
        if (count > cap) {
            if (p) (void)gpuFree(p);
            check_gpu(gpuMalloc(&p, count * sizeof(T)), "gpuMalloc workspace");
            cap = count;
        }
    }

    // Exact INT8 x INT8 -> INT32 GEMM supporting both TN (V transposed Np x Kp) and NN (V row-major Kp x Np).
    // Returns false if a layout is rejected by the backend (e.g., TN-only Tensor Core paths).
    bool try_int8_gemm(bool use_nn, const int8_t* Uc, const int8_t* Vc, int Mp, int Np, int Kp) {
        const int32_t one = 1, zero = 0;
#if defined(OZ2_GPU_HIP)
#if defined(OZ2_HAS_HIPBLASLT)
        try {
            const hipblasOperation_t opA = use_nn ? HIPBLAS_OP_N : HIPBLAS_OP_T;
            lt_i8_.prepare(blaslt_, lt_ws_bytes_, HIPBLAS_COMPUTE_32I, HIP_R_32I, HIP_R_8I, HIP_R_32I,
                           opA, HIPBLAS_OP_N, Np, Mp, Kp, "hipBLASLt INT8");
            lt_i8_.run(blaslt_, &one, Vc, Uc, &zero, W_, lt_ws_, lt_ws_bytes_, "hipBLASLt INT8");
            return true;
        } catch (...) { return false; }
#else
        const rocblas_operation opA = use_nn ? rocblas_operation_none : rocblas_operation_transpose;
        const int ldV = use_nn ? Np : Kp;
        return rocblas_gemm_ex(blas_, opA, rocblas_operation_none, Np, Mp, Kp, &one, Vc,
                               rocblas_datatype_i8_r, ldV, Uc, rocblas_datatype_i8_r, Kp, &zero, W_,
                               rocblas_datatype_i32_r, Np, W_, rocblas_datatype_i32_r, Np, rocblas_datatype_i32_r,
                               rocblas_gemm_algo_standard, 0, 0) == rocblas_status_success;
#endif
#else
        const cublasOperation_t opA = use_nn ? CUBLAS_OP_N : CUBLAS_OP_T;
        const int ldV = use_nn ? Np : Kp;
        return cublasGemmEx(blas_, opA, CUBLAS_OP_N, Np, Mp, Kp, &one, Vc, CUDA_R_8I, ldV, Uc, CUDA_R_8I, Kp,
                            &zero, W_, CUDA_R_32I, Np, CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT_TENSOR_OP)
               == CUBLAS_STATUS_SUCCESS;
#endif
    }

    void int8_gemm(const int8_t* Uc, const int8_t* Vc, int Mp, int Np, int Kp) {
        if (!try_int8_gemm(use_nn_, Uc, Vc, Mp, Np, Kp))
            throw std::runtime_error("INT8 GEMM failed for selected layout");
    }

    // One-time per-shape runtime layout selection (runs during warm-up outside timed reps; zero GPU-specific #ifdefs).
    void tune_int8_layout(int Mp, int Np, int Kp) {
        auto bench_layout = [&](bool nn) -> double {
            if (!try_int8_gemm(nn, U_, V_, Mp, Np, Kp)) return 1e30;
            check_gpu(gpuDeviceSynchronize(), "tune warmup");
            const double t0 = now_sec();
            for (int r = 0; r < 2; r++)
                if (!try_int8_gemm(nn, U_, V_, Mp, Np, Kp)) return 1e30;
            check_gpu(gpuDeviceSynchronize(), "tune sync");
            return now_sec() - t0;
        };
        const double t_tn = bench_layout(false);
        const double t_nn = bench_layout(true);
        use_nn_ = (t_nn < t_tn);
        tuned_M_ = Mp; tuned_N_ = Np; tuned_K_ = Kp;
    }

    template <class T, class CrtParamsT>
    PhaseTimings run_ozaki(const T* A, const T* B, T* C, int M, int N, int K, const int* moduli, int channels,
                           const CrtParamsT& cp, bool profile) {
        const int Mp = round_up(M, kTileMN), Np = round_up(N, kTileMN), Kp = round_up(K, kTileK);
        const size_t planeU = (size_t)Mp * Kp, planeV = (size_t)Np * Kp;
        const int batch = std::min(kBatch, channels);

        ensure(U_, capU_, planeU * batch);
        ensure(V_, capV_, planeV * batch);
        ensure(W_, capW_, (size_t)Mp * Np);
        ensure(R_, capR_, (size_t)M * N * (channels - 1)); // last channel is fused directly into Phase 5
        ensure(shiftA_, capSA_, (size_t)M);
        ensure(shiftB_, capSB_, (size_t)N);

        PhaseTimings pt{};
        double t0 = now_sec();
        auto lap = [&](double& acc) {
            if (!profile) return;
            check_gpu(gpuDeviceSynchronize(), "profile sync");
            double t1 = now_sec();
            acc += t1 - t0;
            t0 = t1;
        };

        // Phase 1: Zero-FP64 Scale (parallel 2D coalesced column scan for B)
        scale_rows_kernel<T><<<M, 256>>>(A, K, shiftA_);
        check_gpu(gpuMemset(shiftB_, 0, (size_t)N * sizeof(int)), "memset shiftB");
        const int col_splits = std::max(1, std::min(32, (K + 255) / 256));
        scale_cols_maxexp_kernel<T><<<dim3((N + 31) / 32, col_splits), dim3(32, 8)>>>(
            B, K, N, reinterpret_cast<unsigned int*>(shiftB_));
        scale_cols_finalize_kernel<T><<<(N + 255) / 256, 256>>>(N, shiftB_);
        check_gpu(gpuGetLastError(), "scale kernels");
        lap(pt.scale);

        // One-time per-shape layout autotuning (TN vs NN) on real residues during warm-up (zero timed overhead).
        if (tuned_M_ != Mp || tuned_N_ != Np || tuned_K_ != Kp) {
            ChannelBatch cb1 = make_batch(moduli, 0, 1);
            reduce_A_kernel<T><<<dim3((Kp + 255) / 256, Mp), 256>>>(A, shiftA_, M, K, Kp, planeU, cb1, U_);
            reduce_B_nn_kernel<T><<<dim3((Np + 255) / 256, Kp), 256>>>(B, shiftB_, K, N, Np, planeV, cb1, V_);
            check_gpu(gpuGetLastError(), "tune reduce");
            tune_int8_layout(Mp, Np, Kp);
            if (profile) t0 = now_sec();
        }

        uint32_t m_last = 0, mu_last = 0;
        for (int c0 = 0; c0 < channels; c0 += batch) {
            const int cnt = std::min(batch, channels - c0);
            ChannelBatch cb = make_batch(moduli, c0, cnt);

            // Phase 2: Single-pass Zero-FP64 Reduce
            reduce_A_kernel<T><<<dim3((Kp + 255) / 256, Mp), 256>>>(A, shiftA_, M, K, Kp, planeU, cb, U_);
            if (use_nn_)
                reduce_B_nn_kernel<T><<<dim3((Np + 255) / 256, Kp), 256>>>(B, shiftB_, K, N, Np, planeV, cb, V_);
            else
                reduce_B_kernel<T><<<dim3(Np / 32, Kp / 32), dim3(32, 8)>>>(B, shiftB_, K, N, Kp, planeV, cb, V_);
            check_gpu(gpuGetLastError(), "reduce kernels");
            lap(pt.reduce);

            for (int c = 0; c < cnt; c++) {
                const int g = c0 + c;
                // Phase 3: Exact INT8 GEMM
                int8_gemm(U_ + c * planeU, V_ + c * planeV, Mp, Np, Kp);
                lap(pt.gemm);

                // Phase 4: Vectorized Epilogue (skip final channel — fused into Phase 5!)
                if (g < channels - 1) {
                    uint8_t* Rc = R_ + (size_t)g * M * N;
                    if ((N & 3) == 0) {
                        const int N4 = N / 4, Np4 = Np / 4;
                        residue_vec4_kernel<<<dim3((N4 + 255) / 256, M), 256>>>(W_, M, N4, Np4, cb.m[c], cb.mu[c], Rc);
                    } else {
                        residue_kernel<<<dim3((N + 255) / 256, M), 256>>>(W_, M, N, Np, cb.m[c], cb.mu[c], Rc);
                    }
                    check_gpu(gpuGetLastError(), "residue_kernel");
                    lap(pt.epilogue);
                } else {
                    m_last = cb.m[c];
                    mu_last = cb.mu[c];
                }
            }
        }

        // Phase 5: Fused final-channel epilogue + Zero-FP64 CRT Reconstruct
        if constexpr (std::is_same_v<T, float>)
            reconstruct_fp32_kernel<<<dim3((N + 127) / 128, M), 128>>>(
                R_, W_, M, N, Np, m_last, mu_last, shiftA_, shiftB_, cp, C);
        else
            reconstruct_fp64_kernel<<<dim3((N + 127) / 128, M), 128>>>(
                R_, W_, M, N, Np, m_last, mu_last, shiftA_, shiftB_, cp, C);
        check_gpu(gpuGetLastError(), "reconstruct_kernel");
        lap(pt.reconstruct);
        return pt;
    }
};

// =====================================================================================================================
// 6. High-precision CPU reference checker & timing harness
// =====================================================================================================================
// Reference precision: FP64 for FP32 outputs; compensated 106-bit double-double (TwoProd + TwoSum) for FP64 outputs.
struct DD { double hi, lo; };

static inline DD two_sum(double a, double b) {
    double s = a + b, v = s - a;
    return {s, (a - (s - v)) + (b - v)};
}
static inline DD two_prod(double a, double b) {
    double p = a * b;
    return {p, std::fma(a, b, -p)};
}
static inline DD dd_add(DD a, DD b) {
    DD s = two_sum(a.hi, b.hi);
    s.lo += a.lo + b.lo;
    return two_sum(s.hi, s.lo);
}

struct ErrStats { double rel_fro, max_err_rms; int rows_checked; };

template <class T>
static ErrStats measure_error(const std::vector<T>& A, const std::vector<T>& B, const std::vector<T>& C,
                              int M, int N, int K) {
    // Cap CPU reference work at ~2e8 fused multiply-adds so large N (e.g. 12288) verifies in < 1 second.
    int rows = M;
    if ((long long)M * N * K > 200000000LL)
        rows = std::max(4, std::min(M, (int)(200000000LL / ((long long)N * K))));

    unsigned nthreads = std::max(1u, std::min<unsigned>((unsigned)rows, std::thread::hardware_concurrency()));
    std::vector<double> t_num(nthreads, 0.0), t_den(nthreads, 0.0), t_max(nthreads, 0.0);
    std::vector<std::thread> pool;
    for (unsigned tid = 0; tid < nthreads; tid++) {
        pool.emplace_back([&, tid]() {
            int i0 = (int)((size_t)rows * tid / nthreads), i1 = (int)((size_t)rows * (tid + 1) / nthreads);
            double num = 0.0, den = 0.0, mx = 0.0;
            for (int i = i0; i < i1; i++) {
                const T* ai = &A[(size_t)i * K];
                for (int j = 0; j < N; j++) {
                    double diff, refv;
                    if constexpr (std::is_same_v<T, float>) {
                        double s = 0.0;
                        for (int h = 0; h < K; h++) s += (double)ai[h] * (double)B[(size_t)h * N + j];
                        refv = s;
                        diff = (double)C[(size_t)i * N + j] - s;
                    } else {
                        DD s{0.0, 0.0};
                        for (int h = 0; h < K; h++) s = dd_add(s, two_prod(ai[h], B[(size_t)h * N + j]));
                        DD d = dd_add({C[(size_t)i * N + j], 0.0}, {-s.hi, -s.lo});
                        refv = s.hi;
                        diff = d.hi + d.lo;
                    }
                    num += diff * diff;
                    den += refv * refv;
                    mx = std::max(mx, std::fabs(diff));
                }
            }
            t_num[tid] = num; t_den[tid] = den; t_max[tid] = mx;
        });
    }
    for (auto& th : pool) th.join();

    double num = 0.0, den = 0.0, mx = 0.0;
    for (unsigned tid = 0; tid < nthreads; tid++) { num += t_num[tid]; den += t_den[tid]; mx = std::max(mx, t_max[tid]); }
    double rms = std::sqrt(den / ((double)rows * N));
    return {std::sqrt(num / den), rms > 0.0 ? mx / rms : 0.0, rows};
}

template <class T>
static void make_inputs(std::mt19937_64& rng, std::vector<T>& A, std::vector<T>& B, int M, int N, int K, int skew) {
    std::normal_distribution<double> nd(0.0, 1.0);
    std::uniform_int_distribution<int> ue(-skew, skew);
    A.resize((size_t)M * K);
    B.resize((size_t)K * N);
    for (int i = 0; i < M; i++) {
        int e = skew ? ue(rng) : 0;
        for (int h = 0; h < K; h++) A[(size_t)i * K + h] = (T)std::ldexp(nd(rng), e);
    }
    for (int h = 0; h < K; h++) {
        int e = skew ? ue(rng) : 0;
        for (int j = 0; j < N; j++) B[(size_t)h * N + j] = (T)std::ldexp(nd(rng), e);
    }
}

struct TimeSummary { double min_ms, med_ms, tflops_min, tflops_med; };

template <class Fn> static TimeSummary bench_kernel(Fn&& fn, int M, int N, int K, int reps) {
    fn(); // warm-up (initializes BLAS handles, caches hipBLASLt plans, boosts GPU clocks)
    check_gpu(gpuDeviceSynchronize(), "warmup sync");
    std::vector<double> ts;
    ts.reserve(reps);
    for (int r = 0; r < reps; r++) {
        double t0 = now_sec();
        fn();
        check_gpu(gpuDeviceSynchronize(), "bench sync");
        double dt = now_sec() - t0;
        ts.push_back(dt);
        // Yield briefly between multi-second kernels so a shared desktop display GPU does not trip its GFX watchdog.
        if (dt > 1.0) std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
    std::sort(ts.begin(), ts.end());
    const double flop = 2.0 * (double)M * N * K;
    const double tmin = ts.front(), tmed = ts[ts.size() / 2];
    return {tmin * 1e3, tmed * 1e3, flop / tmin * 1e-12, flop / tmed * 1e-12};
}

static std::string query_device_info(std::string& short_name) {
    gpuDeviceProp prop{};
    check_gpu(gpuGetDeviceProperties(&prop, 0), "gpuGetDeviceProperties");
    short_name = prop.name;
    std::ostringstream oss;
    oss << "Device:      " << prop.name << "\n";
#if defined(OZ2_GPU_HIP)
#if defined(OZ2_HAS_HIPBLASLT)
    oss << "Backend:     HIP / ROCm (hipBLASLt enabled)\n";
#else
    oss << "Backend:     HIP / ROCm (rocBLAS only)\n";
#endif
    oss << "Arch:        " << prop.gcnArchName << "\n";
#else
    oss << "Backend:     CUDA / cuBLAS\n";
    oss << "Arch:        sm_" << prop.major << prop.minor << "\n";
#endif
    oss << "CUs / SMs:   " << prop.multiProcessorCount << "\n"
        << "Warp size:   " << prop.warpSize << "\n"
        << "Global mem:  " << (prop.totalGlobalMem / (1024.0 * 1024.0 * 1024.0)) << " GiB\n";
    return oss.str();
}

// =====================================================================================================================
// 7. Main benchmark driver (odd-shape correctness self-test + FP32/FP64 sweeps + CSV export)
// =====================================================================================================================
struct CsvLogger {
    std::string gpu;
    std::ofstream f_time, f_acc;

    CsvLogger(const std::string& prefix, const std::string& gpu_name, const std::string& info) : gpu(gpu_name) {
        if (prefix.empty()) return;
        std::ofstream(prefix + "_device.txt") << info;
        f_time.open(prefix + "_timing.csv");
        f_time << "gpu,precision,method,N,Q,min_ms,median_ms,tflops_min,tflops_med,speedup_vs_native,"
                  "scale_ms,reduce_ms,gemm_ms,epilogue_ms,reconstruct_ms\n";
        f_acc.open(prefix + "_accuracy.csv");
        f_acc << "gpu,precision,method,N,skew,Q,rel_fro,max_err_rms,rows_checked\n";
    }

    void time(const char* prec, const char* method, int N, int Q, const TimeSummary& ts, double speedup,
              const PhaseTimings& pt = {}) {
        if (!f_time) return;
        f_time << "\"" << gpu << "\"," << prec << "," << method << "," << N << "," << Q << ","
               << ts.min_ms << "," << ts.med_ms << "," << ts.tflops_min << "," << ts.tflops_med << ","
               << speedup << "," << pt.scale * 1e3 << "," << pt.reduce * 1e3 << "," << pt.gemm * 1e3 << ","
               << pt.epilogue * 1e3 << "," << pt.reconstruct * 1e3 << "\n";
        f_time.flush();
    }

    void acc(const char* prec, const char* method, int N, int skew, int Q, const ErrStats& e) {
        if (!f_acc) return;
        f_acc << "\"" << gpu << "\"," << prec << "," << method << "," << N << "," << skew << "," << Q << ","
              << e.rel_fro << "," << e.max_err_rms << "," << e.rows_checked << "\n";
        f_acc.flush();
    }
};

template <class T>
static void run_odd_check(OzakiEngine& eng, std::mt19937_64& rng) {
    constexpr bool is_f32 = std::is_same_v<T, float>;
    const int M = 257, N = 129, K = 517;
    std::vector<T> A, B, Cnat(M * N), Coz(M * N);
    make_inputs(rng, A, B, M, N, K, 0);

    GpuBuf<T> dA(A.size()), dB(B.size()), dC(Cnat.size());
    dA.copy_from(A);
    dB.copy_from(B);

    eng.native_gemm(dA.ptr, dB.ptr, dC.ptr, M, N, K); dC.copy_to(Cnat);
    eng.ozaki_gemm (dA.ptr, dB.ptr, dC.ptr, M, N, K); dC.copy_to(Coz);

    auto e_nat = measure_error(A, B, Cnat, M, N, K);
    auto e_oz  = measure_error(A, B, Coz,  M, N, K);
    printf("  %s %dx%dx%d: rel_fro  native=%.2e  ozaki2=%.2e  (Q=%d)\n",
           is_f32 ? "FP32" : "FP64", M, N, K, e_nat.rel_fro, e_oz.rel_fro, is_f32 ? 8 : 15);
    if (!(e_oz.rel_fro < (is_f32 ? 1e-6 : 1e-14)))
        throw std::runtime_error(std::string(is_f32 ? "FP32" : "FP64") + " accuracy check failed!");
}

template <class T>
static void run_sweep(OzakiEngine& eng, std::mt19937_64& rng, const std::vector<int>& sizes, int reps, CsvLogger& csv) {
    constexpr bool is_f32 = std::is_same_v<T, float>;
    const char* prec = is_f32 ? "fp32" : "fp64";
    const int skew   = is_f32 ? 10 : 20; // 2^[-10,10] (20 bits) for FP32; 2^[-20,20] (40 bits) for FP64

    printf("\n=== %s Benchmark (Q = %s INT8 GEMMs) ===\n", is_f32 ? "FP32" : "FP64", is_f32 ? "8" : "15..16");
    printf("%-6s %-14s %9s %9s %8s  %11s %11s  %s\n",
           "N", "method", "med [ms]", "TFLOPS", "speedup", "err N(0,1)", "err skew", "phases [ms]");

    for (int n : sizes) {
        const int Q = is_f32 ? 8 : (n <= 2052 ? 15 : 16);
        std::vector<T> A, B, Cbuf((size_t)n * n);
        make_inputs(rng, A, B, n, n, n, 0);

        GpuBuf<T> dA(A.size()), dB(B.size()), dC(Cbuf.size());
        dA.copy_from(A);
        dB.copy_from(B);

        // 1) Native BLAS (rocBLAS / cuBLAS)
        auto t_nat = bench_kernel([&]() { eng.native_gemm(dA.ptr, dB.ptr, dC.ptr, n, n, n); }, n, n, n, reps);
        dC.copy_to(Cbuf);
        auto e_nat0 = measure_error(A, B, Cbuf, n, n, n);

#if defined(OZ2_GPU_HIP) && defined(OZ2_HAS_HIPBLASLT)
        // 2a) AMD hipBLASLt baseline (tuned FP32 + FP64 comparison)
        auto t_lt = bench_kernel([&]() { eng.native_gemm_lt(dA.ptr, dB.ptr, dC.ptr, n, n, n); }, n, n, n, reps);
        dC.copy_to(Cbuf);
        auto e_lt0 = measure_error(A, B, Cbuf, n, n, n);
#endif
#if defined(OZ2_GPU_CUDA)
        // 2b) NVIDIA TF32 baseline (FP32 only: fast Tensor Cores, 10-bit mantissa)
        TimeSummary t_tf{};
        ErrStats e_tf0{};
        if constexpr (is_f32) {
            t_tf = bench_kernel([&]() { eng.native_sgemm_tf32(dA.ptr, dB.ptr, dC.ptr, n, n, n); }, n, n, n, reps);
            dC.copy_to(Cbuf);
            e_tf0 = measure_error(A, B, Cbuf, n, n, n);
        }
#endif

        // 3) Ozaki Scheme II (timed + single profiled pass for 5-phase breakdown)
        auto t_oz = bench_kernel([&]() { eng.ozaki_gemm(dA.ptr, dB.ptr, dC.ptr, n, n, n); }, n, n, n, reps);
        dC.copy_to(Cbuf);
        auto e_oz0 = measure_error(A, B, Cbuf, n, n, n);
        PhaseTimings pt = eng.ozaki_gemm(dA.ptr, dB.ptr, dC.ptr, n, n, n, true);

        // 4) Skewed-scale accuracy stress test
        std::vector<T> As, Bs;
        make_inputs(rng, As, Bs, n, n, n, skew);
        dA.copy_from(As);
        dB.copy_from(Bs);
        eng.native_gemm(dA.ptr, dB.ptr, dC.ptr, n, n, n); dC.copy_to(Cbuf);
        auto e_natS = measure_error(As, Bs, Cbuf, n, n, n);
        eng.ozaki_gemm (dA.ptr, dB.ptr, dC.ptr, n, n, n); dC.copy_to(Cbuf);
        auto e_ozS  = measure_error(As, Bs, Cbuf, n, n, n);

        // Print & export CSV rows
        printf("%-6d %-14s %9.3f %9.2f %7.2fx  %11.2e %11.2e\n",
               n, "native_blas", t_nat.med_ms, t_nat.tflops_med, 1.0, e_nat0.rel_fro, e_natS.rel_fro);
        csv.time(prec, "native_blas", n, 1, t_nat, 1.0);
        csv.acc (prec, "native_blas", n, 0,    1, e_nat0);
        csv.acc (prec, "native_blas", n, skew, 1, e_natS);

#if defined(OZ2_GPU_HIP) && defined(OZ2_HAS_HIPBLASLT)
        printf("%-6d %-14s %9.3f %9.2f %7.2fx  %11.2e %11s\n",
               n, "native_blaslt", t_lt.med_ms, t_lt.tflops_med, t_nat.med_ms / t_lt.med_ms, e_lt0.rel_fro, "-");
        csv.time(prec, "native_blaslt", n, 1, t_lt, t_nat.med_ms / t_lt.med_ms);
        csv.acc (prec, "native_blaslt", n, 0, 1, e_lt0);
#endif
#if defined(OZ2_GPU_CUDA)
        if constexpr (is_f32) {
            printf("%-6d %-14s %9.3f %9.2f %7.2fx  %11.2e %11s  (10-bit mantissa!)\n",
                   n, "native_tf32", t_tf.med_ms, t_tf.tflops_med, t_nat.med_ms / t_tf.med_ms, e_tf0.rel_fro, "-");
            csv.time(prec, "native_tf32", n, 1, t_tf, t_nat.med_ms / t_tf.med_ms);
            csv.acc (prec, "native_tf32", n, 0, 1, e_tf0);
        }
#endif

        printf("%-6d %-14s %9.3f %9.2f %7.2fx  %11.2e %11.2e  sc %.2f rd %.2f gm %.2f ep %.2f rc %.2f\n",
               n, "ozaki2_int8", t_oz.med_ms, t_oz.tflops_med, t_nat.med_ms / t_oz.med_ms,
               e_oz0.rel_fro, e_ozS.rel_fro,
               pt.scale * 1e3, pt.reduce * 1e3, pt.gemm * 1e3, pt.epilogue * 1e3, pt.reconstruct * 1e3);
        csv.time(prec, "ozaki2_int8", n, Q, t_oz, t_nat.med_ms / t_oz.med_ms, pt);
        csv.acc (prec, "ozaki2_int8", n, 0,    Q, e_oz0);
        csv.acc (prec, "ozaki2_int8", n, skew, Q, e_ozS);
    }
}

int main(int argc, char** argv) {
    std::vector<int> sizes = {256, 512, 1024, 2048, 4096, 8192};
    int reps = 5;
    std::string out_prefix, mode = "all";
    bool check_only = false;

    for (int a = 1; a < argc; a++) {
        std::string s = argv[a];
        if (s == "--sizes" && a + 1 < argc) {
            sizes.clear();
            std::stringstream ss(argv[++a]);
            for (std::string item; std::getline(ss, item, ',');) sizes.push_back(std::stoi(item));
        } else if (s == "--reps"       && a + 1 < argc) { reps = std::stoi(argv[++a]); }
          else if (s == "--out-prefix" && a + 1 < argc) { out_prefix = argv[++a]; }
          else if (s == "--mode"       && a + 1 < argc) { mode = argv[++a]; }
          else if (s == "--check-only")                 { check_only = true; }
          else {
            printf("Usage: %s [--sizes 256,512,1024,2048,4096,8192] [--reps 5] [--mode all|fp32|fp64] "
                   "[--out-prefix results/gpu] [--check-only]\n", argv[0]);
            return s == "--help" ? 0 : 1;
        }
    }

    try {
        std::string gpu_name;
        std::string info = query_device_info(gpu_name);
        printf("%s\n", info.c_str());

        CsvLogger csv(out_prefix, gpu_name, info);
        OzakiEngine eng;
        std::mt19937_64 rng(2026);

        printf("=== Correctness check (odd shape 257 x 129 x 517) ===\n");
        if (mode == "all" || mode == "fp32") run_odd_check<float>(eng, rng);
        if (mode == "all" || mode == "fp64") run_odd_check<double>(eng, rng);
        if (check_only) return 0;

        if (mode == "all" || mode == "fp32") run_sweep<float>(eng, rng, sizes, reps, csv);
        if (mode == "all" || mode == "fp64") run_sweep<double>(eng, rng, sizes, reps, csv);
        return 0;
    } catch (const std::exception& e) {
        fprintf(stderr, "ERROR: %s\n", e.what());
        return 2;
    }
}
