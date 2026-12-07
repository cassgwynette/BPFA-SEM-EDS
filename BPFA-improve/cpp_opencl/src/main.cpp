// BPFA sparse Gibbs sampler — standalone C++ host + OpenCL kernels.
//
// Modes:
//   --small              deterministic small problem; dumps problem.bin
//   --bench [--fold]     2 kV-scale synthetic problem (optional folding)
//   --run in.bin out.bin binary problem dump -> reconstructed image dump
//                        (dump format produced by run_opencl.py)
//
// Design:
//   * Device-resident state (A, S, Z, residual).
//   * A-step scatter is a deterministic row-segmented reduction (support is
//     permuted by row once on the host); Z/S scatters by column use CAS-loop
//     float atomics (contention ~nnz/N per bin).
//   * A-step posterior algebra on the host in float64: the OU-kernel
//     precision is exactly tridiagonal, so each block is factored with
//     O(nband) bidiagonal Cholesky recurrences.
//   * Folding kernel computes patch contributions directly into the image
//     with float atomics (<= patch_size^2 contributions per pixel).

#define CL_TARGET_OPENCL_VERSION 300
#include <CL/cl.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include <vector>

#define CHK(expr)                                                     \
    do {                                                              \
        cl_int _e = (expr);                                           \
        if (_e != CL_SUCCESS) {                                       \
            std::fprintf(stderr, "OpenCL error %d at %s:%d\n", _e,    \
                         __FILE__, __LINE__);                         \
            std::exit(1);                                             \
        }                                                             \
    } while (0)

static const char* KERNEL_SRC = R"CLC(
// Float atomic add via CAS on int atomics.
static void addf(volatile __global float* p, float v) {
    union { float f; int i; } oldv, newv;
    oldv.f = *p;
    while (true) {
        newv.f = oldv.f + v;
        int prev = atomic_cmpxchg((volatile __global int*)p, oldv.i, newv.i);
        if (prev == oldv.i) break;
        oldv.f = *p;
    }
}
static ulong splitmix(ulong x) {
    x += 0x9E3779B97F4A7C15UL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9UL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBUL;
    return x ^ (x >> 31);
}
static float hash_uniform(ulong seed, ulong idx, ulong stream) {
    ulong h = splitmix(seed + idx * 0xD1B54A32D192ED03UL +
                       stream * 0x9E3779B97F4A7C15UL);
    return (float)((h >> 40) & 0xFFFFFFUL) * (1.0f / 16777216.0f);
}
static float hash_normal(ulong seed, ulong idx) {
    float u1 = hash_uniform(seed, idx, 0UL);
    float u2 = hash_uniform(seed, idx, 1UL);
    u1 = max(u1, 5.9604645e-8f);
    float r = sqrt(-2.0f * log(u1));
    return r * cos(6.28318530718f * u2);
}

__kernel void residual_init(__global const int* rows, __global const int* cols,
                            __global const float* xvals,
                            __global const float* A, __global const float* S,
                            __global const uchar* Z, __global float* res,
                            int P, int N, int K, int nnz) {
    int i = get_global_id(0);
    if (i >= nnz) return;
    int r = rows[i], c = cols[i];
    float s = 0.0f;
    for (int k = 0; k < K; k++)
        s += A[k * P + r] * (float)Z[k * N + c] * S[k * N + c];
    res[i] = xvals[i] - s;
}

// A-step (deterministic): the row-sorted support is split into segments of
// at most 64 entries (long rows on real data would otherwise imbalance a
// thread-per-row launch). Each segment adds back atom j into res in place
// and writes partial diag/mu; a_reduce sums parts per row in fixed order.
__kernel void a_seg_split(__global const int* cols, __global const float* A,
                          __global const float* S, __global const uchar* Z,
                          __global float* res, __global const int* segptr,
                          __global const int* segrow,
                          __global const int* perm,
                          __global float* dpart, __global float* mpart,
                          int j, int P, int N, int nseg) {
    int s = get_global_id(0);
    if (s >= nseg) return;
    int p = segrow[s];
    float ajp = A[j * P + p];
    float dacc = 0.0f, macc = 0.0f;
    for (int q = segptr[s]; q < segptr[s + 1]; q++) {
        int i = perm[q];
        int c = cols[i];
        if (Z[j * N + c]) {
            float w = S[j * N + c];
            float r1 = res[i] + ajp * w;
            res[i] = r1;
            dacc += w * w;
            macc += r1 * w;
        }
    }
    dpart[s] = dacc;
    mpart[s] = macc;
}

__kernel void a_reduce(__global const float* dpart,
                       __global const float* mpart,
                       __global const int* segbyrow,
                       __global float* diag, __global float* mu, int P) {
    int p = get_global_id(0);
    if (p >= P) return;
    float d = 0.0f, m = 0.0f;
    for (int s = segbyrow[p]; s < segbyrow[p + 1]; s++) {
        d += dpart[s];
        m += mpart[s];
    }
    diag[p] = d;
    mu[p] = m;
}

__kernel void a_subtract(__global const int* rows, __global const int* cols,
                         __global const float* A, __global const float* S,
                         __global const uchar* Z, __global float* res,
                         int j, int P, int N, int nnz) {
    int i = get_global_id(0);
    if (i >= nnz) return;
    int c = cols[i];
    if (Z[j * N + c]) res[i] -= A[j * P + rows[i]] * S[j * N + c];
}

// Z-step fused: add back, then scatter asq/ax with the updated residual.
__kernel void z_addback_scatter(__global const int* rows,
                                __global const int* cols,
                                __global const float* A,
                                __global const float* S,
                                __global const uchar* Z,
                                __global float* res,
                                __global float* asq, __global float* ax,
                                int j, int P, int N, int nnz) {
    int i = get_global_id(0);
    if (i >= nnz) return;
    int c = cols[i];
    float a = A[j * P + rows[i]];
    float r1 = res[i];
    if (Z[j * N + c]) r1 += a * S[j * N + c];
    res[i] = r1;
    addf(&asq[c], a * a);
    addf(&ax[c], a * r1);
}

__kernel void sample_z(__global const float* S, __global uchar* Z,
                       __global const float* asq, __global const float* ax,
                       int j, int N, float phi, float pi_j, ulong seed) {
    int i = get_global_id(0);
    if (i >= N) return;
    float s = S[j * N + i];
    float lr = -(s * s * asq[i] * 0.5f - s * ax[i]) * phi;
    lr = clamp(lr, -80.0f, 80.0f);
    float t = exp(lr) * pi_j;
    float p = t / (t + (1.0f - pi_j));
    Z[j * N + i] = (hash_uniform(seed, (ulong)i, 7UL) < p) ? (uchar)1 : (uchar)0;
}

__kernel void z_subtract(__global const int* rows, __global const int* cols,
                         __global const float* A, __global const float* S,
                         __global const uchar* Z, __global float* res,
                         int j, int P, int N, int nnz) {
    int i = get_global_id(0);
    if (i >= nnz) return;
    int c = cols[i];
    if (Z[j * N + c]) res[i] -= A[j * P + rows[i]] * S[j * N + c];
}

// S-step fused: add back (active only), scatter asq/ax (active only).
__kernel void s_addback_scatter(__global const int* rows,
                                __global const int* cols,
                                __global const float* A,
                                __global const float* S,
                                __global const uchar* Z,
                                __global float* res,
                                __global float* asq, __global float* ax,
                                int j, int P, int N, int nnz) {
    int i = get_global_id(0);
    if (i >= nnz) return;
    int c = cols[i];
    if (!Z[j * N + c]) return;
    float a = A[j * P + rows[i]];
    float r1 = res[i] + a * S[j * N + c];
    res[i] = r1;
    addf(&asq[c], a * a);
    addf(&ax[c], a * r1);
}

__kernel void sample_s(__global float* S, __global const uchar* Z,
                       __global const float* asq, __global const float* ax,
                       int j, int N, float phi, float alpha, ulong seed) {
    int i = get_global_id(0);
    if (i >= N) return;
    float nrm = hash_normal(seed, (ulong)i);
    if (Z[j * N + i]) {
        float sig = 1.0f / (alpha + phi * asq[i]);
        float mu = phi * sig * ax[i];
        S[j * N + i] = nrm * sqrt(sig) + mu;
    } else {
        S[j * N + i] = nrm * sqrt(1.0f / alpha);
    }
}

__kernel void s_subtract(__global const int* rows, __global const int* cols,
                         __global const float* A, __global const float* S,
                         __global const uchar* Z, __global float* res,
                         int j, int P, int N, int nnz) {
    int i = get_global_id(0);
    if (i >= nnz) return;
    int c = cols[i];
    if (Z[j * N + c]) res[i] -= A[j * P + rows[i]] * S[j * N + c];
}

// zsum: TG threads per atom, int atomics (exact counts).
__kernel void zsum_kernel(__global const uchar* Z, __global int* zsum,
                          int N, int K, int TG) {
    int gid = get_global_id(0);
    int k = gid / TG;
    if (k >= K) return;
    int t = gid % TG;
    int per = (N + TG - 1) / TG;
    int lo = t * per, hi = min(N, lo + per);
    int s = 0;
    __global const uchar* row = Z + k * N;
    for (int i = lo; i < hi; i++) s += row[i];
    atomic_add(&zsum[k], s);
}

// sdot: float4 grid-stride over S, plus scalar tail handled by thread 0.
__kernel void sdot_kernel(__global const float* S, __global float* out,
                          int total4, int total) {
    int i = get_global_id(0);
    if (i >= 1024) return;
    __global const float4* S4 = (__global const float4*)S;
    float acc = 0.0f;
    for (int idx = i; idx < total4; idx += 1024) {
        float4 v = S4[idx];
        acc += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
    addf(out, acc);
    if (i == 0) {
        float tail = 0.0f;
        for (int idx = total4 * 4; idx < total; idx++) {
            float v = S[idx];
            tail += v * v;
        }
        if (tail != 0.0f) addf(out, tail);
    }
}

// Folding: thread per (patch, 64-wide block of patch vector).
__kernel void fold_kernel(__global const float* A, __global const float* S,
                          __global const uchar* Z, __global float* img,
                          __global const int* itab, __global const int* jtab,
                          __global const int* map_band,
                          __global const int* map_rr,
                          __global const int* map_cc,
                          int P, int N, int K, int nband, int imgW, int Ni,
                          int blocks_per_patch) {
    int gid = get_global_id(0);
    int blk = gid % blocks_per_patch;
    int patch = gid / blocks_per_patch;
    if (patch >= N) return;
    int base = blk * 32;
    int lim = min(32, P - base);
    if (lim <= 0) return;
    float acc[32];
    for (int t = 0; t < 32; t++) acc[t] = 0.0f;
    for (int k = 0; k < K; k++) {
        float coef = Z[k * N + patch] ? S[k * N + patch] : 0.0f;
        if (coef == 0.0f) continue;
        __global const float* arow = A + k * P + base;
        for (int t = 0; t < lim; t++) acc[t] += arow[t] * coef;
    }
    int ii = patch % Ni;
    int jj = patch / Ni;
    int i0 = itab[ii], j0 = jtab[jj];
    for (int t = 0; t < lim; t++) {
        int p = base + t;
        int pix = (i0 + map_rr[p]) * imgW + (j0 + map_cc[p]);
        addf(&img[pix * nband + map_band[p]], acc[t]);
    }
}

// Full-block variant (P % 32 == 0): compile-time loop bounds.
__kernel void fold_kernel_full(__global const float* A, __global const float* S,
                               __global const uchar* Z, __global float* img,
                               __global const int* itab, __global const int* jtab,
                               __global const int* map_band,
                               __global const int* map_rr,
                               __global const int* map_cc,
                               int P, int N, int K, int nband, int imgW, int Ni,
                               int blocks_per_patch) {
    int gid = get_global_id(0);
    int blk = gid % blocks_per_patch;
    int patch = gid / blocks_per_patch;
    if (patch >= N) return;
    int base = blk * 32;
    float acc[32];
    for (int t = 0; t < 32; t++) acc[t] = 0.0f;
    for (int k = 0; k < K; k++) {
        float coef = Z[k * N + patch] ? S[k * N + patch] : 0.0f;
        if (coef == 0.0f) continue;
        __global const float* arow = A + k * P + base;
        for (int t = 0; t < 32; t++) acc[t] += arow[t] * coef;
    }
    int ii = patch % Ni;
    int jj = patch / Ni;
    int i0 = itab[ii], j0 = jtab[jj];
    for (int t = 0; t < 32; t++) {
        int p = base + t;
        int pix = (i0 + map_rr[p]) * imgW + (j0 + map_cc[p]);
        addf(&img[pix * nband + map_band[p]], acc[t]);
    }
}

__kernel void divide_kernel(__global float* img, __global const int* counts,
                            int nband, int total) {
    int i = get_global_id(0);
    if (i >= total) return;
    int pix = i / nband;
    int c = counts[pix];
    img[i] /= (c > 0 ? (float)c : 1.0f);
}
)CLC";

template <typename T>
static void setArg(cl_kernel k, cl_uint idx, const T& v) {
    CHK(clSetKernelArg(k, idx, sizeof(T), &v));
}

static double now_s() {
    using namespace std::chrono;
    static auto t0 = steady_clock::now();
    return duration_cast<duration<double>>(steady_clock::now() - t0).count();
}

struct Problem {
    int P = 0, N = 0, K = 0, nnz = 0, patch = 2;
    double omega = 1.0;
    int imgH = 0, imgW = 0, Ni = 0, Nj = 0;
    std::vector<int> rows, cols, itab, jtab;
    std::vector<float> xvals;
};

struct Dev {
    cl_context ctx = nullptr;
    cl_command_queue q = nullptr;
    cl_kernel k_residual, k_a_seg, k_a_reduce, k_a_sub, k_z_addscat, k_sample_z, k_z_sub;
    cl_kernel k_s_addscat, k_sample_s, k_s_sub, k_zsum, k_sdot;
    cl_kernel k_fold, k_fold_full, k_divide;
};

static Dev make_device() {
    Dev d;
    cl_uint nplat = 0;
    CHK(clGetPlatformIDs(0, nullptr, &nplat));
    std::vector<cl_platform_id> plats(nplat);
    CHK(clGetPlatformIDs(nplat, plats.data(), nullptr));
    cl_platform_id best_plat = nullptr;
    cl_device_id best_dev = nullptr;
    int best_score = -1;
    for (auto p : plats) {
        cl_uint ndev = 0;
        if (clGetDeviceIDs(p, CL_DEVICE_TYPE_GPU, 0, nullptr, &ndev) != CL_SUCCESS || !ndev)
            continue;
        std::vector<cl_device_id> devs(ndev);
        CHK(clGetDeviceIDs(p, CL_DEVICE_TYPE_GPU, ndev, devs.data(), nullptr));
        char name[256] = {0};
        clGetPlatformInfo(p, CL_PLATFORM_NAME, sizeof(name), name, nullptr);
        std::string ns(name);
        int score = 0;
        if (ns.find("Intel(R) OpenCL Graphics") != std::string::npos) score = 3;
        else if (ns.find("Intel") != std::string::npos) score = 2;
        else if (ns.find("rusticl") != std::string::npos) score = 1;
        if (score > best_score) { best_score = score; best_plat = p; best_dev = devs[0]; }
    }
    if (!best_dev) { std::fprintf(stderr, "no GPU device found\n"); std::exit(1); }
    char dname[256] = {0}, dver[128] = {0};
    clGetDeviceInfo(best_dev, CL_DEVICE_NAME, sizeof(dname), dname, nullptr);
    clGetDeviceInfo(best_dev, CL_DRIVER_VERSION, sizeof(dver), dver, nullptr);
    std::printf("device: %s (driver %s)\n", dname, dver);
    cl_int err;
    d.ctx = clCreateContext(nullptr, 1, &best_dev, nullptr, nullptr, &err);
    CHK(err);
    d.q = clCreateCommandQueueWithProperties(d.ctx, best_dev, nullptr, &err);
    CHK(err);
    cl_program prog = clCreateProgramWithSource(d.ctx, 1, &KERNEL_SRC, nullptr, &err);
    CHK(err);
    const char* opt_variants[3] = {"-cl-std=CL3.0 -cl-mad-enable", "-cl-mad-enable", ""};
    bool built = false;
    for (auto opts : opt_variants) {
        err = clBuildProgram(prog, 1, &best_dev, opts, nullptr, nullptr);
        if (err == CL_SUCCESS) { built = true; break; }
        size_t logsz = 0;
        clGetProgramBuildInfo(prog, best_dev, CL_PROGRAM_BUILD_LOG, 0, nullptr, &logsz);
        std::vector<char> log(logsz + 1);
        clGetProgramBuildInfo(prog, best_dev, CL_PROGRAM_BUILD_LOG, logsz, log.data(), nullptr);
        std::fprintf(stderr, "build with '%s' failed:\n%s\n", opts, log.data());
        prog = clCreateProgramWithSource(d.ctx, 1, &KERNEL_SRC, nullptr, &err);
        CHK(err);
    }
    if (!built) { std::fprintf(stderr, "kernel build failed\n"); std::exit(1); }
    auto kern = [&](const char* name) {
        cl_int e = 0;
        cl_kernel k = clCreateKernel(prog, name, &e);
        CHK(e);
        return k;
    };
    d.k_residual = kern("residual_init");
    d.k_a_seg = kern("a_seg_split");
    d.k_a_reduce = kern("a_reduce");
    d.k_a_sub = kern("a_subtract");
    d.k_z_addscat = kern("z_addback_scatter");
    d.k_sample_z = kern("sample_z");
    d.k_z_sub = kern("z_subtract");
    d.k_s_addscat = kern("s_addback_scatter");
    d.k_sample_s = kern("sample_s");
    d.k_s_sub = kern("s_subtract");
    d.k_zsum = kern("zsum_kernel");
    d.k_sdot = kern("sdot_kernel");
    d.k_fold = kern("fold_kernel");
    d.k_fold_full = kern("fold_kernel_full");
    d.k_divide = kern("divide_kernel");
    return d;
}

struct Buffers {
    cl_mem rows_b, cols_b, x_b, A_b, S_b, Z_b, res_b, diag_b, mu_b;
    cl_mem asq_b, ax_b, zsum_b, sdot_b, perm_b;
    cl_mem segptr_b, segrow_b, segbyrow_b, dpart_b, mpart_b;
};

static void run_sampler(Dev& d, const Problem& pr, int iters,
                        cl_mem& A_b_out, cl_mem& S_b_out, cl_mem& Z_b_out) {
    const int P = pr.P, N = pr.N, K = pr.K, nnz = pr.nnz;
    const int nb = pr.patch * pr.patch, nband = P / nb;
    auto buf = [&](size_t bytes) {
        cl_int e = 0;
        cl_mem m = clCreateBuffer(d.ctx, CL_MEM_READ_WRITE, bytes, nullptr, &e);
        CHK(e);
        return m;
    };
    auto writeBuf = [&](cl_mem m, const void* data, size_t bytes, size_t off = 0) {
        CHK(clEnqueueWriteBuffer(d.q, m, CL_TRUE, off, bytes, data, 0, nullptr, nullptr));
    };
    auto readBuf = [&](cl_mem m, void* data, size_t bytes, size_t off = 0) {
        CHK(clEnqueueReadBuffer(d.q, m, CL_TRUE, off, bytes, data, 0, nullptr, nullptr));
    };
    auto fillZero = [&](cl_mem m, size_t bytes) {
        const float z = 0.0f;
        CHK(clEnqueueFillBuffer(d.q, m, &z, sizeof(z), 0, bytes, 0, nullptr, nullptr));
    };
    const size_t LS[1] = {256};
    auto launch = [&](cl_kernel k, size_t global) {
        size_t g = ((global + LS[0] - 1) / LS[0]) * LS[0];
        CHK(clEnqueueNDRangeKernel(d.q, k, 1, nullptr, &g, LS, 0, nullptr, nullptr));
    };
    auto finish = [&]() { CHK(clFinish(d.q)); };

    // Row-major permutation of the support (stable by (row, col)).
    std::vector<int> perm(nnz);
    std::iota(perm.begin(), perm.end(), 0);
    std::sort(perm.begin(), perm.end(), [&](int a, int b) {
        if (pr.rows[a] != pr.rows[b]) return pr.rows[a] < pr.rows[b];
        return pr.cols[a] < pr.cols[b];
    });
    std::vector<int> rowptr(P + 1, 0);
    for (int idx : perm) rowptr[pr.rows[idx] + 1]++;
    for (int i = 0; i < P; i++) rowptr[i + 1] += rowptr[i];
    // Split row segments into chunks of at most 64 entries (load balance).
    const int SEG_MAX = 64;
    std::vector<int> segptr;
    segptr.push_back(0);
    std::vector<int> segrow;
    segrow.reserve(nnz);
    std::vector<int> segbyrow(P + 1, 0);
    for (int p = 0; p < P; p++) {
        for (int s = rowptr[p]; s < rowptr[p + 1]; s += SEG_MAX) {
            segptr.push_back(std::min(rowptr[p + 1], s + SEG_MAX));
            segrow.push_back(p);
        }
        segbyrow[p + 1] = (int)segrow.size();
    }
    const int nseg = (int)segrow.size();
    std::printf("support segments: %d (nnz=%d)\n", nseg, nnz);

    Buffers B;
    B.rows_b = buf(nnz * sizeof(int));
    B.cols_b = buf(nnz * sizeof(int));
    B.x_b = buf(nnz * sizeof(float));
    B.A_b = buf((size_t)K * P * sizeof(float));
    B.S_b = buf((size_t)K * N * sizeof(float));
    B.Z_b = buf((size_t)K * N * sizeof(unsigned char));
    B.res_b = buf(nnz * sizeof(float));
    B.diag_b = buf(P * sizeof(float));
    B.mu_b = buf(P * sizeof(float));
    B.asq_b = buf(N * sizeof(float));
    B.ax_b = buf(N * sizeof(float));
    B.zsum_b = buf(K * sizeof(int));
    B.sdot_b = buf(sizeof(float));
    B.perm_b = buf(nnz * sizeof(int));
    B.segptr_b = buf((nseg + 1) * sizeof(int));
    B.segrow_b = buf(std::max(nseg, 1) * sizeof(int));
    B.segbyrow_b = buf((P + 1) * sizeof(int));
    B.dpart_b = buf(std::max(nseg, 1) * sizeof(float));
    B.mpart_b = buf(std::max(nseg, 1) * sizeof(float));
    writeBuf(B.rows_b, pr.rows.data(), nnz * sizeof(int));
    writeBuf(B.cols_b, pr.cols.data(), nnz * sizeof(int));
    writeBuf(B.x_b, pr.xvals.data(), nnz * sizeof(float));
    writeBuf(B.perm_b, perm.data(), nnz * sizeof(int));
    writeBuf(B.segptr_b, segptr.data(), (nseg + 1) * sizeof(int));
    if (nseg > 0) writeBuf(B.segrow_b, segrow.data(), nseg * sizeof(int));
    writeBuf(B.segbyrow_b, segbyrow.data(), (P + 1) * sizeof(int));

    std::mt19937_64 hrng(12345);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    {
        std::vector<float> Ahost((size_t)K * P), Shost((size_t)K * N);
        for (auto& v : Ahost) v = nd(hrng);
        for (auto& v : Shost) v = nd(hrng);
        writeBuf(B.A_b, Ahost.data(), Ahost.size() * sizeof(float));
        writeBuf(B.S_b, Shost.data(), Shost.size() * sizeof(float));
    }
    std::vector<unsigned char> zerosKN((size_t)K * N, 0);
    writeBuf(B.Z_b, zerosKN.data(), zerosKN.size());

    // Tridiagonal OU precision (float64).
    std::vector<double> dT(nband), eT(std::max(0, nband - 1));
    if (nband == 1) {
        dT[0] = 1.0;
    } else {
        double rho = std::exp(-1.0 / pr.omega);
        double denom = 1.0 - rho * rho;
        for (int i = 0; i < nband; i++) dT[i] = (1 + rho * rho) / denom;
        dT[0] = dT[nband - 1] = 1.0 / denom;
        for (int i = 0; i < nband - 1; i++) eT[i] = -rho / denom;
    }

    std::vector<float> Pi(K, 1.0f), tao(K, 1.0f);
    float phi = 1.0f, alpha = 1.0f;
    unsigned long long draw_counter = 0x2545F4914F6CDD1DULL;
    auto next_seed = [&]() {
        draw_counter += 0x9E3779B97F4A7C15ULL;
        return (cl_ulong)draw_counter;
    };

    std::vector<float> diagv(P), mudata(P), eps(P), Acol(P);
    std::vector<double> dl(nband), el(std::max(0, nband - 1)), yv(nband), xv(nband),
        es(std::max(0, nband - 1));
    std::vector<int> zsums(K);
    std::vector<float> reshost(nnz);
    std::vector<float> Ahost((size_t)K * P);
    std::mt19937_64 hyper_rng(777);

    double ph_res = 0, ph_A = 0, ph_Z = 0, ph_S = 0, ph_hyp = 0;
    for (int it = 1; it <= iters; it++) {
        double t_it = now_s();
        double ts = now_s();
        setArg(d.k_residual, 0, B.rows_b); setArg(d.k_residual, 1, B.cols_b);
        setArg(d.k_residual, 2, B.x_b); setArg(d.k_residual, 3, B.A_b);
        setArg(d.k_residual, 4, B.S_b); setArg(d.k_residual, 5, B.Z_b);
        setArg(d.k_residual, 6, B.res_b); setArg(d.k_residual, 7, P);
        setArg(d.k_residual, 8, N); setArg(d.k_residual, 9, K);
        setArg(d.k_residual, 10, nnz);
        launch(d.k_residual, nnz);
        finish();
        ph_res += now_s() - ts; ts = now_s();

        for (int j = 0; j < K; j++) {
            setArg(d.k_a_seg, 0, B.cols_b); setArg(d.k_a_seg, 1, B.A_b);
            setArg(d.k_a_seg, 2, B.S_b); setArg(d.k_a_seg, 3, B.Z_b);
            setArg(d.k_a_seg, 4, B.res_b); setArg(d.k_a_seg, 5, B.segptr_b);
            setArg(d.k_a_seg, 6, B.segrow_b); setArg(d.k_a_seg, 7, B.perm_b);
            setArg(d.k_a_seg, 8, B.dpart_b); setArg(d.k_a_seg, 9, B.mpart_b);
            setArg(d.k_a_seg, 10, j); setArg(d.k_a_seg, 11, P);
            setArg(d.k_a_seg, 12, N); setArg(d.k_a_seg, 13, nseg);
            launch(d.k_a_seg, std::max(nseg, 1));
            setArg(d.k_a_reduce, 0, B.dpart_b); setArg(d.k_a_reduce, 1, B.mpart_b);
            setArg(d.k_a_reduce, 2, B.segbyrow_b); setArg(d.k_a_reduce, 3, B.diag_b);
            setArg(d.k_a_reduce, 4, B.mu_b); setArg(d.k_a_reduce, 5, P);
            launch(d.k_a_reduce, P);
            readBuf(B.diag_b, diagv.data(), P * sizeof(float));
            readBuf(B.mu_b, mudata.data(), P * sizeof(float));
            for (int i = 0; i < P; i++) eps[i] = nd(hrng);
            double tj = (double)tao[j] * (double)P;
            for (int i = 0; i < nband - 1; i++) es[i] = tj * eT[i];
            for (int blk = 0; blk < nb; blk++) {
                int off = blk * nband;
                dl[0] = std::sqrt(tj * dT[0] + phi * diagv[off]);
                if (nband > 1) el[0] = es[0] / dl[0];
                for (int i = 1; i < nband - 1; i++) {
                    dl[i] = std::sqrt(tj * dT[i] + phi * diagv[off + i] - el[i - 1] * el[i - 1]);
                    el[i] = es[i] / dl[i];
                }
                if (nband > 1)
                    dl[nband - 1] = std::sqrt(tj * dT[nband - 1] + phi * diagv[off + nband - 1] - el[nband - 2] * el[nband - 2]);
                yv[0] = mudata[off] / dl[0];
                for (int i = 1; i < nband; i++) yv[i] = (mudata[off + i] - el[i - 1] * yv[i - 1]) / dl[i];
                xv[nband - 1] = yv[nband - 1] / dl[nband - 1];
                for (int i = nband - 2; i >= 0; i--) xv[i] = (yv[i] - el[i] * xv[i + 1]) / dl[i];
                double tdraw = eps[off + nband - 1] / dl[nband - 1];
                Acol[off + nband - 1] = (float)(phi * xv[nband - 1] + tdraw);
                for (int i = nband - 2; i >= 0; i--) {
                    tdraw = (eps[off + i] - el[i] * tdraw) / dl[i];
                    Acol[off + i] = (float)(phi * xv[i] + tdraw);
                }
            }
            writeBuf(B.A_b, Acol.data(), P * sizeof(float), (size_t)j * P * sizeof(float));
            setArg(d.k_a_sub, 0, B.rows_b); setArg(d.k_a_sub, 1, B.cols_b);
            setArg(d.k_a_sub, 2, B.A_b); setArg(d.k_a_sub, 3, B.S_b);
            setArg(d.k_a_sub, 4, B.Z_b); setArg(d.k_a_sub, 5, B.res_b);
            setArg(d.k_a_sub, 6, j); setArg(d.k_a_sub, 7, P);
            setArg(d.k_a_sub, 8, N); setArg(d.k_a_sub, 9, nnz);
            launch(d.k_a_sub, nnz);
        }
        finish();
        ph_A += now_s() - ts; ts = now_s();

        for (int j = 0; j < K; j++) {
            fillZero(B.asq_b, N * sizeof(float));
            fillZero(B.ax_b, N * sizeof(float));
            setArg(d.k_z_addscat, 0, B.rows_b); setArg(d.k_z_addscat, 1, B.cols_b);
            setArg(d.k_z_addscat, 2, B.A_b); setArg(d.k_z_addscat, 3, B.S_b);
            setArg(d.k_z_addscat, 4, B.Z_b); setArg(d.k_z_addscat, 5, B.res_b);
            setArg(d.k_z_addscat, 6, B.asq_b); setArg(d.k_z_addscat, 7, B.ax_b);
            setArg(d.k_z_addscat, 8, j); setArg(d.k_z_addscat, 9, P);
            setArg(d.k_z_addscat, 10, N); setArg(d.k_z_addscat, 11, nnz);
            launch(d.k_z_addscat, nnz);
            cl_ulong sd = next_seed();
            setArg(d.k_sample_z, 0, B.S_b); setArg(d.k_sample_z, 1, B.Z_b);
            setArg(d.k_sample_z, 2, B.asq_b); setArg(d.k_sample_z, 3, B.ax_b);
            setArg(d.k_sample_z, 4, j); setArg(d.k_sample_z, 5, N);
            setArg(d.k_sample_z, 6, phi); setArg(d.k_sample_z, 7, Pi[j]);
            setArg(d.k_sample_z, 8, sd);
            launch(d.k_sample_z, N);
            setArg(d.k_z_sub, 0, B.rows_b); setArg(d.k_z_sub, 1, B.cols_b);
            setArg(d.k_z_sub, 2, B.A_b); setArg(d.k_z_sub, 3, B.S_b);
            setArg(d.k_z_sub, 4, B.Z_b); setArg(d.k_z_sub, 5, B.res_b);
            setArg(d.k_z_sub, 6, j); setArg(d.k_z_sub, 7, P);
            setArg(d.k_z_sub, 8, N); setArg(d.k_z_sub, 9, nnz);
            launch(d.k_z_sub, nnz);
        }
        finish();
        ph_Z += now_s() - ts; ts = now_s();

        for (int j = 0; j < K; j++) {
            fillZero(B.asq_b, N * sizeof(float));
            fillZero(B.ax_b, N * sizeof(float));
            setArg(d.k_s_addscat, 0, B.rows_b); setArg(d.k_s_addscat, 1, B.cols_b);
            setArg(d.k_s_addscat, 2, B.A_b); setArg(d.k_s_addscat, 3, B.S_b);
            setArg(d.k_s_addscat, 4, B.Z_b); setArg(d.k_s_addscat, 5, B.res_b);
            setArg(d.k_s_addscat, 6, B.asq_b); setArg(d.k_s_addscat, 7, B.ax_b);
            setArg(d.k_s_addscat, 8, j); setArg(d.k_s_addscat, 9, P);
            setArg(d.k_s_addscat, 10, N); setArg(d.k_s_addscat, 11, nnz);
            launch(d.k_s_addscat, nnz);
            cl_ulong sd = next_seed();
            setArg(d.k_sample_s, 0, B.S_b); setArg(d.k_sample_s, 1, B.Z_b);
            setArg(d.k_sample_s, 2, B.asq_b); setArg(d.k_sample_s, 3, B.ax_b);
            setArg(d.k_sample_s, 4, j); setArg(d.k_sample_s, 5, N);
            setArg(d.k_sample_s, 6, phi); setArg(d.k_sample_s, 7, alpha);
            setArg(d.k_sample_s, 8, sd);
            launch(d.k_sample_s, N);
            setArg(d.k_s_sub, 0, B.rows_b); setArg(d.k_s_sub, 1, B.cols_b);
            setArg(d.k_s_sub, 2, B.A_b); setArg(d.k_s_sub, 3, B.S_b);
            setArg(d.k_s_sub, 4, B.Z_b); setArg(d.k_s_sub, 5, B.res_b);
            setArg(d.k_s_sub, 6, j); setArg(d.k_s_sub, 7, P);
            setArg(d.k_s_sub, 8, N); setArg(d.k_s_sub, 9, nnz);
            launch(d.k_s_sub, nnz);
        }
        finish();
        ph_S += now_s() - ts; ts = now_s();

        const int TG = 512;
        setArg(d.k_zsum, 0, B.Z_b); setArg(d.k_zsum, 1, B.zsum_b);
        setArg(d.k_zsum, 2, N); setArg(d.k_zsum, 3, K); setArg(d.k_zsum, 4, TG);
        { std::vector<int> zz(K, 0); writeBuf(B.zsum_b, zz.data(), K * sizeof(int)); }
        launch(d.k_zsum, (size_t)K * TG);
        readBuf(B.zsum_b, zsums.data(), K * sizeof(int));
        readBuf(B.res_b, reshost.data(), nnz * sizeof(float));
        double rss = 0;
        for (int i = 0; i < nnz; i++) rss += (double)reshost[i] * reshost[i];
        float sdot0 = 0.0f;
        writeBuf(B.sdot_b, &sdot0, sizeof(float));
        int total = (int)((size_t)K * N);
        setArg(d.k_sdot, 0, B.S_b); setArg(d.k_sdot, 1, B.sdot_b);
        setArg(d.k_sdot, 2, total / 4); setArg(d.k_sdot, 3, total);
        launch(d.k_sdot, 1024);
        float sdot = 0;
        readBuf(B.sdot_b, &sdot, sizeof(float));
        auto gamma_sample = [&](double shape, double scale) {
            std::gamma_distribution<double> gd(shape, scale);
            return gd(hyper_rng);
        };
        double b0 = N / 4.0;
        for (int j = 0; j < K; j++) {
            double g1 = gamma_sample(1.0 + zsums[j], 1.0);
            double g2 = gamma_sample(b0 + N - zsums[j], 1.0);
            Pi[j] = (float)(g1 / (g1 + g2));
        }
        phi = (float)gamma_sample(1e-5 + 0.5 * nnz, 1.0 / (1e-5 + 0.5 * rss));
        alpha = (float)gamma_sample(1e-5 + 0.5 * (double)K * N,
                                     1.0 / (1e-5 + 0.5 * (double)sdot));
        readBuf(B.A_b, Ahost.data(), Ahost.size() * sizeof(float));
        double ai1 = 1e-5 + P / 2.0;
        for (int j = 0; j < K; j++) {
            double quad = 0;
            for (int blk = 0; blk < nb; blk++) {
                const float* x = &Ahost[(size_t)j * P + blk * nband];
                for (int i = 0; i < nband; i++) quad += dT[i] * (double)x[i] * x[i];
                for (int i = 0; i < nband - 1; i++)
                    quad += 2.0 * eT[i] * (double)x[i] * x[i + 1];
            }
            double bi1 = 1e-5 + 0.5 * quad * P;
            tao[j] = (float)gamma_sample(ai1, 1.0 / bi1);
        }
        finish();
        ph_hyp += now_s() - ts;
        double mse = rss / std::max(nnz, 1);
        std::printf("iter %3d  time %7.3fs  mse %.6g\n", it, now_s() - t_it, mse);
        std::fflush(stdout);
    }
    std::printf("phases/iter: res=%.3fs A=%.3fs Z=%.3fs S=%.3fs hyp=%.3fs\n",
                ph_res / iters, ph_A / iters, ph_Z / iters, ph_S / iters,
                ph_hyp / iters);
    bool finite = true;
    for (float v : Ahost) finite &= std::isfinite(v);
    std::printf("A finite=%d\n", (int)finite);
    A_b_out = B.A_b; S_b_out = B.S_b; Z_b_out = B.Z_b;
}

static void fold_and_write(Dev& d, const Problem& pr, cl_mem A_b, cl_mem S_b,
                           cl_mem Z_b, const char* out_path) {
    const int P = pr.P, N = pr.N, K = pr.K;
    const int ps = pr.patch, nband = P / (ps * ps);
    const int H = pr.imgH, W = pr.imgW;
    double t0 = now_s();
    auto buf = [&](size_t bytes) {
        cl_int e = 0;
        cl_mem m = clCreateBuffer(d.ctx, CL_MEM_READ_WRITE, bytes, nullptr, &e);
        CHK(e);
        return m;
    };
    auto writeBuf = [&](cl_mem m, const void* data, size_t bytes) {
        CHK(clEnqueueWriteBuffer(d.q, m, CL_TRUE, 0, bytes, data, 0, nullptr, nullptr));
    };
    const size_t LS[1] = {256};
    auto launch = [&](cl_kernel k, size_t global) {
        size_t g = ((global + LS[0] - 1) / LS[0]) * LS[0];
        CHK(clEnqueueNDRangeKernel(d.q, k, 1, nullptr, &g, LS, 0, nullptr, nullptr));
    };
    // Flat-index maps for the patch vector layout (band, col, row).
    std::vector<int> map_band(P), map_rr(P), map_cc(P);
    for (int p = 0; p < P; p++) {
        int band = p / (ps * ps);
        int rem = p % (ps * ps);
        map_band[p] = band;
        map_cc[p] = rem / ps;
        map_rr[p] = rem % ps;
    }
    std::vector<int> counts((size_t)H * W, 0);
    for (int jj = 0; jj < pr.Nj; jj++)
        for (int ii = 0; ii < pr.Ni; ii++)
            for (int rr = 0; rr < ps; rr++)
                for (int cc = 0; cc < ps; cc++)
                    counts[(size_t)(pr.itab[ii] + rr) * W + (pr.jtab[jj] + cc)]++;

    cl_mem img_b = buf((size_t)H * W * nband * sizeof(float));
    cl_mem counts_b = buf((size_t)H * W * sizeof(int));
    cl_mem itab_b = buf(pr.Ni * sizeof(int));
    cl_mem jtab_b = buf(pr.Nj * sizeof(int));
    cl_mem mb_b = buf(P * sizeof(int)), mr_b = buf(P * sizeof(int)), mc_b = buf(P * sizeof(int));
    { const float z = 0.0f;
      CHK(clEnqueueFillBuffer(d.q, img_b, &z, sizeof(z), 0,
                              (size_t)H * W * nband * sizeof(float), 0, nullptr, nullptr)); }
    writeBuf(counts_b, counts.data(), counts.size() * sizeof(int));
    writeBuf(itab_b, pr.itab.data(), pr.Ni * sizeof(int));
    writeBuf(jtab_b, pr.jtab.data(), pr.Nj * sizeof(int));
    writeBuf(mb_b, map_band.data(), P * sizeof(int));
    writeBuf(mr_b, map_rr.data(), P * sizeof(int));
    writeBuf(mc_b, map_cc.data(), P * sizeof(int));

    int blocks_per_patch = (P + 31) / 32;
    cl_kernel fk = (P % 32 == 0) ? d.k_fold_full : d.k_fold;
    setArg(fk, 0, A_b); setArg(fk, 1, S_b); setArg(fk, 2, Z_b);
    setArg(fk, 3, img_b); setArg(fk, 4, itab_b);
    setArg(fk, 5, jtab_b); setArg(fk, 6, mb_b);
    setArg(fk, 7, mr_b); setArg(fk, 8, mc_b);
    setArg(fk, 9, P); setArg(fk, 10, N); setArg(fk, 11, K);
    setArg(fk, 12, nband); setArg(fk, 13, W);
    setArg(fk, 14, pr.Ni); setArg(fk, 15, blocks_per_patch);
    launch(fk, (size_t)N * blocks_per_patch);
    setArg(d.k_divide, 0, img_b); setArg(d.k_divide, 1, counts_b);
    setArg(d.k_divide, 2, nband); setArg(d.k_divide, 3, (int)((size_t)H * W * nband));
    launch(d.k_divide, (size_t)H * W * nband);
    CHK(clFinish(d.q));
    double t_fold = now_s() - t0;

    // Stream the image back in row slabs (avoids a full-image host copy).
    FILE* f = std::fopen(out_path, "wb");
    int hdr[3] = {H, W, nband};
    std::fwrite(hdr, sizeof(int), 3, f);
    bool finite = true;
    const int SLAB_ROWS = 64;
    std::vector<float> slab((size_t)SLAB_ROWS * W * nband);
    for (int y0 = 0; y0 < H; y0 += SLAB_ROWS) {
        int rows = std::min(SLAB_ROWS, H - y0);
        size_t count = (size_t)rows * W * nband;
        size_t off = (size_t)y0 * W * nband * sizeof(float);
        CHK(clEnqueueReadBuffer(d.q, img_b, CL_TRUE, off, count * sizeof(float),
                                slab.data(), 0, nullptr, nullptr));
        for (size_t i = 0; i < count; i++) finite &= std::isfinite(slab[i]);
        std::fwrite(slab.data(), sizeof(float), count, f);
    }
    std::fclose(f);
    std::printf("fold+write: %.2fs (kernel %.2fs), finite=%d, wrote %s\n",
                now_s() - t0, t_fold, (int)finite, out_path);
}

static bool read_problem_file(const char* path, Problem& pr) {
    FILE* f = std::fopen(path, "rb");
    if (!f) return false;
    int hdr[9];
    if (std::fread(hdr, sizeof(int), 9, f) != 9) { std::fclose(f); return false; }
    pr.P = hdr[0]; pr.N = hdr[1]; pr.K = hdr[2]; pr.nnz = hdr[3];
    pr.patch = hdr[4]; pr.imgH = hdr[5]; pr.imgW = hdr[6];
    pr.Ni = hdr[7]; pr.Nj = hdr[8];
    if (std::fread(&pr.omega, sizeof(double), 1, f) != 1) { std::fclose(f); return false; }
    pr.rows.resize(pr.nnz); pr.cols.resize(pr.nnz); pr.xvals.resize(pr.nnz);
    pr.itab.resize(pr.Ni); pr.jtab.resize(pr.Nj);
    bool ok = std::fread(pr.rows.data(), sizeof(int), pr.nnz, f) == (size_t)pr.nnz &&
              std::fread(pr.cols.data(), sizeof(int), pr.nnz, f) == (size_t)pr.nnz &&
              std::fread(pr.xvals.data(), sizeof(float), pr.nnz, f) == (size_t)pr.nnz &&
              std::fread(pr.itab.data(), sizeof(int), pr.Ni, f) == (size_t)pr.Ni &&
              std::fread(pr.jtab.data(), sizeof(int), pr.Nj, f) == (size_t)pr.Nj;
    std::fclose(f);
    return ok;
}

static void dump_problem(const Problem& pr, const char* path) {
    FILE* f = std::fopen(path, "wb");
    int hdr[9] = {pr.P, pr.N, pr.K, pr.nnz, pr.patch, pr.imgH, pr.imgW, pr.Ni, pr.Nj};
    std::fwrite(hdr, sizeof(int), 9, f);
    std::fwrite(&pr.omega, sizeof(double), 1, f);
    std::fwrite(pr.rows.data(), sizeof(int), pr.nnz, f);
    std::fwrite(pr.cols.data(), sizeof(int), pr.nnz, f);
    std::fwrite(pr.xvals.data(), sizeof(float), pr.nnz, f);
    std::fwrite(pr.itab.data(), sizeof(int), pr.Ni, f);
    std::fwrite(pr.jtab.data(), sizeof(int), pr.Nj, f);
    std::fclose(f);
}

int main(int argc, char** argv) {
    std::string mode = (argc > 1) ? argv[1] : "--small";
    int iters = 15;
    bool do_fold = false;
    const char* in_path = nullptr;
    const char* out_path = nullptr;
    for (int i = 2; i < argc; i++) {
        std::string a = argv[i];
        if (a.rfind("--iters=", 0) == 0) iters = std::atoi(a.c_str() + 8);
        else if (a == "--fold") do_fold = true;
        else if (!in_path) in_path = argv[i];
        else if (!out_path) out_path = argv[i];
    }

    Problem pr;
    pr.patch = 2;
    std::mt19937_64 rng(42);
    if (mode == "--small") {
        pr.P = 48; pr.N = 23 * 23; pr.K = 16; pr.omega = 12.0;
        pr.imgH = 24; pr.imgW = 24; pr.Ni = 23; pr.Nj = 23;
        pr.nnz = (pr.P * pr.N) / 4;
        std::vector<int> all(pr.P * pr.N);
        std::iota(all.begin(), all.end(), 0);
        std::shuffle(all.begin(), all.end(), rng);
        all.resize(pr.nnz);
        std::sort(all.begin(), all.end(), [](int a, int b) {
            int ca = a / 48, ra = a % 48, cb = b / 48, rb = b % 48;
            return (ca != cb) ? ca < cb : ra < rb;
        });
        pr.itab.resize(pr.Ni); pr.jtab.resize(pr.Nj);
        std::iota(pr.itab.begin(), pr.itab.end(), 0);
        std::iota(pr.jtab.begin(), pr.jtab.end(), 0);
        pr.rows.resize(pr.nnz); pr.cols.resize(pr.nnz); pr.xvals.resize(pr.nnz);
        std::uniform_real_distribution<float> uf(0.0f, 1.0f);
        for (int i = 0; i < pr.nnz; i++) {
            pr.cols[i] = all[i] / pr.P;
            pr.rows[i] = all[i] % pr.P;
            pr.xvals[i] = uf(rng);
        }
        dump_problem(pr, "/tmp/opencode/bpfa-opencl-proto/problem.bin");
        std::printf("small problem: P=%d N=%d K=%d nnz=%d\n", pr.P, pr.N, pr.K, pr.nnz);
    } else if (mode == "--bench") {
        iters = (iters == 15) ? 2 : iters;
        pr.P = 4096; pr.N = 767 * 1023; pr.K = 128; pr.omega = 1024.0;
        pr.imgH = 768; pr.imgW = 1024; pr.Ni = 767; pr.Nj = 1023;
        pr.nnz = 111164;
        std::uniform_int_distribution<int> ur(0, pr.P - 1), uc(0, pr.N - 1);
        std::uniform_real_distribution<float> uf(0.0f, 1.0f);
        pr.rows.resize(pr.nnz); pr.cols.resize(pr.nnz); pr.xvals.resize(pr.nnz);
        for (int i = 0; i < pr.nnz; i++) {
            pr.rows[i] = ur(rng); pr.cols[i] = uc(rng); pr.xvals[i] = uf(rng);
        }
        pr.itab.resize(pr.Ni); pr.jtab.resize(pr.Nj);
        std::iota(pr.itab.begin(), pr.itab.end(), 0);
        std::iota(pr.jtab.begin(), pr.jtab.end(), 0);
        std::printf("bench problem: P=%d N=%d K=%d nnz=%d\n", pr.P, pr.N, pr.K, pr.nnz);
    } else if (mode == "--run") {
        if (!in_path || !out_path || !read_problem_file(in_path, pr)) {
            std::fprintf(stderr, "usage: bpfa_opencl --run in.bin out.bin [--iters=N]\n");
            return 1;
        }
        pr.patch = pr.patch;
        std::printf("run problem: P=%d N=%d K=%d nnz=%d img=%dx%dx%d\n",
                    pr.P, pr.N, pr.K, pr.nnz, pr.imgH, pr.imgW, pr.P / (pr.patch * pr.patch));
        do_fold = true;
    } else {
        std::fprintf(stderr, "unknown mode %s\n", mode.c_str());
        return 1;
    }

    Dev d = make_device();
    cl_mem A_b, S_b, Z_b;
    run_sampler(d, pr, iters, A_b, S_b, Z_b);
    if (do_fold) {
        const char* op = out_path ? out_path : "/tmp/opencode/bpfa-opencl-proto/recon.bin";
        fold_and_write(d, pr, A_b, S_b, Z_b, op);
    }
    return 0;
}
