// SoftCRISP (soft.py) as fused CUDA kernels, forward and backward, called on the memory of torch tensors.
//
// Nothing here depends on the shape at compile time: batch, channels, height, width, S and the chain of levels
// are run-time arguments of the kernels.
//
// Layouts (all contiguous, R = float or double):
//   x       (B, C, H, W)            the input; the image is padded to (Hp, Wp) = (gh S, gw S) implicitly
//   X_l     (B, C, h, w)            block means of level l (f x f pixels, mean over the pixels inside the image,
//                                   scaled to unit length if normalize); for f = 1 without normalize x is read directly
//   Q       (B, 9, h, w)            the assignment of a step, pixel layout (the output is the last one)
//   ST      (B, C + 4, gh, gw)      a state of the clusters: mean features, center relative to the center of the
//                                   cluster's own cell (y, x), mass, norm of the mean before scaling to unit length
// Forward, per step:                   AssignK (per pixel: 9 distances, neighbor term, softmax)
//                                      TotK    (per cluster, channel and cell around it: weighted sums)
//                                      FinK    (per cluster: the new state)
// The upsampling of q between levels is never materialised: TotK / AssignK read the coarser q with a factor r.
// Backward, per step in reverse:       ClAdjK  (per cluster: adjoint of the state -> adjoint of the sums)
//                                      PixK    (per pixel: adjoint of q from all its consumers, softmax, x)
//                                      TotK    (the same kernel, on the adjoint of the logits)
//
// These kernels (the "direct" path) do 18 C multiply-adds per pixel and step one channel at a time: their time grows with
// the number of channels C. For many channels there is a second path ("GEMM" path, Params.gemm, below the direct one):
// the products with the features are matrix products over the cells (cuBLAS gemmStridedBatched, one batch entry per
// cell), and kernels do what is left, which does not depend on C per pixel. Its layouts and steps are described where it starts.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

#include <cuda_runtime.h>
#include <dlfcn.h>
#define DV __device__ inline
#define DM __device__

namespace soft_crisp {

static thread_local int ERR = 0;
static thread_local char MSG[512] = "";    // what failed (soft_crisp_error)
// A thread has a 32 bit index, and cuBLAS takes 32 bit sizes: no launch has more than MAX_THREADS threads (larger ones
// are split over the channels where the count grows with the channels, else the call fails before anything runs), and no
// call of cuBLAS covers more than MAX_GEMM elements of one operand (the batch is split).
const long long MAX_THREADS = 2147483647LL - 256;
const long long MAX_GEMM = 1LL << 30;

static void fail(const char* text) {
    if (ERR) return;
    ERR = 1;
    std::snprintf(MSG, sizeof MSG, "%s", text);
}
static const char* const TOO_LARGE = "the input is too large (more than 2^31 pixels in the padded batch, or too many channels)";

static thread_local cudaStream_t STREAM = 0;
static thread_local int PREV_DEVICE = -1;
template <class F> __global__ void kernel_1d(const F f, const int n) {
    const int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < n) f(i);
}
template <class F> void launch(long long n, const F& f) {
    if (n <= 0 || ERR) return;
    if (n > MAX_THREADS) { fail(TOO_LARGE); return; }
    const int B = 256;
    kernel_1d<F><<<(unsigned)((n + B - 1) / B), B, 0, STREAM>>>(f, (int)n);
}
// the device of the call becomes the current one of this thread, and the previous one is restored by end()
static void begin(int device, void* stream) {
    ERR = 0; PREV_DEVICE = -1; MSG[0] = 0;
    int cur = -1;
    if (cudaGetDevice(&cur) != cudaSuccess) { fail("cudaGetDevice failed"); return; }
    if (cur != device) {
        if (cudaSetDevice(device) != cudaSuccess) { fail("cudaSetDevice failed"); return; }
        PREV_DEVICE = cur;
    }
    STREAM = (cudaStream_t)stream;
    cudaGetLastError();
}
static int end() {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        char t[400];
        std::snprintf(t, sizeof t, "CUDA error: %s", cudaGetErrorString(e));
        fail(t);
    }
    if (PREV_DEVICE >= 0) cudaSetDevice(PREV_DEVICE);
    return ERR;
}

// ---- cuBLAS, bound at run time (soft_crisp_load_blas) to the library that torch has loaded: nothing is linked, and no
// header of cuBLAS is needed. The enumerations are passed as their integer values (CUBLAS_OP_N = 0, CUBLAS_OP_T = 1).
// One handle per thread and device, created on first use.
struct BlasApi {
    int ok = 0;
    int (*create)(void**) = nullptr;
    int (*setStream)(void*, cudaStream_t) = nullptr;
    int (*setWorkspace)(void*, void*, size_t) = nullptr;
    int (*sgemm)(void*, int, int, int, int, int, const float*, const float*, int, long long, const float*, int, long long,
                 const float*, float*, int, long long, int) = nullptr;
    int (*dgemm)(void*, int, int, int, int, int, const double*, const double*, int, long long, const double*, int, long long,
                 const double*, double*, int, long long, int) = nullptr;
};
static BlasApi BLAS;
const int MAX_DEVICES = 64;
static thread_local void* HANDLES[MAX_DEVICES] = {};
static thread_local void* HANDLE = nullptr;

static int blas_load(const char* path) {
    if (BLAS.ok) return 0;
    void* h = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    if (!h) return 1;
    BlasApi a;
    a.create = (int (*)(void**))dlsym(h, "cublasCreate_v2");
    a.setStream = (int (*)(void*, cudaStream_t))dlsym(h, "cublasSetStream_v2");
    a.setWorkspace = (int (*)(void*, void*, size_t))dlsym(h, "cublasSetWorkspace_v2");   // may be missing: then not used
    a.sgemm = (decltype(a.sgemm))dlsym(h, "cublasSgemmStridedBatched");
    a.dgemm = (decltype(a.dgemm))dlsym(h, "cublasDgemmStridedBatched");
    if (!a.create || !a.setStream || !a.sgemm || !a.dgemm) return 2;
    a.ok = 1;
    BLAS = a;
    return 0;
}
static void blas_fail(const char* what, int rc) {
    char t[200];
    std::snprintf(t, sizeof t, "cuBLAS: %s returned status %d", what, rc);
    fail(t);
}
// the handle of this thread for the device, on the stream of the call; the workspace has to be given again after
// every change of the stream (cublasSetStream resets it), so that cuBLAS never allocates one of its own
static void blas_begin(int device, void* ws, long long ws_bytes) {
    if (ERR) return;
    if (!BLAS.ok || device < 0 || device >= MAX_DEVICES) { fail("cuBLAS is not bound"); return; }
    if (!HANDLES[device]) {
        void* h = nullptr;
        const int rc = BLAS.create(&h);
        if (rc || !h) { blas_fail("cublasCreate", rc); return; }
        HANDLES[device] = h;
    }
    HANDLE = HANDLES[device];
    int rc = BLAS.setStream(HANDLE, STREAM);
    if (rc) { blas_fail("cublasSetStream", rc); return; }
    if (ws && ws_bytes > 0 && BLAS.setWorkspace) rc = BLAS.setWorkspace(HANDLE, ws, (size_t)ws_bytes);
    if (rc) blas_fail("cublasSetWorkspace", rc);
}
inline int gemm_call(int ta, int tb, int m, int n, int k, float alpha, const float* A, int lda, long long sA, const float* B,
                     int ldb, long long sB, float beta, float* C, int ldc, long long sC, int batch) {
    return BLAS.sgemm(HANDLE, ta, tb, m, n, k, &alpha, A, lda, sA, B, ldb, sB, &beta, C, ldc, sC, batch);
}
inline int gemm_call(int ta, int tb, int m, int n, int k, double alpha, const double* A, int lda, long long sA, const double* B,
                     int ldb, long long sB, double beta, double* C, int ldc, long long sC, int batch) {
    return BLAS.dgemm(HANDLE, ta, tb, m, n, k, &alpha, A, lda, sA, B, ldb, sB, &beta, C, ldc, sC, batch);
}

// C_i = op(A_i) op(B_i) + beta C_i for i < batch, the matrices of a batch `s*` elements apart, column-major (BLAS).
// op(A) is m x k, op(B) is k x n; ta / tb = 1: the transpose of the stored matrix. The batch is split into as many
// calls of cuBLAS as it takes to keep every operand of a call within MAX_GEMM elements
template <class R> void gemm(int ta, int tb, int m, int n, int k, const R* A, int lda, long long sA, const R* B, int ldb,
                             long long sB, R beta, R* C, int ldc, long long sC, long long batch) {
    const long long eA = (long long)lda * (ta ? m : k), eB = (long long)ldb * (tb ? k : n), eC = (long long)ldc * n;
    const long long per = std::max(std::max(std::max(sA, eA), std::max(sB, eB)), std::max(sC, eC));   // of one batch entry
    if (per > MAX_GEMM) { fail(TOO_LARGE); return; }
    const long long chunk = MAX_GEMM / per;
    for (long long b = 0; b < batch && !ERR; b += chunk) {
        const int rc = gemm_call(ta, tb, m, n, k, R(1), A + b * sA, lda, sA, B + b * sB, ldb, sB, beta, C + b * sC, ldc, sC,
                                 (int)std::min(chunk, batch - b));
        if (rc) blas_fail("gemmStridedBatched", rc);
    }
}

// ---------------------------------------------------------------- arguments (mirrored by ctypes in _soft_cuda.py)
struct Params {
    int B, C, H, W, S;
    int nlev, f[8];        // reduction factor of every level, coarse to fine (the last one is 1)
    int nk, nref[8];       // level 0: nk soft k-means steps; refinement steps of every level
    int normalize, nb;     // nb: neighbor term 0 none, 1 linear, 2 log
    int detach, li0;       // li0: first level that carries gradients
    int tape;              // keep what the backward pass needs
    int want_x, want_tau;
    int device;
    int gemm;              // the GEMM path
    double wm, wref, beta; // (m / S)^2, (m_ref / S)^2
    // filled by soft_crisp_plan
    long long ws_size, bws_size, tau_off, tau_len;   // in elements
    long long xf_size, sc_size, gxf_size, gxc_size;  // GEMM path: the buffers that are allocated (and freed) apart
    int gh, gw, hp, wp;
};

struct Bufs {   // the memory of a call (mirrored by ctypes); what a call does not use is null
    const void *x, *tau;
    void *ws, *xf, *sc, *q, *feats, *centers;   // forward: workspace (the tape), xf and sc (GEMM path), outputs
    const void *gq, *gf, *gc;                   // backward: gradients of the outputs
    void *bws, *gxf, *gxc, *gx;                 // backward: workspace, gxf / gxc (GEMM path), gradient of x
    void *stream, *blas_ws;                     // the CUDA stream of torch; a workspace for cuBLAS
    long long blas_ws_bytes;
    int phase;                                  // GEMM path, backward: 1, 2, 3 (see gbackward)
};

struct Lv {   // a level
    int B, C, gh, gw, s, f, S, h, w, H, W;   // h = gh s, w = gw s: the padded image reduced by f. H, W: the image
    int hx, wx;                              // rows and columns of X that exist (reads outside give 0)
    int pad;
};
DV int clampi(int v, int lo, int hi) { return v < lo ? lo : v > hi ? hi : v; }
// fraction of the f x f pixels of (y, x) that lie inside the image
template <class R> DV R wv(const Lv& L, int y, int x) {
    if (!L.pad) return R(1);
    return R(clampi(L.H - y * L.f, 0, L.f) * clampi(L.W - x * L.f, 0, L.f)) / R(L.f * L.f);
}
// position of row (column) y relative to the center of the cell row (column) ky, in pixels of the image
template <class R> DV R rel(const Lv& L, int y, int ky) { return R((2 * (y - ky * L.s) + 1) * L.f - L.S) * R(0.5); }
template <class R> DV R xread(const R* X, const Lv& L, int b, int ch, int y, int x) {
    return (y < L.hx && x < L.wx) ? X[(((size_t)b * L.C + ch) * L.hx + y) * L.wx + x] : R(0);
}
// n[j] += sum over the pixel and its 4 neighbors of Q for the cluster that is candidate j of (y, x); Q has the
// resolution of the level divided by r. A neighbor in the next cell holds the same cluster under a shifted index
template <class R> DV void nsum9(const R* Q, int r, const Lv& L, int b, int y, int x, R* n) {
    const int cy = y / L.s, cx = x / L.s, yy = y - cy * L.s, xx = x - cx * L.s;
    const int hq = r == 1 ? L.h : L.h / r, wq = r == 1 ? L.w : L.w / r;
    const size_t plane = (size_t)hq * wq;
    const R* base = Q + (size_t)b * 9 * plane;
    for (int t = 0; t < 5; t++) {
        const int y2 = y + (t == 1 ? -1 : t == 2 ? 1 : 0), x2 = x + (t == 3 ? -1 : t == 4 ? 1 : 0);
        if (y2 < 0 || y2 >= L.h || x2 < 0 || x2 >= L.w) continue;
        const int dy = t == 1 && yy == 0 ? -1 : t == 2 && yy == L.s - 1 ? 1 : 0;   // the neighbor's cell
        const int dx = t == 3 && xx == 0 ? -1 : t == 4 && xx == L.s - 1 ? 1 : 0;
        const size_t o = r == 1 ? (size_t)y2 * wq + x2 : (size_t)(y2 / r) * wq + x2 / r;
        for (int jy = 0; jy < 3; jy++) {
            const int jy2 = jy - dy;
            if (jy2 < 0 || jy2 > 2) continue;
            for (int jx = 0; jx < 3; jx++) {
                const int jx2 = jx - dx;
                if (jx2 < 0 || jx2 > 2) continue;
                n[jy * 3 + jx] += base[(jy2 * 3 + jx2) * plane + o];
            }
        }
    }
}
// offsets of the 9 candidate clusters of cell (cy, cx) in a (gh, gw) plane, -1 outside
DV void candidates(const Lv& L, int cy, int cx, int* ko) {
    for (int j = 0; j < 9; j++) {
        const int ky = cy + j / 3 - 1, kx = cx + j % 3 - 1;
        ko[j] = (ky < 0 || ky >= L.gh || kx < 0 || kx >= L.gw) ? -1 : ky * L.gw + kx;
    }
}

// smallest number of channels per kernel instance such that `per` * ceil(C / cpt) instances fit in one launch
static int chunking(long long per, int C) {
    int cpt = 1;
    while (cpt < C && per * ((C + cpt - 1) / cpt) > MAX_THREADS) cpt++;
    return cpt;
}

// ---------------------------------------------------------------- forward kernels
template <class R> struct PoolK {   // per pixel of a level: block means over the pixels inside the image
    const R* x; R* XP; R* NRM; Lv L; int normalize;
    DM void operator()(int i) const {
        const int hw = L.h * L.w, b = i / hw, p = i - b * hw, y = p / L.w, xx = p - y * L.w;
        const int y0 = y * L.f, x0 = xx * L.f, ny = clampi(L.H - y0, 0, L.f), nx = clampi(L.W - x0, 0, L.f);
        const R inv = ny * nx > 0 ? R(1) / R(ny * nx) : R(0);
        R ss = 0;
        for (int ch = 0; ch < L.C; ch++) {
            const R* src = x + (((size_t)b * L.C + ch) * L.H + y0) * L.W + x0;
            R a = 0;
            for (int u = 0; u < ny; u++) for (int v = 0; v < nx; v++) a += src[(size_t)u * L.W + v];
            a *= inv;
            XP[((size_t)b * L.C + ch) * hw + p] = a;
            ss += a * a;
        }
        if (normalize) {
            const R n = std::sqrt(ss), d = n > R(1e-12) ? n : R(1e-12);
            for (int ch = 0; ch < L.C; ch++) XP[((size_t)b * L.C + ch) * hw + p] /= d;
            if (NRM) NRM[i] = n;
        }
    }
};

template <class R> struct AssignK {   // per pixel: q = softmax(-distance / tau + neighbor term) over 9 clusters
    const R* X; const R* ST; const R* QP; int rp; R* Q; const R* tau; R wgt, beta; int nb; Lv L;
    DM void operator()(int i) const {
        const int hw = L.h * L.w, b = i / hw, p = i - b * hw, y = p / L.w, x = p - y * L.w;
        const int cy = y / L.s, cx = x / L.s, K = L.gh * L.gw, C = L.C;
        const R* st = ST + (size_t)b * (C + 4) * K;
        const R it = R(1) / *tau;
        int ko[9]; R l[9];
        candidates(L, cy, cx, ko);
        for (int j = 0; j < 9; j++) {
            l[j] = 0;
            if (ko[j] < 0) continue;
            const R dy = rel<R>(L, y, cy + j / 3 - 1) - st[(size_t)C * K + ko[j]];
            const R dx = rel<R>(L, x, cx + j % 3 - 1) - st[(size_t)(C + 1) * K + ko[j]];
            l[j] = wgt * (dy * dy + dx * dx);
        }
        for (int ch = 0; ch < C; ch++) {
            const R xv = xread(X, L, b, ch, y, x);
            const R* F = st + (size_t)ch * K;
            for (int j = 0; j < 9; j++) if (ko[j] >= 0) { const R t = xv - F[ko[j]]; l[j] += t * t; }
        }
        if (QP) {
            R n[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
            nsum9(QP, rp, L, b, y, x, n);
            for (int j = 0; j < 9; j++) l[j] = -l[j] * it + (nb == 1 ? beta * R(0.2) * n[j] : beta * std::log(n[j] + R(1e-8)));
        } else {
            for (int j = 0; j < 9; j++) l[j] = -l[j] * it;
        }
        R mx = l[4];
        for (int j = 0; j < 9; j++) if (ko[j] >= 0 && l[j] > mx) mx = l[j];
        R sum = 0;
        for (int j = 0; j < 9; j++) { l[j] = ko[j] >= 0 ? std::exp(l[j] - mx) : R(0); sum += l[j]; }
        const R is = R(1) / sum;
        R* q = Q + (size_t)b * 9 * hw + p;
        for (int j = 0; j < 9; j++) q[(size_t)j * hw] = l[j] * is;
    }
};

// per cluster, channel c of [features, position (2), 1] and cell j of its 3 x 3 cells: sum over the pixels of the
// cell of (weight) q * channel (FinK / ClAdjK add the 9 cells). Q is read with the factor r (the upsampled
// assignment); Q = null: q is 1 for the cluster's own cell and 0 elsewhere
template <class R> struct TotK {
    const R* Q; int r; const R* X; R* TOT; Lv L; int useW;
    DM void operator()(int i) const {
        // the channel varies fastest: the instances of a warp read the same q and neighboring planes of X
        const int C = L.C, C3 = C + 3, K = L.gh * L.gw, c = i % C3, jk = i / C3, j = jk % 9, bk = jk / 9, k = bk % K, b = bk / K;
        const int ky = k / L.gw, kx = k - ky * L.gw, cy = ky - (j / 3 - 1), cx = kx - (j % 3 - 1);
        R acc = 0;
        if (cy >= 0 && cy < L.gh && cx >= 0 && cx < L.gw && (Q || j == 4)) {
            const int hq = r == 1 ? L.h : L.h / r, wq = r == 1 ? L.w : L.w / r, x0 = cx * L.s;
            const R* qj = Q ? Q + ((size_t)b * 9 + j) * hq * wq : nullptr;
            const R* xc = c < C ? X + ((size_t)b * C + c) * L.hx * L.wx : nullptr;
            const int nx = c < C ? (L.wx - x0 < L.s ? (L.wx - x0 < 0 ? 0 : L.wx - x0) : L.s) : L.s;   // columns of X that exist
            for (int yy = 0; yy < L.s; yy++) {
                const int y = cy * L.s + yy;
                if (c < C && y >= L.hx) break;
                const R* qr = Q ? qj + (size_t)(r == 1 ? y : y / r) * wq : nullptr;
                const R* xr = c < C ? xc + (size_t)y * L.wx + x0 : nullptr;
                const R ry = rel<R>(L, y, ky);
                for (int xx = 0; xx < nx; xx++) {
                    const int x = x0 + xx;
                    R v = Q ? qr[r == 1 ? x : x / r] : R(1);
                    if (useW && L.pad) v *= wv<R>(L, y, x);
                    acc += v * (c < C ? xr[xx] : c == C ? ry : c == C + 1 ? rel<R>(L, x, kx) : R(1));
                }
            }
        }
        TOT[(((size_t)b * C3 + c) * 9 + j) * K + k] = acc;
    }
};
template <class R> DV R sum9(const R* t, size_t K) {
    return t[0] + t[K] + t[2 * K] + t[3 * K] + t[4 * K] + t[5 * K] + t[6 * K] + t[7 * K] + t[8 * K];
}

template <class R> struct FinK {   // per cluster: the new state from the sums; without mass it keeps the old one
    const R* TOT; const R* STo; R* STn; int C, K, normalize;
    DM void operator()(int i) const {
        const int b = i / K, k = i - b * K;
        const R* t = TOT + (size_t)b * (C + 3) * 9 * K + k;
        const R* so = STo ? STo + (size_t)b * (C + 4) * K + k : nullptr;
        R* sn = STn + (size_t)b * (C + 4) * K + k;
        const R mass = sum9(t + (size_t)(C + 2) * 9 * K, K);
        sn[(size_t)(C + 2) * K] = mass;
        sn[(size_t)(C + 3) * K] = 1;
        if (so && mass < R(1e-6)) {
            for (int ch = 0; ch < C + 2; ch++) sn[(size_t)ch * K] = so[(size_t)ch * K];
            return;
        }
        const R id = R(1) / (mass > R(1e-8) ? mass : R(1e-8));
        R ss = 0;
        for (int ch = 0; ch < C; ch++) { const R u = sum9(t + (size_t)ch * 9 * K, K) * id; sn[(size_t)ch * K] = u; ss += u * u; }
        if (normalize) {
            const R n = std::sqrt(ss), d = n > R(1e-12) ? n : R(1e-12);
            for (int ch = 0; ch < C; ch++) sn[(size_t)ch * K] /= d;
            sn[(size_t)(C + 3) * K] = n;
        }
        sn[(size_t)C * K] = sum9(t + (size_t)C * 9 * K, K) * id;
        sn[(size_t)(C + 1) * K] = sum9(t + (size_t)(C + 1) * 9 * K, K) * id;
    }
};

template <class R> struct OutK {   // per cluster: features and centers (absolute, in pixels) of the last state
    const R* ST; R* feats; R* centers; int C, K, gw, S;
    DM void operator()(int i) const {
        const int b = i / K, k = i - b * K, ky = k / gw, kx = k - ky * gw;
        const R* s = ST + (size_t)b * (C + 4) * K + k;
        for (int ch = 0; ch < C; ch++) feats[((size_t)b * C + ch) * K + k] = s[(size_t)ch * K];
        centers[((size_t)b * 2) * K + k] = s[(size_t)C * K] + R(ky * S) + R(S - 1) * R(0.5);
        centers[((size_t)b * 2 + 1) * K + k] = s[(size_t)(C + 1) * K] + R(kx * S) + R(S - 1) * R(0.5);
    }
};

// ---------------------------------------------------------------- backward kernels
template <class R> struct InitGSK {   // adjoint of the last state from the gradients of the outputs
    const R* gf; const R* gc; R* GS; int C, K;
    DM void operator()(int i) const {
        const int b = i / K, k = i - b * K;
        R* g = GS + (size_t)b * (C + 2) * K + k;
        for (int ch = 0; ch < C; ch++) g[(size_t)ch * K] = gf ? gf[((size_t)b * C + ch) * K + k] : R(0);
        for (int d = 0; d < 2; d++) g[(size_t)(C + d) * K] = gc ? gc[((size_t)b * 2 + d) * K + k] : R(0);
    }
};

// per cluster. GS holds what reached the state ST through the "keeps the old one" branch of the next update;
// A (if given) holds the sums of the adjoint of the logits of the step that read ST. Their total is the adjoint
// of ST; it is turned into the adjoint G of the sums that made ST, or left in GS for the older state
template <class R> struct ClAdjK {
    R* GS; const R* A; const R* ST; R* G; const R* tau; R wgtA; int has_old, normalize, C, K;
    DM void operator()(int i) const {
        const int b = i / K, k = i - b * K;
        R* gs = GS + (size_t)b * (C + 2) * K + k;
        const R* a = A ? A + (size_t)b * (C + 3) * 9 * K + k : nullptr;
        const R* st = ST + (size_t)b * (C + 4) * K + k;
        R* g = G + (size_t)b * (C + 3) * K + k;
        const R it2 = R(2) / *tau, M = a ? sum9(a + (size_t)(C + 2) * 9 * K, K) : R(0);
        const R mass = st[(size_t)(C + 2) * K], nrm = st[(size_t)(C + 3) * K];
        const R Cy = st[(size_t)C * K], Cx = st[(size_t)(C + 1) * K];
        R dot = 0;
        for (int ch = 0; ch < C; ch++) {
            R v = gs[(size_t)ch * K];
            const R F = st[(size_t)ch * K];
            if (a) v += it2 * (sum9(a + (size_t)ch * 9 * K, K) - M * F);
            gs[(size_t)ch * K] = v;
            dot += v * F;
        }
        R gy = gs[(size_t)C * K], gx = gs[(size_t)(C + 1) * K];
        if (a) gy += it2 * wgtA * (sum9(a + (size_t)C * 9 * K, K) - M * Cy), gx += it2 * wgtA * (sum9(a + (size_t)(C + 1) * 9 * K, K) - M * Cx);
        if (has_old && mass < R(1e-6)) {
            gs[(size_t)C * K] = gy, gs[(size_t)(C + 1) * K] = gx;
            for (int ch = 0; ch < C + 3; ch++) g[(size_t)ch * K] = 0;
            return;
        }
        const R id = R(1) / (mass > R(1e-8) ? mass : R(1e-8));
        R gm = gy * Cy + gx * Cx;
        for (int ch = 0; ch < C; ch++) {
            const R v = gs[(size_t)ch * K], F = st[(size_t)ch * K];
            R gu = v, u = F;
            if (normalize) {
                if (nrm >= R(1e-12)) gu = (v - F * dot) / nrm, u = F * nrm;
                else gu = v * R(1e12), u = F * R(1e-12);
            }
            g[(size_t)ch * K] = gu * id;
            gm += gu * u;
            gs[(size_t)ch * K] = 0;
        }
        g[(size_t)C * K] = gy * id, g[(size_t)(C + 1) * K] = gx * id;
        g[(size_t)(C + 2) * K] = mass >= R(1e-8) ? -gm * id : R(0);
        gs[(size_t)C * K] = 0, gs[(size_t)(C + 1) * K] = 0;
    }
};

// per pixel of a step, in reverse. The adjoint of q is collected from everything that read q:
//   GO     the gradient of the output (last step)
//   GNs    the neighbor term of the next step (at the resolution of this level times r2)
//   GUP    the sums of the next level, which read q upsampled by r2 (with that level's features Xf)
//   G      the sums of this step
// then through the softmax (GL: adjoint of the logits, read by TotK for the clusters), to the features (GX),
// to the neighbor term of this step (GN) and to tau (TB)
template <class R> struct PixK {
    const R* Q; const R* X; const R* STo; const R* G; const R* QP; int rp;
    const R* GO; const R* GNs; const R* GUP; const R* Xf; Lv Lf; int r2;
    R* GL; R* GN; R* GX; R* TB; const R* tau; R wgt, beta; int nb, first; Lv L;
    DM void operator()(int i) const {
        const int hw = L.h * L.w, b = i / hw, p = i - b * hw, y = p / L.w, x = p - y * L.w;
        const int cy = y / L.s, cx = x / L.s, K = L.gh * L.gw, C = L.C;
        int ko[9]; R q[9], gq[9];
        candidates(L, cy, cx, ko);
        const size_t o9 = (size_t)b * 9 * hw + p;
        for (int j = 0; j < 9; j++) {
            q[j] = Q[o9 + (size_t)j * hw];
            gq[j] = GO ? GO[o9 + (size_t)j * hw] : R(0);
        }
        if (GNs || GUP) {
            const R* gu = GUP ? GUP + (size_t)b * (C + 3) * K : nullptr;
            for (int y2 = y * r2; y2 < (y + 1) * r2; y2++) for (int x2 = x * r2; x2 < (x + 1) * r2; x2++) {
                if (GNs) nsum9(GNs, 1, Lf, b, y2, x2, gq);
                if (!gu) continue;
                const R w2 = wv<R>(Lf, y2, x2);
                if (w2 == R(0)) continue;
                for (int j = 0; j < 9; j++) if (ko[j] >= 0)
                    gq[j] += w2 * (gu[(size_t)(C + 2) * K + ko[j]] + gu[(size_t)C * K + ko[j]] * rel<R>(Lf, y2, cy + j / 3 - 1)
                                   + gu[(size_t)(C + 1) * K + ko[j]] * rel<R>(Lf, x2, cx + j % 3 - 1));
                for (int ch = 0; ch < C; ch++) {
                    const R xv = w2 * xread(Xf, Lf, b, ch, y2, x2);
                    for (int j = 0; j < 9; j++) if (ko[j] >= 0) gq[j] += xv * gu[(size_t)ch * K + ko[j]];
                }
            }
        }
        const R* g = G + (size_t)b * (C + 3) * K;
        const R* st = STo + (size_t)b * (C + 4) * K;
        const R w1 = wv<R>(L, y, x), it = R(1) / *tau;
        R d[9];
        for (int j = 0; j < 9; j++) {
            d[j] = 0;
            if (ko[j] < 0) continue;
            const R ry = rel<R>(L, y, cy + j / 3 - 1), rx = rel<R>(L, x, cx + j % 3 - 1);
            gq[j] += w1 * (g[(size_t)(C + 2) * K + ko[j]] + g[(size_t)C * K + ko[j]] * ry + g[(size_t)(C + 1) * K + ko[j]] * rx);
            const R dy = ry - st[(size_t)C * K + ko[j]], dx = rx - st[(size_t)(C + 1) * K + ko[j]];
            d[j] = wgt * (dy * dy + dx * dx);
        }
        for (int ch = 0; ch < C; ch++) {
            const R xv = w1 * xread(X, L, b, ch, y, x);
            for (int j = 0; j < 9; j++) if (ko[j] >= 0) gq[j] += xv * g[(size_t)ch * K + ko[j]];
        }
        R s = 0;
        for (int j = 0; j < 9; j++) s += q[j] * gq[j];
        R gl[9];
        for (int j = 0; j < 9; j++) {
            gl[j] = ko[j] >= 0 ? q[j] * (gq[j] - s) : R(0);
            GL[o9 + (size_t)j * hw] = gl[j];
        }
        for (int ch = 0; ch < C; ch++) {
            const R xv = xread(X, L, b, ch, y, x);
            R a = 0;
            for (int j = 0; j < 9; j++) if (ko[j] >= 0) {
                const R t = xv - st[(size_t)ch * K + ko[j]];
                a += w1 * q[j] * g[(size_t)ch * K + ko[j]] - R(2) * it * gl[j] * t;
                d[j] += t * t;
            }
            R* gx = GX + ((size_t)b * C + ch) * hw + p;
            *gx = first ? a : *gx + a;
        }
        if (GN) {
            R n[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
            if (nb == 2) nsum9(QP, rp, L, b, y, x, n);
            for (int j = 0; j < 9; j++)
                GN[o9 + (size_t)j * hw] = nb == 1 ? gl[j] * beta * R(0.2) : gl[j] * beta / (n[j] + R(1e-8));
        }
        if (TB) {
            R t = 0;
            for (int j = 0; j < 9; j++) t += gl[j] * d[j];
            t *= it * it;
            TB[i] = first ? t : TB[i] + t;
        }
    }
};

// per pixel: the features' share of the adjoint G of sums that read q upsampled by r (Q = null: the cell itself)
template <class R> struct UpXK {
    const R* Q; int r; const R* G; R* GX; Lv L;
    DM void operator()(int i) const {
        const int hw = L.h * L.w, b = i / hw, p = i - b * hw, y = p / L.w, x = p - y * L.w;
        const int K = L.gh * L.gw, C = L.C, hq = L.h / r, wq = L.w / r;
        const R w1 = wv<R>(L, y, x);
        if (w1 == R(0)) return;
        int ko[9]; R q[9];
        candidates(L, y / L.s, x / L.s, ko);
        for (int j = 0; j < 9; j++)
            q[j] = Q ? Q[((size_t)b * 9 + j) * hq * wq + (size_t)(y / r) * wq + x / r] : (j == 4 ? R(1) : R(0));
        const R* g = G + (size_t)b * (C + 3) * K;
        for (int ch = 0; ch < C; ch++) {
            R a = 0;
            for (int j = 0; j < 9; j++) if (ko[j] >= 0) a += q[j] * g[(size_t)ch * K + ko[j]];
            GX[((size_t)b * C + ch) * hw + p] += w1 * a;
        }
    }
};

template <class R> struct UnNormK {   // per pixel of a level: adjoint of the unit vector -> of the block mean
    const R* XP; const R* NRM; R* GX; Lv L;
    DM void operator()(int i) const {
        const int hw = L.h * L.w, b = i / hw, p = i - b * hw;
        const R n = NRM[i];
        R dot = 0;
        for (int ch = 0; ch < L.C; ch++) dot += XP[((size_t)b * L.C + ch) * hw + p] * GX[((size_t)b * L.C + ch) * hw + p];
        for (int ch = 0; ch < L.C; ch++) {
            R* g = GX + ((size_t)b * L.C + ch) * hw + p;
            *g = n >= R(1e-12) ? (*g - XP[((size_t)b * L.C + ch) * hw + p] * dot) / n : *g * R(1e12);
        }
    }
};

// per element of x (per pixel and group of cpt channels when B C H W is too large for one launch): the adjoints of
// the block means of all levels
template <class R> struct CombineK {
    const R* GX[8]; Lv L[8]; int l0, nlev; R* gx; int C, H, W, cpt, nch;
    DM void operator()(int i) const {
        const int hw = H * W, t = i / hw, p = i - t * hw, y = p / W, x = p - y * W, b = t / nch, c0 = (t - b * nch) * cpt;
        const int c1 = c0 + cpt < C ? c0 + cpt : C;
        for (int c = c0; c < c1; c++) {
            const size_t bc = (size_t)b * C + c;
            R a = 0;
            for (int l = l0; l < nlev; l++) {
                const int f = L[l].f, yy = y / f, xx = x / f;
                const int n = clampi(H - yy * f, 0, f) * clampi(W - xx * f, 0, f);
                a += GX[l][(bc * L[l].h + yy) * L[l].w + xx] / R(n);
            }
            gx[bc * hw + p] = a;
        }
    }
};

// ---------------------------------------------------------------- the plan: levels, steps, buffers
enum { INIT = 0, STEP = 1, UP = 2 };
struct Op { int type, lev, prior, step, qsrc; double wgt; };   // qsrc: the step whose q this one reads (-1: none)

struct Plan {
    int nlev = 0, gh = 0, gw = 0, K = 0, M = 0, ok = 1, too_large = 0;
    Lv L[8]; int ownx[8], nsteps[8], nslots[8];
    std::vector<Op> ops;
    long long stsz = 0, st = 0, tot = 0, xo[8], nrm[8], qo[8], ws_size = 0;
    long long b_tau[8], b_gs = 0, b_g = 0, b_gup = 0, b_a = 0, b_gx[8], b_gl[8], b_gn[8][2], bws_size = 0, tau_off = 0, tau_len = 0;
    int need_gn = 0;
    // GEMM path (st, stsz, qo, nslots, b_tau, b_gs, b_g, b_gup, b_gn as above, in its own layouts)
    long long g_vt = 0, g_r = 0, g_s1 = 0, g_xc[8], g_nrm[8], gb_w = 0, gb_qg = 0, g_gx[8], xf_size = 0, sc_size = 0, gxf_size = 0, gxc_size = 0;
    int xc_in_ws = 0;
    // XC of a level: with a tape, the finest level is xf and the others are in ws; without, every level is in xf in its turn
    template <class R> R* xc(R* ws, R* xf, int l) const { return xc_in_ws && l < nlev - 1 ? ws + g_xc[l] : xf; }

    explicit Plan(const Params& P) {
        nlev = P.nlev;
        if (nlev < 1 || nlev > 8 || P.S < 1 || P.B < 1 || P.C < 1 || P.H < 1 || P.W < 1 || P.f[nlev - 1] != 1) { ok = 0; return; }
        gh = (int)(((long long)P.H + P.S - 1) / P.S), gw = (int)(((long long)P.W + P.S - 1) / P.S);
        // the pixels of the padded batch are the instances of the kernels over the pixels (and all the 32 bit counts
        // of cells and pixels in the kernels follow from this bound)
        if ((long long)P.B * gh * gw * P.S * P.S > MAX_THREADS) { ok = 0, too_large = 1; return; }
        K = gh * gw;
        const int pad = gh * P.S != P.H || gw * P.S != P.W;
        for (int l = 0; l < nlev; l++) {
            const int f = P.f[l];
            if (f < 1 || P.S % f || (l && P.f[l - 1] % f)) { ok = 0; return; }
            Lv& v = L[l];
            v.B = P.B, v.C = P.C, v.gh = gh, v.gw = gw, v.s = P.S / f, v.f = f, v.S = P.S, v.h = gh * v.s, v.w = gw * v.s;
            v.H = P.H, v.W = P.W, v.pad = pad;
            ownx[l] = f > 1 || P.normalize;
            v.hx = ownx[l] ? v.h : P.H, v.wx = ownx[l] ? v.w : P.W;
            nsteps[l] = P.nref[l] + (l == 0 ? P.nk : 0);
            if (l && nsteps[l] < 1) { ok = 0; return; }
        }
        if (P.nk < 1) { ok = 0; return; }
        int last = -1;
        for (int l = 0; l < nlev; l++) {
            ops.push_back(Op{l ? UP : INIT, l, 0, -1, last, 0.});
            for (int i = 0; i < nsteps[l]; i++) {
                const int km = l == 0 && i < P.nk;
                ops.push_back(Op{STEP, l, !km && P.nb != 0, i, last, km ? P.wm : P.wref});
                last = (int)ops.size() - 1;
            }
        }
        M = (int)ops.size();
        need_gn = P.nb != 0 && !P.detach;
        if (P.gemm) { gemm_layout(P); return; }
        // forward workspace
        long long o = 0;
        stsz = (long long)P.B * (P.C + 4) * K;
        st = o, o += stsz * M;
        tot = o, o += (long long)P.B * (P.C + 3) * 9 * K;
        for (int l = 0; l < nlev; l++) {
            const long long n = (long long)P.B * L[l].h * L[l].w;
            xo[l] = o; if (ownx[l]) o += n * P.C;
            nrm[l] = o; if (ownx[l] && P.normalize && P.tape) o += n;
            const int own = nsteps[l] - (l == nlev - 1 ? 1 : 0);   // the last q is the output
            nslots[l] = P.tape ? own : std::min(own, 2);
            qo[l] = o, o += n * 9 * nslots[l];
        }
        ws_size = std::max<long long>(o, 1);
        // backward workspace
        o = 0;
        tau_off = 0;
        for (int l = P.li0; l < nlev; l++) { b_tau[l] = o; if (P.want_tau) o += (long long)P.B * L[l].h * L[l].w; }
        tau_len = o;
        b_gs = o, o += (long long)P.B * (P.C + 2) * K;
        b_g = o, o += (long long)P.B * (P.C + 3) * K;
        b_gup = o, o += (long long)P.B * (P.C + 3) * K;
        b_a = o, o += (long long)P.B * (P.C + 3) * 9 * K;
        for (int l = P.li0; l < nlev; l++) {
            const long long n = (long long)P.B * L[l].h * L[l].w;
            b_gx[l] = o, o += n * P.C;
            b_gl[l] = o, o += n * 9;
            for (int t = 0; t < 2; t++) { b_gn[l][t] = o; if (need_gn) o += n * 9; }
        }
        bws_size = std::max<long long>(o, 1);
    }
    void gemm_layout(const Params& P) {
        const long long BK = (long long)P.B * K, C3 = P.C + 3;
        const int last = nlev - 1;
        const long long nl = BK * L[last].s * L[last].s;   // pixels of the padded image
        // forward: ws (the tape), xf = XC of the finest level, sc = what only the forward pass needs
        g_vt = 0, g_s1 = BK * 9 * C3, sc_size = g_s1 + nl * 9;
        xc_in_ws = P.tape;
        long long o = 0;
        stsz = BK * (P.C + 4);
        st = o, o += stsz * M;
        g_r = o; if (!P.normalize) o += BK * P.C;
        for (int l = 0; l < nlev; l++) {
            const long long n = BK * L[l].s * L[l].s;
            g_xc[l] = o; if (l < last && xc_in_ws) o += n * C3;
            g_nrm[l] = o; if (P.normalize && P.tape) o += n;
            const int own = nsteps[l] - (l == last ? 1 : 0);   // the last q is the output
            nslots[l] = P.tape ? own : std::min(own, 2);
            qo[l] = o, o += n * 9 * nslots[l];
        }
        ws_size = std::max<long long>(o, 1);
        xf_size = nl * C3;
        if (!xc_in_ws) for (int l = 0; l < last; l++) xf_size = std::max(xf_size, BK * L[l].s * L[l].s * C3);
        // backward: bws, gxf = the adjoint of the finest level, gxc = those of the coarser levels
        o = 0;
        tau_off = 0;
        for (int l = P.li0; l < nlev; l++) { b_tau[l] = o; if (P.want_tau) o += BK * L[l].s * L[l].s; }
        tau_len = o;
        b_gs = o, o += BK * (P.C + 2);
        b_g = o, o += BK * C3;
        b_gup = o, o += BK * C3;
        gb_w = o, o += BK * 18 * C3;
        gb_qg = o, o += nl * 18;
        for (int l = P.li0; l < nlev; l++)
            for (int t = 0; t < 2; t++) { b_gn[l][t] = o; if (need_gn) o += BK * L[l].s * L[l].s * 9; }
        bws_size = std::max<long long>(o, 1);
        gxf_size = P.want_x ? nl * P.C : 0;
        o = 0;
        for (int l = 0; l < 8; l++) g_gx[l] = 0;
        for (int l = P.li0; l < last; l++) { g_gx[l] = o; if (P.want_x) o += BK * L[l].s * L[l].s * P.C; }
        gxc_size = o;
    }
    template <class R> R* qptr(const Params& P, R* ws, R* qout, int t) const {
        const Op& op = ops[t];
        if (op.lev == nlev - 1 && op.step == nsteps[op.lev] - 1) return qout;   // (GEMM path: called with null)
        const long long n = (long long)P.B * L[op.lev].h * L[op.lev].w * 9;
        return ws + qo[op.lev] + n * (P.tape ? op.step : op.step % 2);
    }
};

static int plan_error(const Plan& pl) { fail(pl.too_large ? TOO_LARGE : "invalid settings"); return 1; }

template <class R> int forward(const Params& P, const R* x, const R* tau, R* ws, R* qout, R* feats, R* centers) {
    const Plan pl(P);
    if (!pl.ok) return plan_error(pl);
    const int B = P.B, C = P.C, K = pl.K;
    const R* X[8];
    for (int l = 0; l < pl.nlev; l++) {
        const Lv& L = pl.L[l];
        X[l] = x;
        if (!pl.ownx[l]) continue;
        X[l] = ws + pl.xo[l];
        launch((long long)B * L.h * L.w, PoolK<R>{x, ws + pl.xo[l], P.normalize && P.tape ? ws + pl.nrm[l] : nullptr, L, P.normalize});
    }
    R* TOT = ws + pl.tot;
    for (int t = 0; t < pl.M; t++) {
        const Op& op = pl.ops[t];
        const Lv& L = pl.L[op.lev];
        R* STn = ws + pl.st + pl.stsz * t;
        const R* STo = t ? STn - pl.stsz : nullptr;
        const R* qs = op.qsrc >= 0 ? pl.qptr(P, ws, qout, op.qsrc) : nullptr;
        const int rs = op.qsrc >= 0 ? P.f[pl.ops[op.qsrc].lev] / L.f : 1;
        if (op.type == STEP) {
            R* qn = pl.qptr(P, ws, qout, t);
            launch((long long)B * L.h * L.w, AssignK<R>{X[op.lev], STo, op.prior ? qs : nullptr, rs, qn, tau, (R)op.wgt, (R)P.beta, P.nb, L});
            launch((long long)B * K * (C + 3) * 9, TotK<R>{qn, 1, X[op.lev], TOT, L, 1});
        } else {
            launch((long long)B * K * (C + 3) * 9, TotK<R>{qs, rs, X[op.lev], TOT, L, 1});
        }
        launch((long long)B * K, FinK<R>{TOT, STo, STn, C, K, P.normalize});
    }
    launch((long long)B * K, OutK<R>{ws + pl.st + pl.stsz * (pl.M - 1), feats, centers, C, K, pl.gw, P.S});
    return 0;
}

template <class R> int backward(const Params& P, const R* x, const R* tau, R* ws, R* qout, const R* gq, const R* gf,
                                const R* gc, R* bws, R* gx) {
    const Plan pl(P);
    if (!pl.ok) return plan_error(pl);
    if (!P.tape || P.li0 >= pl.nlev) { fail("backward without a tape"); return 1; }
    const int B = P.B, C = P.C, K = pl.K;
    const R* X[8];
    for (int l = 0; l < pl.nlev; l++) X[l] = pl.ownx[l] ? ws + pl.xo[l] : x;
    R *GS = bws + pl.b_gs, *G = bws + pl.b_g, *GUP = bws + pl.b_gup, *A = bws + pl.b_a;
    launch((long long)B * K, InitGSK<R>{gf, gc, GS, C, K});
    // what the step being reversed has to collect from the readers of its q
    const R *eGO = gq, *eGN = nullptr, *eGUP = nullptr, *eXf = nullptr;
    Lv eL = pl.L[pl.nlev - 1];
    int er = 1, haveA = 0, first[8], gslot[8];
    double wgtA = 0;
    for (int l = 0; l < 8; l++) first[l] = 1, gslot[l] = 0;
    for (int t = pl.M - 1; t >= 0; t--) {
        const Op& op = pl.ops[t];
        const int l = op.lev;
        const Lv& L = pl.L[l];
        const R* STt = ws + pl.st + pl.stsz * t;
        const R* qs = op.qsrc >= 0 ? pl.qptr(P, ws, qout, op.qsrc) : nullptr;
        const int rs = op.qsrc >= 0 ? P.f[pl.ops[op.qsrc].lev] / L.f : 1;
        R* GX = bws + pl.b_gx[l];
        launch((long long)B * K, ClAdjK<R>{GS, haveA ? A : nullptr, STt, op.type == UP ? GUP : G, tau, (R)wgtA, t > 0, P.normalize, C, K});
        if (op.type == STEP) {
            R* GL = bws + pl.b_gl[l];
            R* GN = op.prior && pl.need_gn ? bws + pl.b_gn[l][gslot[l]] : nullptr;
            gslot[l] ^= 1;
            launch((long long)B * L.h * L.w, PixK<R>{pl.qptr(P, ws, qout, t), X[l], STt - pl.stsz, G, qs, rs, eGO, eGN, eGUP, eXf, eL, er,
                                                    GL, GN, GX, P.want_tau ? bws + pl.b_tau[l] : nullptr, tau, (R)op.wgt, (R)P.beta,
                                                    P.nb, first[l], L});
            first[l] = 0;
            launch((long long)B * K * (C + 3) * 9, TotK<R>{GL, 1, X[l], A, L, 0});
            haveA = 1, wgtA = op.wgt;
            eGO = nullptr, eGN = GN, eGUP = nullptr, eXf = nullptr, eL = L, er = 1;
        } else {
            launch((long long)B * L.h * L.w, UpXK<R>{qs, rs, op.type == UP ? GUP : G, GX, L});
            haveA = 0;
            if (op.type == UP) {
                if (l == P.li0) break;   // the coarser levels carry no gradient
                eGUP = GUP, eXf = X[l], eL = L, er = P.f[l - 1] / L.f;
            }
        }
    }
    if (P.want_x) {
        CombineK<R> ck;
        for (int l = 0; l < 8; l++) ck.GX[l] = nullptr, ck.L[l] = pl.L[0];
        for (int l = P.li0; l < pl.nlev; l++) {
            const Lv& L = pl.L[l];
            if (P.normalize) launch((long long)B * L.h * L.w, UnNormK<R>{ws + pl.xo[l], ws + pl.nrm[l], bws + pl.b_gx[l], L});
            ck.GX[l] = bws + pl.b_gx[l], ck.L[l] = L;
        }
        ck.l0 = P.li0, ck.nlev = pl.nlev, ck.gx = gx, ck.C = C, ck.H = P.H, ck.W = P.W;
        ck.cpt = chunking((long long)B * P.H * P.W, C), ck.nch = (C + ck.cpt - 1) / ck.cpt;
        launch((long long)B * P.H * P.W * ck.nch, ck);
    }
    return 0;
}

// ================================================================ the GEMM path
// The same computation with the products over the channels as matrix products, one per cell (batch entry bk = b K + k,
// K = gh gw cells = clusters, n = s s pixels of a cell on the level, C3 = C + 3). Everything is in the cell layout:
//   XC_l   (BK, C3, n)     per cell the matrix [x - r; ry; rx; 1] (n x C3, column-major): the block means of the level
//                          (unit length if normalize) minus r, the position relative to the center of the cell, and 1
//   RM     (BK, C)         r: a mean of x in the cell (0 if normalize). Any r gives the same results; with r near
//                          the data the products are sums of small numbers, which keeps float32 accurate
//                          for features that are far from 0, as the difference form of the direct kernels does
//   Q      (BK, 9, n)      the assignment of a step (the last one goes to the output, pixel layout)
//   ST     (BK, C + 4)     a state: [mean features, center (y, x) relative to the cluster's cell, mass, norm]
//   V / T  (BK, 9, C3)     per cell and candidate j: the coefficients of the logits / the sums of the cell
// Forward, per step:   BuildVK (per cell and candidate: V_j = [2 (F_j - r) / tau; 2 w c_j / tau; -(|F_j - r|^2 + w |c_j|^2) / tau])
//                      gemm    logits (n x 9) = XC V        (the terms of the pixel alone are dropped: the softmax ignores them)
//                      SoftKg  (per pixel: neighbor term, softmax)
//                      gemm    T (C3 x 9) = XC^T (weight q) (sums of the features, of the position and of q per cell and candidate)
//                      FinKg   (per cluster: its 9 cells added, the new state; FinNormK with normalize)
// Backward, per step in reverse:
//                      ClAdjAK, ClAdjKg (per cluster: adjoint of the state -> adjoint G of the sums)
//                      BuildWK (per cell and candidate: W = [adjoint of T_j | 2 (F_j - r) / tau])
//                      gemm    GQ (n x 9) = XC W[:, :9]     (what the sums give to the adjoint of q)
//                      PixKg   (per pixel: adjoint of q from all its consumers, softmax -> adjoint GL of the logits)
//                      gemm    GX (n x C) += [weight q | GL] W^T   (rank 18; the term x sum_j GL_j is 0)
//                      gemm    A (C3 x 9) = XC^T GL         (for ClAdjKg of the step before)
// The gradient of tau needs the distances again: they are -tau (log q - neighbor term) up to a constant per pixel,
// which sum_j GL_j = 0 removes.

// instance i of a kernel over the pixels of the cells of a level -> cell, pixel in the cell
struct CP { int bk, b, ky, kx, p, yy, xx, y, x; };
DV CP cellpix(const Lv& L, int i) {
    CP c;
    const int n = L.s * L.s, K = L.gh * L.gw;
    c.bk = i / n, c.p = i - c.bk * n, c.b = c.bk / K;
    const int k = c.bk - c.b * K;
    c.ky = k / L.gw, c.kx = k - c.ky * L.gw, c.yy = c.p / L.s, c.xx = c.p - c.yy * L.s;
    c.y = c.ky * L.s + c.yy, c.x = c.kx * L.s + c.xx;
    return c;
}
// nsum9 for Q in the cell layout (at the resolution of the level divided by r)
template <class R> DV void nsum9c(const R* Q, int r, const Lv& L, int b, int ky, int kx, int yy, int xx, R* n) {
    const int K = L.gh * L.gw, sq = L.s / r, nq = sq * sq;
    for (int t = 0; t < 5; t++) {
        int y2 = yy + (t == 1 ? -1 : t == 2 ? 1 : 0), x2 = xx + (t == 3 ? -1 : t == 4 ? 1 : 0), dy = 0, dx = 0;
        if (y2 < 0) dy = -1, y2 = L.s - 1; else if (y2 >= L.s) dy = 1, y2 = 0;
        if (x2 < 0) dx = -1, x2 = L.s - 1; else if (x2 >= L.s) dx = 1, x2 = 0;
        const int cy2 = ky + dy, cx2 = kx + dx;
        if (cy2 < 0 || cy2 >= L.gh || cx2 < 0 || cx2 >= L.gw) continue;
        const R* base = Q + ((size_t)b * K + cy2 * L.gw + cx2) * 9 * nq + (size_t)(y2 / r) * sq + x2 / r;
        for (int jy = 0; jy < 3; jy++) {
            const int jy2 = jy - dy;
            if (jy2 < 0 || jy2 > 2) continue;
            for (int jx = 0; jx < 3; jx++) {
                const int jx2 = jx - dx;
                if (jx2 < 0 || jx2 > 2) continue;
                n[jy * 3 + jx] += base[(size_t)(jy2 * 3 + jx2) * nq];
            }
        }
    }
}
// block mean of x over the pixels of (y, x) of the level that lie inside the image (0 if there is none)
template <class R> DV R pooled(const R* x, const Lv& L, int b, int ch, int y, int xl) {
    const int y0 = y * L.f, x0 = xl * L.f, ny = clampi(L.H - y0, 0, L.f), nx = clampi(L.W - x0, 0, L.f);
    if (ny == 0 || nx == 0) return R(0);
    const R* src = x + (((size_t)b * L.C + ch) * L.H + y0) * L.W + x0;
    R a = 0;
    for (int u = 0; u < ny; u++) for (int v = 0; v < nx; v++) a += src[(size_t)u * L.W + v];
    return a / R(ny * nx);
}

// ---------------------------------------------------------------- forward kernels of the GEMM path
// per cell and channel: r, the mean of x over (at most) 4 x 4 pixels spread evenly over the cell, those inside the
// image (0 if there is none). r only has to be near the values of the cell, so a few samples do
template <class R> struct CellMeanK {
    const R* x; R* RM; Lv L;
    DM void operator()(int i) const {
        const int C = L.C, K = L.gh * L.gw, c = i % C, bk = i / C, b = bk / K, k = bk - b * K, ky = k / L.gw, kx = k - ky * L.gw;
        const int ns = L.S < 4 ? L.S : 4;
        const R* src = x + ((size_t)b * C + c) * L.H * L.W;
        R a = 0;
        int cnt = 0;
        for (int u = 0; u < ns; u++) {
            const int y = ky * L.S + (2 * u + 1) * L.S / (2 * ns);
            if (y >= L.H) break;
            for (int v = 0; v < ns; v++) {
                const int xx = kx * L.S + (2 * v + 1) * L.S / (2 * ns);
                if (xx >= L.W) break;
                a += src[(size_t)y * L.W + xx], cnt++;
            }
        }
        RM[i] = cnt ? a / R(cnt) : R(0);
    }
};

// per row of a cell and group of cpt channels: XC without normalize
template <class R> struct LayoutK {
    const R* x; const R* RM; R* XC; Lv L; int cpt, nch;
    DM void operator()(int i) const {
        const int n = L.s * L.s, C = L.C, C3 = C + 3, K = L.gh * L.gw, yy = i % L.s, t = i / L.s, c0 = (t % nch) * cpt, bk = t / nch;
        const int b = bk / K, k = bk - b * K, ky = k / L.gw, kx = k - ky * L.gw;
        const int c1 = c0 + cpt < C3 ? c0 + cpt : C3;
        for (int c = c0; c < c1; c++) {
            R* o = XC + ((size_t)bk * C3 + c) * n + yy * L.s;
            if (c < C) {
                const R r = RM[(size_t)bk * C + c];
                if (L.f == 1) {   // the pixels themselves
                    const int y = ky * L.s + yy, x0 = kx * L.s, nx = y < L.H ? clampi(L.W - x0, 0, L.s) : 0;
                    const R* src = x + (((size_t)b * C + c) * L.H + y) * L.W + x0;
                    for (int xx = 0; xx < nx; xx++) o[xx] = src[xx] - r;
                    for (int xx = nx; xx < L.s; xx++) o[xx] = -r;
                } else {
                    for (int xx = 0; xx < L.s; xx++) o[xx] = pooled(x, L, b, c, ky * L.s + yy, kx * L.s + xx) - r;
                }
            } else {
                for (int xx = 0; xx < L.s; xx++) o[xx] = c == C ? rel<R>(L, yy, 0) : c == C + 1 ? rel<R>(L, xx, 0) : R(1);
            }
        }
    }
};

template <class R> struct LayoutNK {   // per pixel of a cell: XC with normalize (r = 0)
    const R* x; R* XC; R* NRM; Lv L;
    DM void operator()(int i) const {
        const int n = L.s * L.s, C = L.C, C3 = C + 3;
        const CP c = cellpix(L, i);
        R* o = XC + (size_t)c.bk * C3 * n + c.p;
        R ss = 0;
        for (int ch = 0; ch < C; ch++) {
            const R a = pooled(x, L, c.b, ch, c.y, c.x);
            o[(size_t)ch * n] = a;
            ss += a * a;
        }
        const R nr = std::sqrt(ss), d = nr > R(1e-12) ? nr : R(1e-12);
        for (int ch = 0; ch < C; ch++) o[(size_t)ch * n] /= d;
        o[(size_t)C * n] = rel<R>(L, c.yy, 0), o[(size_t)(C + 1) * n] = rel<R>(L, c.xx, 0), o[(size_t)(C + 2) * n] = 1;
        if (NRM) NRM[i] = nr;
    }
};

template <class R> struct BuildVK {   // per cell and candidate: the coefficients of the logits
    const R* ST; const R* RM; R* V; const R* tau; R wgt; Lv L;
    DM void operator()(int i) const {
        const int C = L.C, C3 = C + 3, K = L.gh * L.gw, j = i % 9, bk = i / 9, b = bk / K, k = bk - b * K, ky = k / L.gw, kx = k - ky * L.gw;
        const int cy = ky + j / 3 - 1, cx = kx + j % 3 - 1;
        R* v = V + (size_t)i * C3;
        if (cy < 0 || cy >= L.gh || cx < 0 || cx >= L.gw) {
            for (int c = 0; c < C3; c++) v[c] = 0;
            return;
        }
        const R* st = ST + ((size_t)b * K + cy * L.gw + cx) * (C + 4);
        const R* rm = RM ? RM + (size_t)bk * C : nullptr;
        const R it = R(1) / *tau, it2 = R(2) * it;
        R ss = 0;
        for (int c = 0; c < C; c++) {
            const R e = rm ? st[c] - rm[c] : st[c];
            v[c] = it2 * e;
            ss += e * e;
        }
        const R py = st[C] + R((j / 3 - 1) * L.S), px = st[C + 1] + R((j % 3 - 1) * L.S);   // the center, relative to this cell
        v[C] = it2 * wgt * py, v[C + 1] = it2 * wgt * px;
        v[C + 2] = -it * (ss + wgt * (py * py + px * px));
    }
};

// per pixel: the logits of S1 (cell layout) plus the neighbor term -> q, written to Qn (cell layout) and / or to
// qout (pixel layout); with wq, S1 is overwritten by weight q for the sums
template <class R> struct SoftKg {
    R* S1; const R* QP; int rp; R* Qn; R* qout; int wq; R beta; int nb; Lv L;
    DM void operator()(int i) const {
        const CP c = cellpix(L, i);
        const int n = L.s * L.s;
        int ko[9]; R l[9];
        candidates(L, c.ky, c.kx, ko);
        R* s1 = S1 + (size_t)c.bk * 9 * n + c.p;
        for (int j = 0; j < 9; j++) l[j] = s1[(size_t)j * n];
        if (QP) {
            R nn[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
            nsum9c(QP, rp, L, c.b, c.ky, c.kx, c.yy, c.xx, nn);
            for (int j = 0; j < 9; j++) l[j] += nb == 1 ? beta * R(0.2) * nn[j] : beta * std::log(nn[j] + R(1e-8));
        }
        R mx = l[4];
        for (int j = 0; j < 9; j++) if (ko[j] >= 0 && l[j] > mx) mx = l[j];
        R sum = 0;
        for (int j = 0; j < 9; j++) { l[j] = ko[j] >= 0 ? std::exp(l[j] - mx) : R(0); sum += l[j]; }
        const R is = R(1) / sum;
        for (int j = 0; j < 9; j++) l[j] *= is;
        if (Qn) { R* q = Qn + (size_t)c.bk * 9 * n + c.p; for (int j = 0; j < 9; j++) q[(size_t)j * n] = l[j]; }
        if (qout) {
            const size_t hw = (size_t)L.h * L.w;
            R* q = qout + (size_t)c.b * 9 * hw + (size_t)c.y * L.w + c.x;
            for (int j = 0; j < 9; j++) q[(size_t)j * hw] = l[j];
        }
        if (wq) {
            const R w = wv<R>(L, c.y, c.x);
            for (int j = 0; j < 9; j++) s1[(size_t)j * n] = w * l[j];
        }
    }
};

// per pixel: weight * (the assignment Qs of a coarser level, upsampled by r); Qs = null: 1 for the cell itself
template <class R> struct UpQKg {
    const R* Qs; int r; R* OUT; Lv L;
    DM void operator()(int i) const {
        const CP c = cellpix(L, i);
        const int n = L.s * L.s, sq = L.s / r, nq = sq * sq;
        const R w = wv<R>(L, c.y, c.x);
        const R* qs = Qs ? Qs + (size_t)c.bk * 9 * nq + (size_t)(c.yy / r) * sq + c.xx / r : nullptr;
        R* o = OUT + (size_t)c.bk * 9 * n + c.p;
        for (int j = 0; j < 9; j++) o[(size_t)j * n] = qs ? w * qs[(size_t)j * nq] : (j == 4 ? w : R(0));
    }
};

// the cell that holds cluster (ky, kx) as its candidate j (batch entry, -1 outside)
DV int cell_of(const Lv& L, int b, int ky, int kx, int j) {
    const int cy = ky - (j / 3 - 1), cx = kx - (j % 3 - 1);
    return (cy < 0 || cy >= L.gh || cx < 0 || cx >= L.gw) ? -1 : (b * L.gh + cy) * L.gw + cx;
}

// per cluster and group of CS channels: the new state from the sums of its 9 cells (the groups keep the instances
// short: an instance over all channels would read 18 arrays one element after the other). Without mass the cluster
// keeps the old state. The scaling to unit length is FinNormK
const int CS = 16;
template <class R> struct FinKg {
    const R* T; const R* RM; const R* STo; R* STn; Lv L; int nsl;
    DM void operator()(int i) const {
        const int C = L.C, C3 = C + 3, K = L.gh * L.gw, sl = i % nsl, bk = i / nsl, b = bk / K, k = bk - b * K, ky = k / L.gw, kx = k - ky * L.gw;
        int cj[9]; R mj[9];
        R mass = 0, sy = 0, sx = 0;
        for (int j = 0; j < 9; j++) {
            cj[j] = cell_of(L, b, ky, kx, j), mj[j] = 0;
            if (cj[j] < 0) continue;
            const R* t = T + ((size_t)cj[j] * 9 + j) * C3;
            mj[j] = t[C + 2], mass += mj[j];
            sy += t[C] - R((j / 3 - 1) * L.S) * mj[j], sx += t[C + 1] - R((j % 3 - 1) * L.S) * mj[j];   // relative to the cluster's cell
        }
        const R* so = STo ? STo + (size_t)bk * (C + 4) : nullptr;
        R* sn = STn + (size_t)bk * (C + 4);
        const int c0 = sl * CS, c1 = c0 + CS < C ? c0 + CS : C;
        const bool keep = so && mass < R(1e-6);
        const R id = R(1) / (mass > R(1e-8) ? mass : R(1e-8));
        for (int ch = c0; ch < c1; ch++) {
            if (keep) { sn[ch] = so[ch]; continue; }
            R u = 0;
            for (int j = 0; j < 9; j++) if (cj[j] >= 0)
                u += T[((size_t)cj[j] * 9 + j) * C3 + ch] + (RM ? RM[(size_t)cj[j] * C + ch] * mj[j] : R(0));
            sn[ch] = u * id;
        }
        if (sl == 0) {
            sn[C] = keep ? so[C] : sy * id, sn[C + 1] = keep ? so[C + 1] : sx * id;
            sn[C + 2] = mass, sn[C + 3] = 1;
        }
    }
};
template <class R> struct FinNormK {   // per cluster (normalize): the mean scaled to unit length, its norm kept
    R* STn; int C, has_old;
    DM void operator()(int i) const {
        R* sn = STn + (size_t)i * (C + 4);
        if (has_old && sn[C + 2] < R(1e-6)) return;   // kept the old state
        R ss = 0;
        for (int ch = 0; ch < C; ch++) ss += sn[ch] * sn[ch];
        const R nr = std::sqrt(ss), d = nr > R(1e-12) ? nr : R(1e-12);
        for (int ch = 0; ch < C; ch++) sn[ch] /= d;
        sn[C + 3] = nr;
    }
};

template <class R> struct OutKg {   // per cluster and channel: features and centers (absolute, in pixels) of the last state
    const R* ST; R* feats; R* centers; int C, K, gw, S;
    DM void operator()(int i) const {
        const int c = i % (C + 2), bk = i / (C + 2), b = bk / K, k = bk - b * K;
        const R v = ST[(size_t)bk * (C + 4) + c];
        if (c < C) feats[((size_t)b * C + c) * K + k] = v;
        else centers[((size_t)b * 2 + (c - C)) * K + k] = v + R((c == C ? k / gw : k % gw) * S) + R(S - 1) * R(0.5);
    }
};

// ---------------------------------------------------------------- backward kernels of the GEMM path
template <class R> struct InitGSKg {
    const R* gf; const R* gc; R* GS; int C, K;
    DM void operator()(int i) const {
        const int c = i % (C + 2), bk = i / (C + 2), b = bk / K, k = bk - b * K;
        GS[i] = c < C ? (gf ? gf[((size_t)b * C + c) * K + k] : R(0)) : (gc ? gc[((size_t)b * 2 + (c - C)) * K + k] : R(0));
    }
};

// ClAdjK in the layouts of this path, in two kernels. ClAdjAK, per cluster and group of CS channels: A (per cell and
// candidate, the sums of [GL (x - r); GL ry; GL rx; GL]) of the step that read the state ST is added to GS
template <class R> struct ClAdjAK {
    R* GS; const R* A; const R* RM; const R* ST; const R* tau; R wgtA; Lv L; int nsl;
    DM void operator()(int i) const {
        const int C = L.C, C3 = C + 3, K = L.gh * L.gw, sl = i % nsl, bk = i / nsl, b = bk / K, k = bk - b * K, ky = k / L.gw, kx = k - ky * L.gw;
        R* gs = GS + (size_t)bk * (C + 2);
        const R* st = ST + (size_t)bk * (C + 4);
        const R it2 = R(2) / *tau, Cy = st[C], Cx = st[C + 1];
        int cj[9]; R mj[9];
        R ay = 0, ax = 0;
        for (int j = 0; j < 9; j++) {
            cj[j] = cell_of(L, b, ky, kx, j), mj[j] = 0;
            if (cj[j] < 0) continue;
            const R* a = A + ((size_t)cj[j] * 18 + j) * C3;
            mj[j] = a[C + 2];
            ay += a[C] - (R((j / 3 - 1) * L.S) + Cy) * mj[j], ax += a[C + 1] - (R((j % 3 - 1) * L.S) + Cx) * mj[j];
        }
        const int c0 = sl * CS, c1 = c0 + CS < C ? c0 + CS : C;
        for (int ch = c0; ch < c1; ch++) {
            const R F = st[ch];
            R acc = 0;
            for (int j = 0; j < 9; j++) if (cj[j] >= 0)
                acc += A[((size_t)cj[j] * 18 + j) * C3 + ch] + ((RM ? RM[(size_t)cj[j] * C + ch] : R(0)) - F) * mj[j];
            gs[ch] += it2 * acc;
        }
        if (sl == 0) gs[C] += it2 * wgtA * ay, gs[C + 1] += it2 * wgtA * ax;
    }
};
// per cluster: GS, the adjoint of the state ST, is turned into the adjoint G of the sums that made ST, or left in GS
// for the older state
template <class R> struct ClAdjKg {
    R* GS; const R* ST; R* G; int has_old, normalize, C;
    DM void operator()(int i) const {
        const int C3 = C + 3;
        R* gs = GS + (size_t)i * (C + 2);
        const R* st = ST + (size_t)i * (C + 4);
        R* g = G + (size_t)i * C3;
        const R mass = st[C + 2], nrm = st[C + 3], Cy = st[C], Cx = st[C + 1];
        const R gy = gs[C], gx = gs[C + 1];
        if (has_old && mass < R(1e-6)) {
            for (int ch = 0; ch < C3; ch++) g[ch] = 0;
            return;
        }
        R dot = 0;
        if (normalize) for (int ch = 0; ch < C; ch++) dot += gs[ch] * st[ch];
        const R id = R(1) / (mass > R(1e-8) ? mass : R(1e-8));
        R gm = gy * Cy + gx * Cx;
        for (int ch = 0; ch < C; ch++) {
            const R v = gs[ch], F = st[ch];
            R gu = v, u = F;
            if (normalize) {
                if (nrm >= R(1e-12)) gu = (v - F * dot) / nrm, u = F * nrm;
                else gu = v * R(1e12), u = F * R(1e-12);
            }
            g[ch] = gu * id;
            gm += gu * u;
            gs[ch] = 0;
        }
        g[C] = gy * id, g[C + 1] = gx * id;
        g[C + 2] = mass >= R(1e-8) ? -gm * id : R(0);
        gs[C] = 0, gs[C + 1] = 0;
    }
};

// per cell and candidate j: column j of W = the adjoint of the sums T_j of the cell (from the adjoint G of the
// cluster's sums); with STo, column 9 + j = 2 (F_j - r) / tau (rows < C)
template <class R> struct BuildWK {
    const R* G; const R* STo; const R* RM; R* W; const R* tau; Lv L;
    DM void operator()(int i) const {
        const int C = L.C, C3 = C + 3, K = L.gh * L.gw, j = i % 9, bk = i / 9, b = bk / K, k = bk - b * K, ky = k / L.gw, kx = k - ky * L.gw;
        const int cy = ky + j / 3 - 1, cx = kx + j % 3 - 1;
        R* w0 = W + ((size_t)bk * 18 + j) * C3;
        R* w1 = W + ((size_t)bk * 18 + 9 + j) * C3;
        if (cy < 0 || cy >= L.gh || cx < 0 || cx >= L.gw) {
            for (int c = 0; c < C3; c++) w0[c] = 0;
            if (STo) for (int c = 0; c < C; c++) w1[c] = 0;
            return;
        }
        const size_t kj = (size_t)b * K + cy * L.gw + cx;
        const R* g = G + kj * C3;
        const R* st = STo ? STo + kj * (C + 4) : nullptr;
        const R* rm = RM ? RM + (size_t)bk * C : nullptr;
        const R it2 = R(2) / *tau;
        R dot = 0;
        for (int c = 0; c < C; c++) {
            const R gv = g[c];
            w0[c] = gv;
            if (rm) dot += rm[c] * gv;
            if (st) w1[c] = it2 * (rm ? st[c] - rm[c] : st[c]);
        }
        w0[C] = g[C], w0[C + 1] = g[C + 1];
        w0[C + 2] = g[C + 2] - R((j / 3 - 1) * L.S) * g[C] - R((j % 3 - 1) * L.S) * g[C + 1] + dot;
    }
};

// per pixel of a step, in reverse: PixK of this path. The adjoint of q is collected from
//   GO     the gradient of the output (last step; pixel layout)
//   GNs    the neighbor term of the next step (cell layout of the level Lf = this level times r2)
//   GQup   the sums of the next level, which read q upsampled by r2 (the product XC W of that level, before the weight)
//   QG     the sums of this step: columns 0..8 hold the product XC W on entry
// and leaves in QG [weight q | GL] (GL: adjoint of the logits); GN: to the neighbor term of this step; TB: to tau
template <class R> struct PixKg {
    const R* Q; const R* qout; const R* QP; int rp;
    const R* GO; const R* GNs; const R* GQup; Lv Lf; int r2;
    R* QG; R* GN; R* TB; const R* tau; R beta; int nb, prior, first; Lv L;
    DM void operator()(int i) const {
        const CP c = cellpix(L, i);
        const int n = L.s * L.s;
        const size_t hw = (size_t)L.h * L.w, opix = (size_t)c.b * 9 * hw + (size_t)c.y * L.w + c.x;
        int ko[9]; R q[9], gq[9];
        candidates(L, c.ky, c.kx, ko);
        for (int j = 0; j < 9; j++) {
            q[j] = Q ? Q[((size_t)c.bk * 9 + j) * n + c.p] : qout[opix + (size_t)j * hw];
            gq[j] = GO ? GO[opix + (size_t)j * hw] : R(0);
        }
        if (GNs || GQup) {
            const int nf = Lf.s * Lf.s;
            for (int u = 0; u < r2; u++) for (int v = 0; v < r2; v++) {
                const int y2 = c.yy * r2 + u, x2 = c.xx * r2 + v;
                if (GNs) nsum9c(GNs, 1, Lf, c.b, c.ky, c.kx, y2, x2, gq);
                if (!GQup) continue;
                const R w2 = wv<R>(Lf, c.ky * Lf.s + y2, c.kx * Lf.s + x2);
                if (w2 == R(0)) continue;
                const R* gu = GQup + (size_t)c.bk * 9 * nf + (size_t)y2 * Lf.s + x2;
                for (int j = 0; j < 9; j++) if (ko[j] >= 0) gq[j] += w2 * gu[(size_t)j * nf];
            }
        }
        const R w1 = wv<R>(L, c.y, c.x);
        R* qg = QG + (size_t)c.bk * 18 * n + c.p;
        R s = 0;
        for (int j = 0; j < 9; j++) {
            if (ko[j] >= 0) gq[j] += w1 * qg[(size_t)j * n];
            s += q[j] * gq[j];
        }
        R gl[9];
        for (int j = 0; j < 9; j++) {
            gl[j] = ko[j] >= 0 ? q[j] * (gq[j] - s) : R(0);
            qg[(size_t)j * n] = w1 * q[j];
            qg[(size_t)(9 + j) * n] = gl[j];
        }
        R nn[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
        if (prior && (TB || (GN && nb == 2))) nsum9c(QP, rp, L, c.b, c.ky, c.kx, c.yy, c.xx, nn);
        if (GN) {
            R* o = GN + (size_t)c.bk * 9 * n + c.p;
            for (int j = 0; j < 9; j++) o[(size_t)j * n] = nb == 1 ? gl[j] * beta * R(0.2) : gl[j] * beta / (nn[j] + R(1e-8));
        }
        if (TB) {
            // d logit_j / d tau = distance_j / tau^2, and distance_j = -tau (log q_j - neighbor term_j) + (the same for all j)
            R t = 0;
            for (int j = 0; j < 9; j++) if (gl[j] != R(0))
                t += gl[j] * (std::log(q[j]) - (prior ? (nb == 1 ? beta * R(0.2) * nn[j] : beta * std::log(nn[j] + R(1e-8))) : R(0)));
            t = -t / *tau;
            TB[i] = first ? t : TB[i] + t;
        }
    }
};

template <class R> struct UnNormKg {   // per pixel of a cell: adjoint of the unit vector -> of the block mean
    const R* XC; const R* NRM; R* GX; Lv L;
    DM void operator()(int i) const {
        const int n = L.s * L.s, C = L.C, bk = i / n, p = i - bk * n;
        const R* xc = XC + (size_t)bk * (C + 3) * n + p;
        R* gx = GX + (size_t)bk * C * n + p;
        const R nr = NRM[i];
        R dot = 0;
        for (int ch = 0; ch < C; ch++) dot += xc[(size_t)ch * n] * gx[(size_t)ch * n];
        for (int ch = 0; ch < C; ch++) {
            R* g = gx + (size_t)ch * n;
            *g = nr >= R(1e-12) ? (*g - xc[(size_t)ch * n] * dot) / nr : *g * R(1e12);
        }
    }
};

// per row of the image inside a cell and group of cpt channels: the adjoints of the block means (cell layout) of
// the levels l0 .. l1 - 1 -> the gradient of x; add: on top of what gx holds
template <class R> struct CombineKg {
    const R* GX[8]; Lv L[8]; int l0, l1, add; R* gx; int C, H, W, cpt, nch;
    DM void operator()(int i) const {
        const Lv& v0 = L[l0];
        const int gw = v0.gw, S = v0.S, kx = i % gw, t = i / gw, y = t % H, t2 = t / H, c0 = (t2 % nch) * cpt, b = t2 / nch;
        const int c1 = c0 + cpt < C ? c0 + cpt : C, x0 = kx * S, nx = clampi(W - x0, 0, S);
        const size_t bk = ((size_t)b * v0.gh + y / S) * gw + kx;
        for (int c = c0; c < c1; c++) {
            R* o = gx + (((size_t)b * C + c) * H + y) * W + x0;
            for (int l = l0; l < l1; l++) {
                const Lv& v = L[l];
                const int f = v.f, yy = y / f, cy = clampi(H - yy * f, 0, f);
                const R* src = GX[l] + (bk * C + c) * (v.s * v.s) + (yy % v.s) * v.s;
                const bool set = l == l0 && !add;
                for (int xx = 0; xx < nx; xx++) {
                    const int xl = xx / f, cx = clampi(W - (kx * v.s + xl) * f, 0, f);
                    const R a = src[xl] / R(cy * cx);
                    o[xx] = set ? a : o[xx] + a;
                }
            }
        }
    }
};

// ---------------------------------------------------------------- the GEMM path: forward and backward
// r (the means of the cells)
template <class R> void gmeans(const Params& P, const Plan& pl, const R* x, R* ws) {
    if (!P.normalize) launch((long long)P.B * pl.K * P.C, CellMeanK<R>{x, ws + pl.g_r, pl.L[0]});
}
// XC of a level (r being in ws)
template <class R> void glayout(const Params& P, const Plan& pl, const R* x, R* ws, R* XC, int l) {
    const Lv& L = pl.L[l];
    const long long BK = (long long)P.B * pl.K;
    if (P.normalize) launch(BK * L.s * L.s, LayoutNK<R>{x, XC, P.tape ? ws + pl.g_nrm[l] : nullptr, L});
    else {
        const int cpt = chunking(BK * L.s, P.C + 3), nch = (P.C + 3 + cpt - 1) / cpt;
        launch(BK * L.s * nch, LayoutK<R>{x, ws + pl.g_r, XC, L, cpt, nch});
    }
}

template <class R> int gforward(const Params& P, const Bufs& bf) {
    const Plan pl(P);
    if (!pl.ok) return plan_error(pl);
    const R *x = (const R*)bf.x, *tau = (const R*)bf.tau;
    R *ws = (R*)bf.ws, *xf = (R*)bf.xf, *sc = (R*)bf.sc, *qout = (R*)bf.q;
    const int C = P.C, C3 = C + 3, K = pl.K, nsl = (C + CS - 1) / CS;
    const long long BK = (long long)P.B * K;
    gmeans(P, pl, x, ws);
    const R* RM = P.normalize ? nullptr : ws + pl.g_r;
    R *VT = sc + pl.g_vt, *S1 = sc + pl.g_s1;
    for (int t = 0; t < pl.M; t++) {
        const Op& op = pl.ops[t];
        const Lv& L = pl.L[op.lev];
        const int n = L.s * L.s;
        R* XC = pl.xc(ws, xf, op.lev);
        R* STn = ws + pl.st + pl.stsz * t;
        const R* STo = t ? STn - pl.stsz : nullptr;
        const R* qs = op.qsrc >= 0 ? pl.qptr(P, ws, (R*)nullptr, op.qsrc) : nullptr;
        const int rs = op.qsrc >= 0 ? P.f[pl.ops[op.qsrc].lev] / L.f : 1;
        R* qn = op.type == STEP ? pl.qptr(P, ws, (R*)nullptr, t) : nullptr;   // null: the last step, which writes the output
        const int wq = L.pad || !qn;
        const R* qw = op.type == STEP && !wq ? qn : S1;                       // what the sums are taken with
        if (op.type == STEP) {
            launch(BK * 9, BuildVK<R>{STo, RM, VT, tau, (R)op.wgt, L});
            gemm<R>(0, 0, n, 9, C3, XC, n, (long long)C3 * n, VT, C3, 9LL * C3, R(0), S1, n, 9LL * n, BK);
            launch(BK * n, SoftKg<R>{S1, op.prior ? qs : nullptr, rs, qn, qn ? nullptr : qout, wq, (R)P.beta, P.nb, L});
        } else {   // a level starts: its XC (without a tape the levels use the same memory one after the other)
            glayout(P, pl, x, ws, XC, op.lev);
            launch(BK * n, UpQKg<R>{qs, rs, S1, L});
        }
        gemm<R>(1, 0, C3, 9, n, XC, n, (long long)C3 * n, qw, n, 9LL * n, R(0), VT, C3, 9LL * C3, BK);
        launch(BK * nsl, FinKg<R>{VT, RM, STo, STn, L, nsl});
        if (P.normalize) launch(BK, FinNormK<R>{STn, C, t > 0});
    }
    launch(BK * (C + 2), OutKg<R>{ws + pl.st + pl.stsz * (pl.M - 1), (R*)bf.feats, (R*)bf.centers, C, K, pl.gw, P.S});
    return 0;
}

// The backward pass runs in three calls, so that the two largest buffers of the pass never exist together with the
// gradient of x and its cell-layout copy at the same time:
//   phase 1   the steps of the finest level; reads xf (XC of that level), fills gxf (its adjoint, cell layout)
//             -> the caller frees xf and allocates gx
//   phase 2   gxf -> gx                               -> the caller frees gxf and allocates gxc
//   phase 3   the steps of the coarser levels (their adjoints go to gxc), then gx += gxc
// What the phases share stays in bws.
template <class R> int gbackward(const Params& P, const Bufs& bf) {
    const Plan pl(P);
    if (!pl.ok) return plan_error(pl);
    if (!P.tape || P.li0 >= pl.nlev || bf.phase < 1 || bf.phase > 3) { fail("backward without a tape, or a wrong phase"); return 1; }
    const R* tau = (const R*)bf.tau;
    R *ws = (R*)bf.ws, *xf = (R*)bf.xf, *qout = (R*)bf.q, *bws = (R*)bf.bws, *gxf = (R*)bf.gxf, *gxc = (R*)bf.gxc, *gx = (R*)bf.gx;
    const int C = P.C, C3 = C + 3, K = pl.K, last = pl.nlev - 1, phase = bf.phase, nsl = (C + CS - 1) / CS;
    const long long BK = (long long)P.B * K;
    CombineKg<R> ck;
    for (int l = 0; l < 8; l++) ck.GX[l] = nullptr, ck.L[l] = pl.L[0];
    for (int l = P.li0; l < pl.nlev; l++) ck.GX[l] = l == last ? gxf : gxc ? gxc + pl.g_gx[l] : nullptr, ck.L[l] = pl.L[l];
    ck.gx = gx, ck.C = C, ck.H = P.H, ck.W = P.W;
    const long long rows = (long long)P.B * P.H * pl.gw;
    ck.cpt = chunking(rows, C), ck.nch = (C + ck.cpt - 1) / ck.cpt;
    if (phase == 2) {
        ck.l0 = last, ck.l1 = last + 1, ck.add = 0;
        if (P.want_x) launch(rows * ck.nch, ck);
        return 0;
    }
    const R* RM = P.normalize ? nullptr : ws + pl.g_r;
    R *GS = bws + pl.b_gs, *G = bws + pl.b_g, *GUP = bws + pl.b_gup, *Wb = bws + pl.gb_w, *QG = bws + pl.gb_qg;
    if (phase == 1) launch(BK * (C + 2), InitGSKg<R>{(const R*)bf.gf, (const R*)bf.gc, GS, C, K});
    // what the step being reversed has to collect from the readers of its q
    const R *eGO = (const R*)bf.gq, *eGN = nullptr, *eGUP = nullptr;
    Lv eL = pl.L[last];
    int er = 1, haveA = 0, first_x[8], first_t[8], gslot[8];
    double wgtA = 0;
    for (int l = 0; l < 8; l++) first_x[l] = first_t[l] = 1, gslot[l] = 0;
    for (int t = pl.M - 1; t >= 0; t--) {
        const Op& op = pl.ops[t];
        const int l = op.lev;
        const Lv& L = pl.L[l];
        const int n = L.s * L.s;
        const bool run = (l == last) == (phase == 1);   // the bookkeeping below is done in both phases
        const R* XC = pl.xc(ws, xf, l);
        R* GX = l == last ? gxf : gxc ? gxc + pl.g_gx[l] : nullptr;
        const R* STt = ws + pl.st + pl.stsz * t;
        const R* qs = op.qsrc >= 0 ? pl.qptr(P, ws, (R*)nullptr, op.qsrc) : nullptr;
        const int rs = op.qsrc >= 0 ? P.f[pl.ops[op.qsrc].lev] / L.f : 1;
        R* Gt = op.type == UP ? GUP : G;
        if (run) {
            if (haveA) launch(BK * nsl, ClAdjAK<R>{GS, Wb, RM, STt, tau, (R)wgtA, L, nsl});
            launch(BK, ClAdjKg<R>{GS, STt, Gt, t > 0, P.normalize, C});
        }
        if (op.type == STEP) {
            R* GN = op.prior && pl.need_gn ? bws + pl.b_gn[l][gslot[l]] : nullptr;
            gslot[l] ^= 1;
            if (run) {
                const R* qt = pl.qptr(P, ws, (R*)nullptr, t);
                launch(BK * 9, BuildWK<R>{Gt, STt - pl.stsz, RM, Wb, tau, L});
                gemm<R>(0, 0, n, 9, C3, XC, n, (long long)C3 * n, Wb, C3, 18LL * C3, R(0), QG, n, 18LL * n, BK);
                launch(BK * n, PixKg<R>{qt, qt ? nullptr : qout, qs, rs, eGO, eGN, eGUP, eL, er, QG, GN,
                                        P.want_tau ? bws + pl.b_tau[l] : nullptr, tau, (R)P.beta, P.nb, op.prior, first_t[l], L});
                if (P.want_x)
                    gemm<R>(0, 1, n, C, 18, QG, n, 18LL * n, Wb, C3, 18LL * C3, first_x[l] ? R(0) : R(1), GX, n, (long long)C * n, BK);
                gemm<R>(1, 0, C3, 9, n, XC, n, (long long)C3 * n, QG + 9LL * n, n, 18LL * n, R(0), Wb, C3, 18LL * C3, BK);
            }
            first_x[l] = first_t[l] = 0;
            haveA = 1, wgtA = op.wgt;
            eGO = nullptr, eGN = GN, eGUP = nullptr, eL = L, er = 1;
        } else {
            const bool stop = op.type == UP && l == P.li0;   // the coarser levels carry no gradient
            R* GQup = QG + 9LL * n * BK;                     // not touched by the steps of the coarser level (r >= 2)
            if (run) {
                launch(BK * 9, BuildWK<R>{Gt, (const R*)nullptr, RM, Wb, tau, L});
                if (P.want_x) {
                    launch(BK * n, UpQKg<R>{qs, rs, QG, L});
                    gemm<R>(0, 1, n, C, 9, QG, n, 9LL * n, Wb, C3, 18LL * C3, first_x[l] ? R(0) : R(1), GX, n, (long long)C * n, BK);
                }
                if (op.type == UP && !stop)
                    gemm<R>(0, 0, n, 9, C3, XC, n, (long long)C3 * n, Wb, C3, 18LL * C3, R(0), GQup, n, 9LL * n, BK);
            }
            first_x[l] = 0;
            haveA = 0;
            if (op.type == UP) {
                if (stop) break;
                eGUP = GQup, eL = L, er = P.f[l - 1] / L.f;
            }
        }
    }
    if (P.want_x) {
        if (P.normalize)
            for (int l = phase == 1 ? last : P.li0; l < (phase == 1 ? pl.nlev : last); l++) {
                const Lv& L = pl.L[l];
                launch(BK * L.s * L.s, UnNormKg<R>{pl.xc(ws, xf, l), ws + pl.g_nrm[l], l == last ? gxf : gxc + pl.g_gx[l], L});
            }
        if (phase == 3 && P.li0 < last) {
            ck.l0 = P.li0, ck.l1 = last, ck.add = 1;
            launch(rows * ck.nch, ck);
        }
    }
    return 0;
}

}  // namespace soft_crisp

using namespace soft_crisp;

template <class R> int run_forward(const Params* P, const Bufs* b) {
    begin(P->device, b->stream);
    if (P->gemm) {
        blas_begin(P->device, b->blas_ws, b->blas_ws_bytes);
        gforward<R>(*P, *b);
    } else {
        forward<R>(*P, (const R*)b->x, (const R*)b->tau, (R*)b->ws, (R*)b->q, (R*)b->feats, (R*)b->centers);
    }
    return end();
}
template <class R> int run_backward(const Params* P, const Bufs* b) {
    begin(P->device, b->stream);
    if (P->gemm) {
        blas_begin(P->device, b->blas_ws, b->blas_ws_bytes);
        gbackward<R>(*P, *b);
    } else {
        backward<R>(*P, (const R*)b->x, (const R*)b->tau, (R*)b->ws, (R*)b->q, (const R*)b->gq, (const R*)b->gf,
                    (const R*)b->gc, (R*)b->bws, (R*)b->gx);
    }
    return end();
}
template <class R> int run_layout(const Params* P, const Bufs* b) {
    begin(P->device, b->stream);
    const Plan pl(*P);
    if (!pl.ok) plan_error(pl);
    else glayout<R>(*P, pl, (const R*)b->x, (R*)b->ws, (R*)b->xf, pl.nlev - 1);
    return end();
}

// Every function returns 0, or another value on an error, which soft_crisp_error() describes
extern "C" {

const char* soft_crisp_error() { return MSG; }

// fills in the sizes of the buffers (in elements) and the grid
int soft_crisp_plan(Params* P) {
    ERR = 0; MSG[0] = 0;
    const Plan pl(*P);
    if (!pl.ok) return plan_error(pl);
    P->ws_size = pl.ws_size, P->bws_size = pl.bws_size, P->tau_off = pl.tau_off, P->tau_len = pl.tau_len;
    P->xf_size = pl.xf_size, P->sc_size = pl.sc_size, P->gxf_size = pl.gxf_size, P->gxc_size = pl.gxc_size;
    P->gh = pl.gh, P->gw = pl.gw, P->hp = pl.gh * P->S, P->wp = pl.gw * P->S;
    return 0;
}

// binds the cuBLAS at `path`, for the GEMM path
int soft_crisp_load_blas(const char* path) {
    return blas_load(path);
}

int soft_crisp_forward_f32(const Params* P, const Bufs* b) { return run_forward<float>(P, b); }
int soft_crisp_forward_f64(const Params* P, const Bufs* b) { return run_forward<double>(P, b); }
int soft_crisp_backward_f32(const Params* P, const Bufs* b) { return run_backward<float>(P, b); }
int soft_crisp_backward_f64(const Params* P, const Bufs* b) { return run_backward<double>(P, b); }
// GEMM path: makes xf again, which is freed during a backward pass, from x and what ws holds
int soft_crisp_layout_f32(const Params* P, const Bufs* b) { return run_layout<float>(P, b); }
int soft_crisp_layout_f64(const Params* P, const Bufs* b) { return run_layout<double>(P, b); }

}  // extern "C"
