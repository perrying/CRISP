// CRISP: Cluster-and-Refine Superpixels, CUDA implementation. The stages are those of crisp.cpp:
//   1. Cluster:  block means of f x f pixels -> CIELAB (uint8); SLIC with one thread per pixel (assignment) and one
//                per cluster (update); connected components by lock-free union-find, small ones merged into a neighbor
//                in rounds (all at once, unlike the sequential merging of the CPU code); ids in raster order by a scan.
//   2. Refine:   the label map is cut into blocks of b x b pixels. One thread walks one block in raster order (reversed
//                in odd sweeps), and a sweep is four launches, one per class of blocks (parity of the block
//                coordinates). Blocks of a class are b pixels apart, so a thread never reads a label that another
//                thread of the same launch writes: the moves are equivalent to making them one after the other, and
//                every segment stays 4-connected.
//   3. Upsample: the labels are copied to the next finer level. 2 and 3 alternate down to the full resolution.
// The result does not depend on the order in which the threads run.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <vector>

#include <cuda_runtime.h>
#define HD __host__ __device__ inline
#define DV __device__ inline
#define DM __device__

namespace crisp {

// ---------------------------------------------------------------- launching and device memory
int ERR = 0;
char MSG[256] = "";   // what failed first (crisp_cuda_error)
void check(cudaError_t e, const char* what) {
    if (e == cudaSuccess || ERR) return;
    ERR = 1;
    std::snprintf(MSG, sizeof MSG, "%s: %s", what, cudaGetErrorString(e));
}
template <class F> __global__ void kernel_1d(const F f, const int n) {
    const int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < n) f(i);
}
template <class F> void launch(long long n, const F& f) {
    if (n <= 0 || ERR) return;
    const int B = 256;
    kernel_1d<F><<<(unsigned)((n + B - 1) / B), B>>>(f, (int)n);
    check(cudaGetLastError(), "kernel launch");
}
void* dev_alloc(size_t bytes) { void* p = nullptr; check(cudaMalloc(&p, bytes), "cudaMalloc"); return p; }
void dev_free(void* p) { cudaFree(p); }
void dev_zero(void* p, size_t bytes) { check(cudaMemset(p, 0, bytes), "cudaMemset"); }
void h2d(void* d, const void* h, size_t bytes) { check(cudaMemcpy(d, h, bytes, cudaMemcpyHostToDevice), "cudaMemcpy h2d"); }
void d2h(void* h, const void* d, size_t bytes) { check(cudaMemcpy(h, d, bytes, cudaMemcpyDeviceToHost), "cudaMemcpy d2h"); }
void dev_sync() { check(cudaDeviceSynchronize(), "cudaDeviceSynchronize"); }
DV void atom_add(int* p, int v) { atomicAdd(p, v); }
DV void atom_add64(long long* p, long long v) { atomicAdd((unsigned long long*)p, (unsigned long long)v); }
DV int atom_cas(int* p, int expected, int value) { return atomicCAS(p, expected, value); }

struct Buf {
    void* p = nullptr; size_t cap = 0;
    void* reserve(size_t bytes) {
        if (bytes > cap) {
            if (p) dev_free(p);
            cap = bytes + bytes / 8 + 256;
            p = dev_alloc(cap);
            if (!p) cap = 0;
        }
        return p;
    }
    void release() { if (p) dev_free(p); p = nullptr; cap = 0; }
};

HD int imin(int a, int b) { return a < b ? a : b; }
HD int imax(int a, int b) { return a > b ? a : b; }

// ---------------------------------------------------------------- sRGB -> CIELAB (uint8), as in crisp.cpp
// T: x[3][256], y[3][256], z[3][256], f[4097]
enum { LAB_F = 9 * 256, LAB_SIZE = 9 * 256 + 4097 };
void lab_tables(int32_t* T) {
    const double M[3][3] = {{0.412453 / 0.950456, 0.357580 / 0.950456, 0.180423 / 0.950456},
                            {0.212671, 0.715160, 0.072169},
                            {0.019334 / 1.088754, 0.119193 / 1.088754, 0.950227 / 1.088754}};
    for (int i = 0; i < 256; i++) {
        const double c = i / 255.0;
        const double lin = c <= 0.04045 ? c / 12.92 : std::pow((c + 0.055) / 1.055, 2.4);
        for (int ch = 0; ch < 3; ch++)
            for (int r = 0; r < 3; r++) T[(r * 3 + ch) * 256 + i] = (int32_t)std::lround(M[r][ch] * lin * 4096 * 65536);
    }
    for (int i = 0; i <= 4096; i++) {
        const double t = i / 4096.0;
        T[LAB_F + i] = (int32_t)std::lround((t > 0.008856 ? std::cbrt(t) : 7.787 * t + 16.0 / 116.0) * 4096);
    }
}

// packed l | a << 8 | b << 16
HD uint32_t rgb_to_lab(const int32_t* T, int r, int g, int b) {
    const int fx = T[LAB_F + imin(4096, (T[r] + T[256 + g] + T[512 + b] + 32768) >> 16)];
    const int fy = T[LAB_F + imin(4096, (T[768 + r] + T[1024 + g] + T[1280 + b] + 32768) >> 16)];
    const int fz = T[LAB_F + imin(4096, (T[1536 + r] + T[1792 + g] + T[2048 + b] + 32768) >> 16)];
    const int l8 = (fy * 116 - 16 * 4096 + 2048) >> 12;
    const int a8 = ((fx - fy) * 500 + (128 << 12) + 2048) >> 12;
    const int b8 = ((fy - fz) * 200 + (128 << 12) + 2048) >> 12;
    return (uint32_t)imin(255, imax(0, l8)) | ((uint32_t)imin(255, imax(0, a8)) << 8) | ((uint32_t)imin(255, imax(0, b8)) << 16);
}

// CIELAB of the mean color of the block [f y, f y + f) x [f x, f x + f), clipped to the image
HD uint32_t block_lab(const uint8_t* rgb, int H, int W, const int32_t* T, int f, int y, int x) {
    if (f == 1) {
        const uint8_t* p = rgb + ((size_t)y * W + x) * 3;
        return rgb_to_lab(T, p[0], p[1], p[2]);
    }
    const int y0 = f * y, y1 = imin(H, y0 + f), x0 = f * x, x1 = imin(W, x0 + f);
    unsigned sr = 0, sg = 0, sb = 0;
    for (int yy = y0; yy < y1; yy++) {
        const uint8_t* p = rgb + ((size_t)yy * W + x0) * 3;
        for (int xx = x0; xx < x1; xx++, p += 3) sr += p[0], sg += p[1], sb += p[2];
    }
    const unsigned cnt = (unsigned)((y1 - y0) * (x1 - x0));
    return rgb_to_lab(T, (int)((sr + cnt / 2) / cnt), (int)((sg + cnt / 2) / cnt), (int)((sb + cnt / 2) / cnt));
}

struct LabK {   // one instance per pixel of the reduced image
    const uint8_t* rgb; const int32_t* T; uint32_t* out; int H, W, f, w;
    DM void operator()(int i) const { out[i] = block_lab(rgb, H, W, T, f, i / w, i % w); }
};

// ---------------------------------------------------------------- SLIC on the reduced image
struct Center { int x, y, kx, ky; uint32_t col; };   // position in the image, in the reduced image, color

HD void set_center(Center& c, unsigned sl, unsigned sa, unsigned sb, unsigned long long sx, unsigned long long sy,
                   unsigned n, int f, int ox, int oy) {
    c.col = ((sl + n / 2) / n) | (((sa + n / 2) / n) << 8) | (((sb + n / 2) / n) << 16);
    c.x = ox + (int)floor((double)f * (double)sx / (double)n + 0.5);
    c.y = oy + (int)floor((double)f * (double)sy / (double)n + 0.5);
    c.kx = (c.x - ox + f / 2) / f, c.ky = (c.y - oy + f / 2) / f;
}

struct CenterInitK {   // per cluster: the mean of its own cell
    const uint32_t* clab; Center* cen; int h, w, s, gw, f, ox, oy;
    DM void operator()(int k) const {
        const int y0 = (k / gw) * s, y1 = imin(h, y0 + s), x0 = (k % gw) * s, x1 = imin(w, x0 + s);
        unsigned sl = 0, sa = 0, sb = 0, n = 0; unsigned long long sx = 0, sy = 0;
        for (int y = y0; y < y1; y++)
            for (int x = x0; x < x1; x++) {
                const uint32_t c = clab[(size_t)y * w + x];
                sl += c & 255, sa += (c >> 8) & 255, sb += (c >> 16) & 255, sx += x, sy += y, n++;
            }
        Center c; c.x = c.y = c.kx = c.ky = 0; c.col = 0;
        if (n) set_center(c, sl, sa, sb, sx, sy, n, f, ox, oy);
        cen[k] = c;
    }
};

struct AssignK {   // per pixel: the nearest of the 3 x 3 candidate centers
    const uint32_t* clab; const Center* cen; const uint16_t* tab; int* lab; int w, s, gh, gw, R;
    DM void operator()(int i) const {
        const int y = i / w, x = i % w, cy = y / s, cx = x / s, x0 = cx * s, n = imin(w, x0 + s) - x0;
        const uint32_t c = clab[i];
        const int pl = c & 255, pa = (c >> 8) & 255, pb = (c >> 16) & 255;
        int best = 0xFFFF, bestk = -1, first = -1;
        for (int dy = -1; dy <= 1; dy++) {
            const int ny = cy + dy;
            if (ny < 0 || ny >= gh) continue;
            for (int dx = -1; dx <= 1; dx++) {
                const int nx = cx + dx;
                if (nx < 0 || nx >= gw) continue;
                const int k = ny * gw + nx;
                const Center ce = cen[k];
                const int ddy = imin(R, imax(-R, y - ce.ky)), shift = x0 - ce.kx + R;
                if (shift < 0 || shift + n > 2 * R + 1) continue;   // the center is too far away
                if (first < 0) first = k;
                const int dl = pl - (int)(ce.col & 255), da = pa - (int)((ce.col >> 8) & 255), db = pb - (int)((ce.col >> 16) & 255);
                const int d = imin(65535, dl * dl + da * da) + db * db;
                const int dd = imin(65535, imin(65535, d) + imin(65535, (int)tab[shift + x - x0] + (int)tab[ddy + R]));
                if (dd < best) best = dd, bestk = k;
            }
        }
        lab[i] = bestk >= 0 ? bestk : first >= 0 ? first : cy * gw + cx;
    }
};

struct CenterUpdateK {   // per cluster: the mean of its pixels, which lie in the 3 x 3 cells around it
    const uint32_t* clab; const int* lab; Center* cen; int h, w, s, gw, f, ox, oy;
    DM void operator()(int k) const {
        const int cy = k / gw, cx = k % gw;
        const int y0 = imax(0, (cy - 1) * s), y1 = imin(h, (cy + 2) * s), x0 = imax(0, (cx - 1) * s), x1 = imin(w, (cx + 2) * s);
        unsigned sl = 0, sa = 0, sb = 0, n = 0; unsigned long long sx = 0, sy = 0;
        for (int y = y0; y < y1; y++) {
            const size_t o = (size_t)y * w;
            for (int x = x0; x < x1; x++) {
                if (lab[o + x] != k) continue;
                const uint32_t c = clab[o + x];
                sl += c & 255, sa += (c >> 8) & 255, sb += (c >> 16) & 255, sx += x, sy += y, n++;
            }
        }
        if (n) set_center(cen[k], sl, sa, sb, sx, sy, n, f, ox, oy);   // an empty cluster keeps its center
    }
};

// ---------------------------------------------------------------- connected components (union-find)
// parent[i] <= i always; the root of a component is its first pixel in raster order
DV int uf_find(const int* parent, int i) {
    for (;;) { const int p = parent[i]; if (p == i) return i; i = p; }
}
DV void uf_union(int* parent, int a, int b) {
    for (;;) {
        a = uf_find(parent, a), b = uf_find(parent, b);
        if (a == b) return;
        if (a < b) { const int t = a; a = b; b = t; }
        if (atom_cas(&parent[a], a, b) == a) return;
    }
}

struct CCInitK {   // parent = first pixel of the horizontal run
    const int* lab; int* parent; int w;
    DM void operator()(int i) const {
        const int v = lab[i];
        int j = i, x = i % w;
        while (x > 0 && lab[j - 1] == v) j--, x--;
        parent[i] = j;
    }
};
struct CCUnionK {  // union with the pixel above, where the union of the pixel on the left does not imply it
    const int* lab; int* parent; int w;
    DM void operator()(int i) const {
        if (i < w) return;
        const int v = lab[i];
        if (lab[i - w] != v) return;
        if (i % w > 0 && lab[i - 1] == v && lab[i - w - 1] == v) return;
        uf_union(parent, i, i - w);
    }
};
struct FlattenK {
    int* parent;
    DM void operator()(int i) const { parent[i] = uf_find(parent, i); }
};
struct SizeK {     // one atomic per horizontal run
    const int* lab; const int* parent; int* size; int w;
    DM void operator()(int i) const {
        const int v = lab[i], x = i % w;
        if (x > 0 && lab[i - 1] == v) return;
        int len = 1;
        while (x + len < w && lab[i + len] == v) len++;
        atom_add(&size[parent[i]], len);
    }
};
HD int color_dist(uint32_t a, uint32_t b) {
    const int dl = (int)(a & 255) - (int)(b & 255), da = (int)((a >> 8) & 255) - (int)((b >> 8) & 255), db = (int)((a >> 16) & 255) - (int)((b >> 16) & 255);
    return dl * dl + da * da + db * db;
}
// per pixel: a root of a component smaller than min_size picks the component to merge into, among those on
// the left of and above its first pixel and on the right of its first run (nearest color of the SLIC
// centers). The component of pixel 0 takes the first pixel outside it in raster order.
struct PickK {
    const int* lab; const int* parent; const int* size; int* target; const Center* cen; int* count;
    int w, n, min_size;
    DM void operator()(int i) const {
        target[i] = -1;
        if (parent[i] != i || size[i] >= min_size) return;
        int cand[3], nc = 0;
        if (i == 0) {
            int j = 1;
            while (j < n && parent[j] == 0) j++;
            if (j < n) cand[nc++] = parent[j];
        } else {
            const int x = i % w;
            if (x > 0) cand[nc++] = parent[i - 1];
            if (i >= w) cand[nc++] = parent[i - w];
            int j = i + 1, xe = x + 1;
            while (xe < w && parent[j] == i) j++, xe++;
            if (xe < w) cand[nc++] = parent[j];
        }
        int best = 1 << 30, t = -1;
        for (int j = 0; j < nc; j++) {
            const int d = color_dist(cen[lab[cand[j]]].col, cen[lab[i]].col);
            if (d < best) best = d, t = cand[j];
        }
        if (t < 0) return;
        target[i] = t;
        atom_add(count, 1);
    }
};
struct MergeK {
    int* parent; const int* target;
    DM void operator()(int i) const { if (target[i] >= 0) uf_union(parent, i, target[i]); }
};

// consecutive ids of the roots in raster order: counts per chunk of 256 pixels, per 256 chunks, a serial scan
// of those, then the position inside the chunk
struct CountK {
    const int* parent; int* cnt; int n;
    DM void operator()(int c) const {
        const int i0 = c * 256, i1 = imin(n, i0 + 256);
        int k = 0;
        for (int i = i0; i < i1; i++) k += parent[i] == i;
        cnt[c] = k;
    }
};
struct Count2K {
    const int* cnt; int* cnt2; int nc;
    DM void operator()(int d) const {
        const int c0 = d * 256, c1 = imin(nc, c0 + 256);
        int k = 0;
        for (int c = c0; c < c1; c++) k += cnt[c];
        cnt2[d] = k;
    }
};
struct ScanK {     // a single instance
    int* cnt2; int* total; int nd;
    DM void operator()(int) const {
        int run = 0;
        for (int d = 0; d < nd; d++) { const int t = cnt2[d]; cnt2[d] = run; run += t; }
        total[0] = run;
    }
};
struct BaseK {
    const int* cnt; const int* cnt2; int* base;
    DM void operator()(int c) const {
        int b = cnt2[c / 256];
        for (int j = (c / 256) * 256; j < c; j++) b += cnt[j];
        base[c] = b;
    }
};
struct IdK {
    const int* parent; const int* base; int* id;
    DM void operator()(int i) const {
        if (parent[i] != i) return;
        int k = base[i / 256];
        for (int j = (i / 256) * 256; j < i; j++) k += parent[j] == j;
        id[i] = k;
    }
};
struct ApplyK {
    const int* parent; const int* id; int* lab;
    DM void operator()(int i) const { lab[i] = id[parent[i]]; }
};

// ---------------------------------------------------------------- statistics of the segments
struct SegMean { float l, a, b, x, y; int n; };
struct SegSum { int l, a, b, n; long long x, y; };   // x, y: sums of positions in the full-resolution image

struct StatK {     // per pixel of the reduced image; one set of atomics per horizontal run
    const int* lab; const uint32_t* clab; SegSum* sums; int w, f, ox, oy;
    DM void operator()(int i) const {
        const int v = lab[i], x = i % w, y = i / w;
        if (x > 0 && lab[i - 1] == v) return;
        int sl = 0, sa = 0, sb = 0, len = 0; long long sx = 0;
        while (x + len < w && lab[i + len] == v) {
            const uint32_t c = clab[i + len];
            sl += c & 255, sa += (c >> 8) & 255, sb += (c >> 16) & 255, sx += ox + f * (x + len), len++;
        }
        SegSum* s = sums + v;
        atom_add(&s->l, sl); atom_add(&s->a, sa); atom_add(&s->b, sb); atom_add(&s->n, len);
        atom_add64(&s->x, sx); atom_add64(&s->y, (long long)len * (oy + f * y));
    }
};
struct MeanK {
    const SegSum* sums; SegMean* mean;
    DM void operator()(int k) const {
        const SegSum s = sums[k];
        SegMean m;
        const double inv = 1.0 / (double)imax(1, s.n);
        m.l = (float)(s.l * inv), m.a = (float)(s.a * inv), m.b = (float)(s.b * inv);
        m.x = (float)((double)s.x * inv), m.y = (float)((double)s.y * inv), m.n = s.n;
        mean[k] = m;
    }
};
struct ScaleK {    // after upsampling by r: every pixel became r * r pixels with the color and position of the mean
    SegSum* sums; SegMean* mean; int rr;
    DM void operator()(int k) const {
        SegSum s = sums[k];
        s.l *= rr, s.a *= rr, s.b *= rr, s.n *= rr, s.x *= rr, s.y *= rr;
        sums[k] = s;
        mean[k].n = s.n;
    }
};
struct UpsampleK {
    const int* src; int* dst; int ha, wa, wb, r;
    DM void operator()(int i) const {
        const int y = i / wb, x = i % wb;
        dst[i] = src[(size_t)imin(ha - 1, y / r) * wa + imin(wa - 1, x / r)];
    }
};

// ---------------------------------------------------------------- boundary refinement
// bit i of m: the i-th neighbor on the ring N, NE, E, SE, S, SW, W, NW has the label of the pixel. Removing
// the pixel keeps its segment 4-connected iff the 4-neighbors with that label (even bits) lie in one run of
// set bits: (number of even bits) - (pairs of even bits joined through the odd bit between them) == 1.
HD int simple_ok(int m) {
    if (m == 255) return 1;
    const int m2 = m | (m << 8);
    const int ev = m & 0x55, ln = m2 & (m2 >> 1) & (m2 >> 2) & 0x55;
    const int ne = (ev & 1) + ((ev >> 2) & 1) + ((ev >> 4) & 1) + ((ev >> 6) & 1);
    const int nl = (ln & 1) + ((ln >> 2) & 1) + ((ln >> 4) & 1) + ((ln >> 6) & 1);
    return ne - nl == 1;
}

// One instance per block (cx + 2 i, cy + 2 j) of bs x bs pixels of a label map (h x w), whose pixel (y, x) is at
// (oy + f y, ox + f x) in the image. The pixels it reads outside its block belong to other classes and are not
// written by this launch, nor are the means. Writes the labels of its block and adds to the sums.
struct RefineK {
    int* lab; const SegMean* mean; SegSum* sums; const uint32_t* clab; const uint8_t* rgb; const int32_t* T;
    int h, w, f, ox, oy, H, W, min_n, cx, cy, nx, bs, backward;
    float wpos, w_b;
    DM float cost(int k, const int* ring, float pl, float pa, float pb, float px, float py) const {
        const SegMean s = mean[k];
        const float dl = pl - s.l, da = pa - s.a, db = pb - s.b, dx = px - s.x, dy = py - s.y;
        float c = dl * dl + da * da + db * db + wpos * (dx * dx + dy * dy);
        if (w_b > 0) {
            int other = 0;
            for (int i = 0; i < 8; i++) other += ring[i] != k && ring[i] != -1;
            c += w_b * other;
        }
        return c;
    }
    DM void operator()(int idx) const {
        const int x0 = (cx + 2 * (idx % nx)) * bs, x1 = imin(w, x0 + bs), y0 = (cy + 2 * (idx / nx)) * bs, y1 = imin(h, y0 + bs);
        if (!backward) { for (int y = y0; y < y1; y++) for (int x = x0; x < x1; x++) visit(x, y); }
        else { for (int y = y1 - 1; y >= y0; y--) for (int x = x1 - 1; x >= x0; x--) visit(x, y); }
    }
    DM void visit(int x, int y) const {
        const int i = y * w + x;
        const int a = lab[i];
        const bool top = y == 0, bottom = y == h - 1, left = x == 0, right = x == w - 1;
        const int n0 = top ? -1 : lab[i - w], n1 = right ? -1 : lab[i + 1], n2 = bottom ? -1 : lab[i + w], n3 = left ? -1 : lab[i - 1];
        if ((n0 == a || top) && (n1 == a || right) && (n2 == a || bottom) && (n3 == a || left)) return;
        int ring[8];
        ring[0] = n0, ring[1] = (top || right) ? -1 : lab[i - w + 1], ring[2] = n1, ring[3] = (bottom || right) ? -1 : lab[i + w + 1];
        ring[4] = n2, ring[5] = (bottom || left) ? -1 : lab[i + w - 1], ring[6] = n3, ring[7] = (top || left) ? -1 : lab[i - w - 1];
        int mask = 0;
        for (int j = 0; j < 8; j++) mask |= (int)(ring[j] == a) << j;
        if (!simple_ok(mask)) return;
        if (mean[a].n <= min_n) return;
        const uint32_t c = clab ? clab[i] : block_lab(rgb, H, W, T, f, y, x);
        const int il = c & 255, ia = (c >> 8) & 255, ib = (c >> 16) & 255, ix = ox + f * x, iy = oy + f * y;
        const float pl = (float)il, pa = (float)ia, pb = (float)ib, px = (float)ix, py = (float)iy;
        int best = a;
        float best_cost = cost(a, ring, pl, pa, pb, px, py);
        for (int j = 0; j < 8; j += 2) {
            const int k = ring[j];
            if (k == a || k == -1 || (j > 0 && k == n0) || (j > 2 && k == n1) || (j > 4 && k == n2)) continue;
            const float cc = cost(k, ring, pl, pa, pb, px, py);
            if (cc < best_cost) best_cost = cc, best = k;
        }
        if (best == a) return;
        lab[i] = best;
        SegSum* sa = sums + a; SegSum* sb = sums + best;
        atom_add(&sa->l, -il); atom_add(&sa->a, -ia); atom_add(&sa->b, -ib); atom_add(&sa->n, -1);
        atom_add64(&sa->x, -(long long)ix); atom_add64(&sa->y, -(long long)iy);
        atom_add(&sb->l, il); atom_add(&sb->a, ia); atom_add(&sb->b, ib); atom_add(&sb->n, 1);
        atom_add64(&sb->x, ix); atom_add64(&sb->y, iy);
    }
};

// ---------------------------------------------------------------- state
struct Ctx {   // the tables and the buffers, kept between calls, on one device
    int device = -1;
    Buf tables, clab, cen, tab, parent, size, target, cnt, cnt2, base, scalars, mean, sums, low, bufs[2];
    void release() {
        for (Buf* b : {&tables, &clab, &cen, &tab, &parent, &size, &target, &cnt, &cnt2, &base, &scalars, &mean, &sums, &low, &bufs[0], &bufs[1]})
            b->release();
        device = -1;
    }
    bool init(int dev) {   // dev is the current device
        if (device == dev) return true;
        std::vector<int32_t> T(LAB_SIZE);
        lab_tables(T.data());
        void* d = tables.reserve(LAB_SIZE * sizeof(int32_t));
        scalars.reserve(64);
        if (ERR) return false;
        h2d(d, T.data(), LAB_SIZE * sizeof(int32_t));
        if (ERR) return false;
        device = dev;
        return true;
    }
} G;
std::mutex MUTEX;

struct Level { int* lab; int h, w, f, ox, oy; const uint32_t* clab; };

// The side of the blocks on a level of npix pixels: at most 8, and small enough that a launch (a quarter of the
// blocks) has at least 16384 threads. Larger blocks carry a boundary further per sweep, but leave the GPU idle on
// small levels
int level_block(long long npix) {
    const long long b = (long long)std::floor(std::sqrt((double)npix / (4.0 * 16384)));
    return (int)std::max<long long>(1, std::min<long long>(8, b));
}
// The sweeps on a level. The means are updated after each of the four launches of a sweep. Levels with blocks of at
// most 4 pixels get twice the sweeps
void refine(const Level& L, const uint8_t* rgb, int H, int W, int S, float m_ref, float w_b, int sweeps, int n) {
    const int32_t* T = (const int32_t*)G.tables.p;
    SegMean* mean = (SegMean*)G.mean.p; SegSum* sums = (SegSum*)G.sums.p;
    const float wpos = (m_ref / S) * (m_ref / S);
    const int min_n = std::max(1, (S / L.f) * (S / L.f) / 16), bs = level_block((long long)L.h * L.w);
    if (bs <= 4) sweeps *= 2;
    for (int it = 0; it < sweeps; it++)
        for (int c = 0; c < 4; c++) {
            const int cx = c & 1, cy = c >> 1;
            const int nx = ((L.w + bs - 1) / bs - cx + 1) / 2, ny = ((L.h + bs - 1) / bs - cy + 1) / 2;
            if (nx <= 0 || ny <= 0) continue;
            launch((long long)nx * ny, RefineK{L.lab, mean, sums, L.clab, rgb, T, L.h, L.w, L.f, L.ox, L.oy, H, W,
                                               min_n, cx, cy, nx, bs, it & 1, wpos, w_b});
            launch(n, MeanK{sums, mean});
        }
}

const uint32_t FAILED = 0xFFFFFFFFu;

uint32_t run(const uint8_t* rgb, int H, int W, int S, int f, float m, int T_iter, float m_ref, float w_b,
             int n0, int nm, int n1, uint32_t min_size, int* labels) {
    const int32_t* T = (const int32_t*)G.tables.p;
    const int s = S / f, ox = f / 2, oy = f / 2;
    const int h = (H + f - 1) / f, w = (W + f - 1) / f, N = h * w;
    const int gh = (H + S - 1) / S, gw = (W + S - 1) / S, K = gh * gw;
    // 1. the reduced image
    uint32_t* clab = (uint32_t*)G.clab.reserve((size_t)N * 4);
    Center* cen = (Center*)G.cen.reserve((size_t)K * sizeof(Center));
    int* low = f > 1 ? (int*)G.low.reserve((size_t)N * 4) : labels;
    int* parent = (int*)G.parent.reserve((size_t)N * 4);
    int* size = (int*)G.size.reserve((size_t)N * 4);
    int* target = (int*)G.target.reserve((size_t)N * 4);
    const int NC = (N + 255) / 256, ND = (NC + 255) / 256;
    int* cnt = (int*)G.cnt.reserve((size_t)NC * 4);
    int* cnt2 = (int*)G.cnt2.reserve((size_t)ND * 4);
    int* base = (int*)G.base.reserve((size_t)NC * 4);
    int* scalars = (int*)G.scalars.p;
    const int R = 4 * s + 2;
    uint16_t* tab = (uint16_t*)G.tab.reserve((size_t)(2 * R + 1) * 2);
    if (ERR) return FAILED;
    {
        const float weight = (m / S) * (m / S);
        std::vector<uint16_t> t(2 * R + 1);
        for (int d = -R; d <= R; d++) t[d + R] = (uint16_t)std::min(65535.0, std::round((double)weight * f * f * d * d));
        h2d(tab, t.data(), t.size() * 2);
    }
    dev_zero(scalars, 16);
    launch(N, LabK{rgb, T, clab, H, W, f, w});
    // 2. SLIC
    launch(K, CenterInitK{clab, cen, h, w, s, gw, f, ox, oy});
    for (int it = 0; it < T_iter; it++) {
        launch(N, AssignK{clab, cen, tab, low, w, s, gh, gw, R});
        launch(K, CenterUpdateK{clab, low, cen, h, w, s, gw, f, ox, oy});
    }
    launch(N, AssignK{clab, cen, tab, low, w, s, gh, gw, R});
    // 3. connected components, small ones merged
    const int min_low = (int)std::min<uint32_t>(0x3FFFFFFFu, std::max<uint32_t>(1, min_size / (uint32_t)(f * f)));
    launch(N, CCInitK{low, parent, w});
    launch(N, CCUnionK{low, parent, w});
    launch(N, FlattenK{parent});
    if (min_low > 1) {
        for (int round = 0; round < 64; round++) {
            dev_zero(size, (size_t)N * 4);
            launch(N, SizeK{low, parent, size, w});
            launch(N, PickK{low, parent, size, target, cen, scalars, w, N, min_low});
            int n_small = 0;
            d2h(&n_small, scalars, sizeof(int));
            if (n_small == 0) break;
            dev_zero(scalars, sizeof(int));
            launch(N, MergeK{parent, target});
            launch(N, FlattenK{parent});
        }
    }
    launch(NC, CountK{parent, cnt, N});
    launch(ND, Count2K{cnt, cnt2, NC});
    launch(1, ScanK{cnt2, scalars + 2, ND});
    launch(NC, BaseK{cnt, cnt2, base});
    launch(N, IdK{parent, base, size});
    launch(N, ApplyK{parent, size, low});
    int n = 0;
    d2h(&n, scalars + 2, sizeof(int));
    if (ERR || n <= 0) return FAILED;
    SegMean* mean = (SegMean*)G.mean.reserve((size_t)n * sizeof(SegMean));
    SegSum* sums = (SegSum*)G.sums.reserve((size_t)n * sizeof(SegSum));
    if (ERR) return FAILED;
    dev_zero(sums, (size_t)n * sizeof(SegSum));
    launch(N, StatK{low, clab, sums, w, f, ox, oy});
    launch(n, MeanK{sums, mean});
    // 4. refinement on the reduced image
    Level L{low, h, w, f, ox, oy, clab};
    refine(L, rgb, H, W, S, m_ref, w_b, n0, n);
    // 5. down the levels
    for (int which = 0; L.f > 1; which ^= 1) {
        const int fa = L.f, fb = fa % 2 == 0 ? fa / 2 : fa % 3 == 0 ? fa / 3 : 1, r = fa / fb;
        const int hb = (H + fb - 1) / fb, wb = (W + fb - 1) / fb;
        int* dst = fb > 1 ? (int*)G.bufs[which].reserve((size_t)hb * wb * 4) : labels;
        if (ERR) return FAILED;
        launch((long long)hb * wb, UpsampleK{L.lab, dst, L.h, L.w, wb, r});
        launch(n, ScaleK{sums, mean, r * r});
        L = Level{dst, hb, wb, fb, fb / 2, fb / 2, nullptr};
        refine(L, rgb, H, W, S, m_ref, w_b, fb == 1 ? n1 : nm, n);
    }
    dev_sync();
    return ERR ? FAILED : (uint32_t)n;
}

}  // namespace crisp
using namespace crisp;

// The arguments of crisp_cpu in crisp.cpp, with rgb (H * W * 3 uint8) and labels (H * W int32) in the memory of the
// given CUDA device. Returns the number of segments, or 0xFFFFFFFF on error (see crisp_cuda_error).
// Calls are serialized; the buffers are kept for the next call on the same device.
extern "C" uint32_t crisp_cuda(int device, const uint8_t* rgb, int H, int W, int S, int f, float m, int T, float m_ref,
                               float w_b, int n0, int nm, int n1, uint32_t min_size, int32_t* labels) {
    std::lock_guard<std::mutex> lock(MUTEX);
    ERR = 0, MSG[0] = 0;
    cudaGetLastError();
    int previous = 0;
    check(cudaGetDevice(&previous), "cudaGetDevice");
    if (G.device >= 0 && G.device != device) {
        check(cudaSetDevice(G.device), "cudaSetDevice");
        G.release();
    }
    check(cudaSetDevice(device), "cudaSetDevice");
    const uint32_t n = !ERR && G.init(device) ? run(rgb, H, W, S, f, m, T, m_ref, w_b, n0, nm, n1, min_size, labels) : FAILED;
    cudaSetDevice(previous);
    return n;
}

// The reason why the last call failed
extern "C" const char* crisp_cuda_error() { return MSG; }

// Frees the buffers kept between calls
extern "C" void crisp_cuda_release() {
    std::lock_guard<std::mutex> lock(MUTEX);
    int previous = 0;
    cudaGetDevice(&previous);
    if (G.device >= 0) cudaSetDevice(G.device);
    G.release();
    cudaSetDevice(previous);
}
