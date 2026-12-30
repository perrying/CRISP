// CRISP: Cluster-and-Refine Superpixels, CPU implementation (threads; NEON with a scalar fallback).
//
//   1. Cluster:  the image is reduced to the mean colors of f x f blocks and converted to CIELAB (uint8). SLIC runs
//                there, and every 4-connected component becomes a segment (small ones are merged into a neighbor).
//   2. Refine:   pixels on the segment boundaries move to a neighboring segment when that lowers the cost and keeps
//                the segment they leave 4-connected.
//   3. Upsample: the labels are copied to the next finer level. 2 and 3 alternate down to the full resolution.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <thread>
#include <vector>
#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif

namespace {

template <class F>
void parallel_for(int n, int nthreads, F f) {  // f(thread_index, begin, end) on contiguous chunks
    nthreads = std::max(1, std::min(nthreads, n));
    if (nthreads == 1) { f(0, 0, n); return; }
    std::vector<std::thread> ts;
    for (int t = 0; t < nthreads; t++)
        ts.emplace_back([=, &f] { f(t, (int)((int64_t)n * t / nthreads), (int)((int64_t)n * (t + 1) / nthreads)); });
    for (auto& t : ts) t.join();
}

// ---------------------------------------------------------------- sRGB -> CIELAB (uint8: L in [0, 100], a and b + 128)
struct LabTables {
    int32_t x[3][256], y[3][256], z[3][256];
    int32_t f[4097];  // f(t) * 4096, t = i / 4096
    LabTables() {
        const double M[3][3] = {{0.412453 / 0.950456, 0.357580 / 0.950456, 0.180423 / 0.950456},
                                {0.212671, 0.715160, 0.072169},
                                {0.019334 / 1.088754, 0.119193 / 1.088754, 0.950227 / 1.088754}};
        for (int i = 0; i < 256; i++) {
            double c = i / 255.0;
            double lin = c <= 0.04045 ? c / 12.92 : std::pow((c + 0.055) / 1.055, 2.4);
            for (int ch = 0; ch < 3; ch++) {
                x[ch][i] = (int32_t)std::lround(M[0][ch] * lin * 4096 * 65536);
                y[ch][i] = (int32_t)std::lround(M[1][ch] * lin * 4096 * 65536);
                z[ch][i] = (int32_t)std::lround(M[2][ch] * lin * 4096 * 65536);
            }
        }
        for (int i = 0; i <= 4096; i++) {
            double t = i / 4096.0;
            f[i] = (int32_t)std::lround((t > 0.008856 ? std::cbrt(t) : 7.787 * t + 16.0 / 116.0) * 4096);
        }
    }
};
const LabTables LAB;

inline void rgb_to_lab(const uint8_t* p, uint8_t& L, uint8_t& a, uint8_t& b) {
    const int r = p[0], g = p[1], bl = p[2];
    const int fx = LAB.f[std::min(4096, (LAB.x[0][r] + LAB.x[1][g] + LAB.x[2][bl] + 32768) >> 16)];
    const int fy = LAB.f[std::min(4096, (LAB.y[0][r] + LAB.y[1][g] + LAB.y[2][bl] + 32768) >> 16)];
    const int fz = LAB.f[std::min(4096, (LAB.z[0][r] + LAB.z[1][g] + LAB.z[2][bl] + 32768) >> 16)];
    // L = 116 fy - 16, a = 500 (fx - fy) + 128, b = 200 (fy - fz) + 128
    const int l8 = (fy * 116 - 16 * 4096 + 2048) >> 12;
    const int a8 = ((fx - fy) * 500 + (128 << 12) + 2048) >> 12;
    const int b8 = ((fy - fz) * 200 + (128 << 12) + 2048) >> 12;
    L = (uint8_t)std::min(255, std::max(0, l8));
    a = (uint8_t)std::min(255, std::max(0, a8));
    b = (uint8_t)std::min(255, std::max(0, b8));
}

// CIELAB of the mean color of the f x f block (y, x), clipped to the image
inline void block_to_lab(const uint8_t* rgb, int H, int W, int f, int y, int x, uint8_t& L, uint8_t& a, uint8_t& b) {
    const int y1 = std::min(H, f * y + f), x1 = std::min(W, f * x + f);
    uint32_t sr = 0, sg = 0, sb = 0;
    for (int yy = f * y; yy < y1; yy++) {
        const uint8_t* q = rgb + ((size_t)yy * W + f * x) * 3;
        for (int xx = f * x; xx < x1; xx++, q += 3) sr += q[0], sg += q[1], sb += q[2];
    }
    const uint32_t n = (uint32_t)(y1 - f * y) * (x1 - f * x);
    const uint8_t mean[3] = {(uint8_t)((sr + n / 2) / n), (uint8_t)((sg + n / 2) / n), (uint8_t)((sb + n / 2) / n)};
    rgb_to_lab(mean, L, a, b);
}

// ---------------------------------------------------------------- clustering
struct Centers {
    int gh, gw;                      // grid of clusters
    std::vector<uint8_t> L, A, B;    // color
    std::vector<int32_t> x, y;       // position in the full-resolution image
};

struct Acc { uint64_t l, a, b, x, y, n; };

// Assigns the pixels of the cell rows [cr0, cr1) of the reduced image (h x w, cells of s x s pixels) to the nearest
// of the 3 x 3 candidate centers. Its pixel (i, j) is at (o + f * i, o + f * j) in the full image. The distance
//   (L - L_k)^2 + (a - a_k)^2 + (b - b_k)^2 + (m / S)^2 ((x - x_k)^2 + (y - y_k)^2)
// is evaluated in saturating uint16. Either accumulates statistics (acc, indexed from the cell row cr0 - 1) or
// writes the labels.
struct Pass {
    const Centers* c;
    int h, w, s, f, o;
    float weight;                    // (m / S)^2, per squared full-resolution pixel
    std::vector<uint16_t> table;     // spatial term for an offset of d subsampled pixels, d in [-R, R]
    int R;
    void init() {
        R = 4 * s + 2;
        table.resize(2 * R + 1);
        for (int d = -R; d <= R; d++)
            table[d + R] = (uint16_t)std::min(65535.0, std::round((double)weight * f * f * d * d));
    }
    void run(int cr0, int cr1, const uint8_t* L, const uint8_t* A, const uint8_t* B,
             Acc* acc, uint32_t* labels) const {
        const int gh = c->gh, gw = c->gw;
        std::vector<uint16_t> best(s + 16), idx(s + 16);
        for (int cy = cr0; cy < cr1; cy++) {
            const int y_end = std::min(h, (cy + 1) * s);
            for (int y = cy * s; y < y_end; y++) {
                const uint8_t *l = L + (size_t)y * w, *a = A + (size_t)y * w, *b = B + (size_t)y * w;
                for (int cx = 0; cx < gw; cx++) {
                    const int x0 = cx * s, n = std::min(w, x0 + s) - x0;
                    if (n <= 0) break;
                    uint32_t cand[9];
                    int ncand = 0;
                    for (int i = 0; i < n; i++) best[i] = 0xFFFF, idx[i] = 0;
                    for (int dy = -1; dy <= 1; dy++) {
                        const int ny = cy + dy;
                        if (ny < 0 || ny >= gh) continue;
                        for (int dx = -1; dx <= 1; dx++) {
                            const int nx = cx + dx;
                            if (nx < 0 || nx >= gw) continue;
                            const uint32_t k = (uint32_t)ny * gw + nx;
                            // center position in the subsampled coordinates
                            const int kx = (c->x[k] - o + f / 2) / f, ky = (c->y[k] - o + f / 2) / f;
                            const int ddy = std::min(R, std::max(-R, y - ky));
                            const uint16_t ty = table[ddy + R];
                            const int shift = x0 - kx + R;       // table index of the first pixel
                            if (shift < 0 || shift + n > 2 * R + 1) continue;   // the center is too far away
                            const uint16_t* tx = table.data() + shift;
                            const uint8_t kl = c->L[k], ka = c->A[k], kb = c->B[k];
                            const uint16_t ci = (uint16_t)ncand;
                            cand[ncand++] = k;
                            int i = 0;
#if defined(__ARM_NEON)
                            const uint8x8_t vl = vdup_n_u8(kl), va = vdup_n_u8(ka), vb = vdup_n_u8(kb);
                            const uint16x8_t vty = vdupq_n_u16(ty), vci = vdupq_n_u16(ci);
                            for (; i + 8 <= n; i += 8) {
                                const uint8x8_t dl = vabd_u8(vld1_u8(l + x0 + i), vl);
                                const uint8x8_t da = vabd_u8(vld1_u8(a + x0 + i), va);
                                const uint8x8_t db = vabd_u8(vld1_u8(b + x0 + i), vb);
                                uint16x8_t d = vqaddq_u16(vmull_u8(dl, dl), vmull_u8(da, da));
                                d = vqaddq_u16(d, vmull_u8(db, db));
                                d = vqaddq_u16(d, vqaddq_u16(vld1q_u16(tx + i), vty));
                                const uint16x8_t old = vld1q_u16(best.data() + i);
                                const uint16x8_t lt = vcltq_u16(d, old);
                                vst1q_u16(best.data() + i, vminq_u16(d, old));
                                vst1q_u16(idx.data() + i, vbslq_u16(lt, vci, vld1q_u16(idx.data() + i)));
                            }
#endif
                            for (; i < n; i++) {
                                const int dl = (int)l[x0 + i] - kl, da = (int)a[x0 + i] - ka, db = (int)b[x0 + i] - kb;
                                const uint32_t d = std::min<uint32_t>(65535u, std::min(65535, dl * dl) + std::min(65535, da * da))
                                                   + std::min(65535, db * db);
                                const uint32_t dd = std::min<uint32_t>(65535u, std::min<uint32_t>(65535u, d)
                                                    + std::min<uint32_t>(65535u, (uint32_t)tx[i] + ty));
                                if (dd < best[i]) best[i] = (uint16_t)dd, idx[i] = ci;
                            }
                        }
                    }
                    if (ncand == 0) cand[0] = (uint32_t)cy * gw + cx;
                    if (labels) {
                        uint32_t* out = labels + (size_t)y * w + x0;
                        for (int i = 0; i < n; i++) out[i] = cand[idx[i]];
                    }
                    if (acc) {
                        // accumulate run by run
                        int i = 0;
                        while (i < n) {
                            const uint16_t ci = idx[i];
                            uint32_t sl = 0, sa = 0, sb = 0, sx = 0;
                            const int begin = i;
                            for (; i < n && idx[i] == ci; i++) sl += l[x0 + i], sa += a[x0 + i], sb += b[x0 + i], sx += x0 + i;
                            const uint32_t k = cand[ci];
                            Acc& t = acc[k - (uint32_t)(cr0 - 1) * gw];
                            t.l += sl, t.a += sa, t.b += sb, t.x += sx, t.y += (uint64_t)y * (i - begin), t.n += i - begin;
                        }
                    }
                }
            }
        }
    }
};

// One iteration of SLIC (own_cell_only: the initialization, the mean of each cell). Threads work on bands of cell rows; statistics are accumulated in band-local buffers and merged
void fit_iteration(Centers& c, const Pass& p, const uint8_t* L, const uint8_t* A, const uint8_t* B,
                   int nthreads, bool own_cell_only) {
    const int gh = c.gh, gw = c.gw;
    std::vector<Acc> total((size_t)gh * gw);
    std::memset(total.data(), 0, total.size() * sizeof(Acc));
    std::vector<std::vector<Acc>> local(std::max(1, std::min(nthreads, gh)));
    std::vector<int> begins(local.size());
    parallel_for(gh, (int)local.size(), [&](int t, int r0, int r1) {
        begins[t] = r0;
        local[t].assign((size_t)(r1 - r0 + 2) * gw, Acc{0, 0, 0, 0, 0, 0});
        if (own_cell_only) {      // initialization: the mean of each cell
            for (int cy = r0; cy < r1; cy++)
                for (int y = cy * p.s; y < std::min(p.h, (cy + 1) * p.s); y++)
                    for (int x = 0; x < p.w; x++) {
                        Acc& a = local[t][(size_t)(cy - r0 + 1) * gw + std::min(gw - 1, x / p.s)];
                        const size_t o = (size_t)y * p.w + x;
                        a.l += L[o], a.a += A[o], a.b += B[o], a.x += x, a.y += y, a.n++;
                    }
        } else {
            p.run(r0, r1, L, A, B, local[t].data(), nullptr);
        }
    });
    for (size_t t = 0; t < local.size(); t++) {
        const int64_t base = ((int64_t)begins[t] - 1) * gw;
        for (size_t i = 0; i < local[t].size(); i++) {
            const int64_t k = base + (int64_t)i;
            if (k < 0 || k >= (int64_t)total.size() || local[t][i].n == 0) continue;
            Acc& a = total[k]; const Acc& b = local[t][i];
            a.l += b.l, a.a += b.a, a.b += b.b, a.x += b.x, a.y += b.y, a.n += b.n;
        }
    }
    for (size_t k = 0; k < total.size(); k++) {
        const Acc& a = total[k];
        if (a.n == 0) continue;     // empty clusters keep their centers
        c.L[k] = (uint8_t)((a.l + a.n / 2) / a.n), c.A[k] = (uint8_t)((a.a + a.n / 2) / a.n), c.B[k] = (uint8_t)((a.b + a.n / 2) / a.n);
        c.x[k] = p.o + (int32_t)std::lround((double)p.f * a.x / a.n);
        c.y[k] = p.o + (int32_t)std::lround((double)p.f * a.y / a.n);
    }
}

// ---------------------------------------------------------------- connectivity
struct Run { uint32_t start, label, parent; };

uint32_t find(std::vector<Run>& r, uint32_t i) {
    while (r[i].parent != i) { r[i].parent = r[r[i].parent].parent; i = r[i].parent; }
    return i;
}

// union the runs [q, qe) of a row with the overlapping runs [p, pe) of the previous row that have the same label
void union_rows(std::vector<Run>& runs, uint32_t p, uint32_t pe, uint32_t q, uint32_t qe, uint32_t W) {
    while (p < pe && q < qe) {
        const uint32_t p_end = p + 1 < pe ? runs[p + 1].start : W;
        const uint32_t q_end = q + 1 < qe ? runs[q + 1].start : W;
        if (runs[p].label == runs[q].label) {
            const uint32_t a = find(runs, p), b = find(runs, q);
            if (a != b) runs[std::max(a, b)].parent = std::min(a, b);   // the root is the first run in raster order
        }
        if (p_end <= q_end) p++;
        if (q_end <= p_end) q++;
    }
}

// Rewrites the labels to consecutive ids of 4-connected segments. Components smaller than min_size are merged into
// the adjacent one with the most similar color. Returns the number of segments
uint32_t enforce_connectivity(uint32_t* labels, int H, int W, uint32_t min_size, const Centers& c, int nthreads) {
    // 1. bands of rows in parallel: find the runs of each row and union them inside the band
    const int nb = std::max(1, std::min(nthreads, H / 64));
    std::vector<std::vector<Run>> band_runs(nb);
    std::vector<uint32_t> row_begin(H + 1), band_y0(nb + 1, (uint32_t)H);
    parallel_for(H, nb, [&](int t, int y0, int y1) {
        std::vector<Run>& runs = band_runs[t];
        band_y0[t] = (uint32_t)y0;
        runs.reserve((size_t)(y1 - y0) * W / 8 + 16);
        uint32_t prev = 0;
        for (int y = y0; y < y1; y++) {
            const uint32_t begin = (uint32_t)runs.size();
            row_begin[y] = begin;       // local to the band for now
            const uint32_t* row = labels + (size_t)y * W;
            int x = 0;
            while (x < W) {
                const uint32_t v = row[x];
                const int start = x++;
                while (x < W && row[x] == v) x++;
                runs.push_back({(uint32_t)start, v, (uint32_t)runs.size()});
            }
            if (y > y0) union_rows(runs, prev, begin, begin, (uint32_t)runs.size(), (uint32_t)W);
            prev = begin;
        }
    });
    // 2. concatenate the bands and union across the seams
    std::vector<uint32_t> offset(nb + 1, 0);
    for (int t = 0; t < nb; t++) offset[t + 1] = offset[t] + (uint32_t)band_runs[t].size();
    std::vector<Run> runs(offset[nb]);
    parallel_for(nb, nb, [&](int, int t0, int t1) {
        for (int t = t0; t < t1; t++) {
            const uint32_t o = offset[t];
            for (size_t i = 0; i < band_runs[t].size(); i++) {
                Run r = band_runs[t][i];
                r.parent += o;
                runs[o + i] = r;
            }
            const int y1 = t + 1 < nb ? (int)band_y0[t + 1] : H;
            for (int y = (int)band_y0[t]; y < y1; y++) row_begin[y] += o;
            std::vector<Run>().swap(band_runs[t]);
        }
    });
    row_begin[H] = (uint32_t)runs.size();
    for (int t = 1; t < nb; t++) {
        const int y = (int)band_y0[t];
        union_rows(runs, row_begin[y - 1], row_begin[y], row_begin[y], row_begin[y + 1], (uint32_t)W);
    }
    const uint32_t n_runs = (uint32_t)runs.size();
    std::vector<uint32_t> size(n_runs, 0);
    for (int y = 0; y < H; y++)
        for (uint32_t i = row_begin[y]; i < row_begin[y + 1]; i++) {
            const uint32_t end = i + 1 < row_begin[y + 1] ? runs[i + 1].start : (uint32_t)W;
            size[find(runs, i)] += end - runs[i].start;
        }
    if (min_size > 1) {
        auto color_dist = [&](uint32_t a, uint32_t b) {
            const int dl = (int)c.L[a] - c.L[b], da = (int)c.A[a] - c.A[b], db = (int)c.B[a] - c.B[b];
            return dl * dl + da * da + db * db;
        };
        // a root is the first run of its component in raster order. small components are merged into the
        // component on the left of, above, or on the right of that run
        for (int y = 0; y < H; y++)
            for (uint32_t i = row_begin[y]; i < row_begin[y + 1]; i++) {
                if (runs[i].parent != i) continue;
                if (size[i] >= min_size) continue;
                uint32_t nb[3]; int n_nb = 0;
                if (i > row_begin[y]) nb[n_nb++] = i - 1;
                if (y > 0) {
                    // the run of the previous row that covers the first pixel of this run
                    uint32_t lo = row_begin[y - 1], hi = row_begin[y];
                    while (hi - lo > 1) { const uint32_t mid = (lo + hi) / 2; if (runs[mid].start <= runs[i].start) lo = mid; else hi = mid; }
                    nb[n_nb++] = lo;
                }
                if (i + 1 < row_begin[y + 1]) nb[n_nb++] = i + 1;
                uint32_t target = i; int best = 1 << 30;
                for (int j = 0; j < n_nb; j++) {
                    const uint32_t r = find(runs, nb[j]);
                    if (r == i) continue;
                    const int d = color_dist(runs[r].label, runs[i].label);
                    if (d < best) best = d, target = r;
                }
                if (target == i) continue;
                runs[i].parent = target;
                size[target] += size[i];
            }
        // a small component can remain when all the neighbors of its first run were merged into it.
        // look at the neighbors of every run of such components
        auto covering = [&](int y, uint32_t x) {
            uint32_t lo = row_begin[y], hi = row_begin[y + 1];
            while (hi - lo > 1) { const uint32_t mid = (lo + hi) / 2; if (runs[mid].start <= x) lo = mid; else hi = mid; }
            return lo;
        };
        for (int y = 0; y < H; y++)
            for (uint32_t i = row_begin[y]; i < row_begin[y + 1]; i++) {
                const uint32_t r = find(runs, i);
                if (size[r] >= min_size) continue;
                uint32_t nb[4]; int n_nb = 0;
                if (i > row_begin[y]) nb[n_nb++] = i - 1;
                if (i + 1 < row_begin[y + 1]) nb[n_nb++] = i + 1;
                if (y > 0) nb[n_nb++] = covering(y - 1, runs[i].start);
                if (y + 1 < H) nb[n_nb++] = covering(y + 1, runs[i].start);
                uint32_t target = r; int best = 1 << 30;
                for (int j = 0; j < n_nb; j++) {
                    const uint32_t q = find(runs, nb[j]);
                    if (q == r) continue;
                    const int d = color_dist(runs[q].label, runs[r].label);
                    if (d < best) best = d, target = q;
                }
                if (target == r) continue;
                runs[r].parent = target;
                size[target] += size[r];
            }
    }
    // 3. consecutive ids in raster order of the roots, then fill the rows in parallel
    std::vector<uint32_t> id(n_runs, 0xFFFFFFFFu);
    uint32_t n_segments = 0;
    for (uint32_t i = 0; i < n_runs; i++) {
        const uint32_t r = find(runs, i);
        if (id[r] == 0xFFFFFFFFu) id[r] = n_segments++;
        id[i] = id[r];
    }
    parallel_for(H, nthreads, [&](int, int y0, int y1) {
        for (int y = y0; y < y1; y++) {
            uint32_t* row = labels + (size_t)y * W;
            for (uint32_t i = row_begin[y]; i < row_begin[y + 1]; i++) {
                const uint32_t end = i + 1 < row_begin[y + 1] ? runs[i + 1].start : (uint32_t)W;
                std::fill(row + runs[i].start, row + end, id[i]);
            }
        }
    });
    return n_segments;
}

// ---------------------------------------------------------------- boundary refinement (the pixel moves of ETPS)
// A boundary pixel moves to the segment of a 4-neighbor when that lowers
//   color distance to the segment mean + wpos * squared distance to the segment center + w_b * (number of
//   8-neighbors in another segment)
// and the move keeps its own segment 4-connected (the pixel is a simple point). The means are updated after
// every sweep.
struct Seg { float l, a, b, x, y; int32_t n; };

struct SimpleTable {
    uint8_t ok[256];
    SimpleTable() {
        // bit i: the i-th neighbor on the ring N, NE, E, SE, S, SW, W, NW has the label of the pixel.
        // neighbors on the ring are 4-adjacent to each other; the segment stays connected iff the set bits
        // that are reachable from the pixel (even positions) lie in one run
        for (int m = 0; m < 256; m++) {
            int runs = 0;
            if (m == 255) { ok[m] = 1; continue; }
            for (int i = 0; i < 8; i++) {
                if (!((m >> i) & 1) || ((m >> ((i + 7) & 7)) & 1)) continue;   // i starts a run
                bool even = false;
                for (int j = i; (m >> (j & 7)) & 1; j++) if (!(j & 1)) even = true;
                runs += even;
            }
            ok[m] = runs == 1;
        }
    }
};
const SimpleTable SIMPLE;

struct RefineParams { float wpos, w_b; int min_n; };
struct Delta { float l, a, b, x, y; int32_t n; };   // change of the sums of a segment

// One sweep over the rows [y0, y1) of a label map (h x w), in raster order or reversed. The pixel (y, x) of the
// map is at (o + f * y, o + f * x) in the image; get(y, x, l, a, b) returns its color.
// The statistics of the segments are not changed; the changes of their sums are added to `delta`.
// prev, cur: one bit per pixel (rows of `stride` words), the pixels moved by the previous sweep and by this
// one. Only the pixels next to one of those are examined (all of them if prev is null).
// returns the number of pixels moved
template <class Get>
size_t refine_rows(uint32_t* lab, int h, int w, int y0, int y1, bool backward, const std::vector<Seg>& seg,
                   const RefineParams& rp, int f, int o, Get get, Delta* delta,
                   const uint64_t* prev, uint64_t* cur, size_t stride, const uint8_t* changed) {
    const uint32_t NONE = 0xFFFFFFFFu;
    std::vector<uint64_t> bits((size_t)w / 64 + 2), act((size_t)w / 64 + 2);
    size_t moved = 0;
    for (int yy = y0; yy < y1; yy++) {
        const int y = backward ? y1 - 1 - (yy - y0) : yy;
        uint32_t* row = lab + (size_t)y * w;
        const bool top = y == 0, bottom = y == h - 1;
        // bit x: the pixel may have a 4-neighbor in another segment (exact for the pixels handled with NEON,
        // set for the others and for the pixel that follows a moved one)
        std::fill(bits.begin(), bits.end(), ~(uint64_t)0);
#if defined(__ARM_NEON)
        if (!top && !bottom) {
            const uint32_t *up = row - w, *dn = row + w;
            static const uint8_t weights[16] = {1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128};
            const uint8x16_t vw = vld1q_u8(weights);
            for (int x = 64; x + 64 < w; x += 64) {
                uint64_t word = 0;
                for (int j = 0; j < 64; j += 16) {
                    uint16x4_t q[4];
                    for (int i = 0; i < 4; i++) {
                        const uint32_t* r = row + x + j + 4 * i;
                        const uint32x4_t c = vld1q_u32(r);
                        uint32x4_t e = vandq_u32(vceqq_u32(c, vld1q_u32(r - 1)), vceqq_u32(c, vld1q_u32(r + 1)));
                        e = vandq_u32(e, vandq_u32(vceqq_u32(c, vld1q_u32(up + x + j + 4 * i)), vceqq_u32(c, vld1q_u32(dn + x + j + 4 * i))));
                        q[i] = vmovn_u32(vmvnq_u32(e));
                    }
                    const uint8x16_t m8 = vandq_u8(vcombine_u8(vmovn_u16(vcombine_u16(q[0], q[1])), vmovn_u16(vcombine_u16(q[2], q[3]))), vw);
                    const uint64_t m16 = (uint64_t)vaddv_u8(vget_low_u8(m8)) | ((uint64_t)vaddv_u8(vget_high_u8(m8)) << 8);
                    word |= m16 << j;
                }
                bits[x / 64] = word;
            }
        }
#endif
        const int n_words = (w + 63) / 64;
        if (w % 64) bits[n_words - 1] &= (~(uint64_t)0) >> (64 - w % 64);
        uint64_t* cur_row = cur + (size_t)y * stride;
        if (prev) {
            const uint64_t *p1 = prev + (size_t)y * stride, *p0 = top ? p1 : p1 - stride, *p2 = bottom ? p1 : p1 + stride;
            const uint64_t *c0 = top ? cur_row : cur_row - stride, *c2 = bottom ? cur_row : cur_row + stride;
            for (int i = 0; i < n_words; i++) act[i] = p0[i] | p1[i] | p2[i] | c0[i] | c2[i];
            uint64_t carry = 0, m = act[0];   // the top bit of the previous word
            for (int i = 0; i < n_words; i++) {
                const uint64_t next = i + 1 < n_words ? act[i + 1] : 0;
                act[i] = m | (m << 1) | carry | (m >> 1) | (next << 63);
                carry = m >> 63, m = next;
            }
            if (top || bottom) std::fill(act.begin(), act.end(), ~(uint64_t)0);
            act[0] |= 1;
            act[(w - 1) / 64] |= (uint64_t)1 << ((w - 1) % 64);
        }
        for (int wi = 0; wi < n_words; wi++) {
          const int word_index = backward ? n_words - 1 - wi : wi;
          uint64_t word = bits[word_index];
          while (word) {
            int bit;
            if (backward) { bit = 63 - __builtin_clzll(word); word &= ~((uint64_t)1 << bit); }
            else { bit = __builtin_ctzll(word); word &= word - 1; }
            const int x = word_index * 64 + bit;
            const uint32_t a = row[x];
            // not next to a moved pixel: only if the mean of one of the segments around it has changed
            if (prev && !((act[word_index] >> bit) & 1) &&
                !(changed[a] | changed[row[x - 1]] | changed[row[x + 1]] | changed[row[x - w]] | changed[row[x + w]])) continue;
            const bool left = x == 0, right = x == w - 1;
            const uint32_t n4[4] = {top ? NONE : row[x - w], right ? NONE : row[x + 1],
                                    bottom ? NONE : row[x + w], left ? NONE : row[x - 1]};
            if ((n4[0] == a || top) && (n4[1] == a || right) && (n4[2] == a || bottom) && (n4[3] == a || left)) continue;
            const uint32_t ring[8] = {n4[0], (top || right) ? NONE : row[x - w + 1], n4[1], (bottom || right) ? NONE : row[x + w + 1],
                                      n4[2], (bottom || left) ? NONE : row[x + w - 1], n4[3], (top || left) ? NONE : row[x - w - 1]};
            int mask = 0;
            for (int i = 0; i < 8; i++) mask |= (int)(ring[i] == a) << i;
            if (!SIMPLE.ok[mask]) continue;
            if (seg[a].n <= rp.min_n) continue;
            uint8_t pl, pa, pb;
            get(y, x, pl, pa, pb);
            const float px = (float)(o + f * x), py = (float)(o + f * y);
            auto cost = [&](uint32_t k) {
                const Seg& s = seg[k];
                const float dl = pl - s.l, da = pa - s.a, db = pb - s.b, dx = px - s.x, dy = py - s.y;
                float c = dl * dl + da * da + db * db + rp.wpos * (dx * dx + dy * dy);
                if (rp.w_b > 0) {
                    int other = 0;
                    for (int i = 0; i < 8; i++) other += ring[i] != k && ring[i] != NONE;
                    c += rp.w_b * other;
                }
                return c;
            };
            uint32_t best = a;
            float best_cost = cost(a);
            for (int i = 0; i < 4; i++) {
                const uint32_t k = n4[i];
                if (k == a || k == NONE || (i > 0 && k == n4[0]) || (i > 1 && k == n4[1]) || (i > 2 && k == n4[2])) continue;
                const float c = cost(k);
                if (c < best_cost) best_cost = c, best = k;
            }
            if (best == a) continue;
            row[x] = best;
            cur_row[word_index] |= (uint64_t)1 << bit;
            moved++;
            Delta& da_ = delta[a]; Delta& db_ = delta[best];
            da_.l -= pl, da_.a -= pa, da_.b -= pb, da_.x -= px, da_.y -= py, da_.n--;
            db_.l += pl, db_.a += pa, db_.b += pb, db_.x += px, db_.y += py, db_.n++;
            // the next pixel of the sweep has a new neighbor
            if (!backward && x + 1 < w) {
                if (bit < 63) word |= (uint64_t)1 << (bit + 1); else bits[word_index + 1] |= 1;
                act[(x + 1) / 64] |= (uint64_t)1 << ((x + 1) % 64);
            }
            if (backward && x > 0) {
                if (bit > 0) word |= (uint64_t)1 << (bit - 1); else bits[word_index - 1] |= (uint64_t)1 << 63;
                act[(x - 1) / 64] |= (uint64_t)1 << ((x - 1) % 64);
            }
          }
        }
    }
    return moved;
}

struct Refiner {
    std::vector<Seg> seg;
    std::vector<std::vector<Delta>> delta;     // per band, and one for the seams
    std::vector<uint64_t> act[2];              // the pixels moved by the previous sweep and by the current one
    bool fresh = true;                         // no previous sweep on this map
    std::vector<uint8_t> changed;              // the mean color of the segment moved in the previous sweep
    static constexpr float EPS = 0.25f;        // squared shift of the mean (CIELAB units) that counts as a change
    void start(int h, int w) {
        const size_t stride = (size_t)w / 64 + 2;
        for (auto& a : act) a.assign((size_t)h * stride, 0);
        fresh = true;
    }
    // A sweep over the whole map. Threads work on bands of rows; the two rows on either side of a seam are
    // processed afterwards, so that no thread reads a row another one writes. The means of the segments are
    // updated after the sweep.
    template <class Get>
    size_t sweep(uint32_t* lab, int h, int w, bool backward, const RefineParams& rp, int f, int o, Get get, int nthreads) {
        const size_t stride = (size_t)w / 64 + 2;
        const uint64_t* prev = fresh ? nullptr : act[0].data();
        uint64_t* cur = act[1].data();
        std::vector<size_t> moved(nthreads + 2, 0);
        if (changed.size() != seg.size()) changed.assign(seg.size(), 1);
        const int nb = std::max(1, std::min(nthreads, h / 16));
        if ((int)delta.size() != nb + (nb > 1)) delta.assign(nb + (nb > 1), std::vector<Delta>());
        std::vector<int> bounds(nb + 1);
        for (int t = 0; t <= nb; t++) bounds[t] = (int)((int64_t)h * t / nb);
        parallel_for(nb, nb, [&](int, int t0, int t1) {
            for (int t = t0; t < t1; t++) {
                if (delta[t].empty()) delta[t].assign(seg.size(), Delta{0, 0, 0, 0, 0, 0});
                const int y0 = bounds[t] + (t > 0), y1 = bounds[t + 1] - (t + 1 < nb);
                moved[t] = refine_rows(lab, h, w, y0, y1, backward, seg, rp, f, o, get, delta[t].data(), prev, cur, stride, changed.data());
            }
        });
        if (nb > 1) {
            if (delta[nb].empty()) delta[nb].assign(seg.size(), Delta{0, 0, 0, 0, 0, 0});
            for (int t = 1; t < nb; t++)
                moved[nb] += refine_rows(lab, h, w, bounds[t] - 1, bounds[t] + 1, backward, seg, rp, f, o, get, delta[nb].data(), prev, cur, stride, changed.data());
        }
        parallel_for((int)seg.size(), nthreads, [&](int, int k0, int k1) {
            for (int k = k0; k < k1; k++) {
                Delta d{0, 0, 0, 0, 0, 0};
                bool any = false;
                for (auto& t : delta) {
                    Delta& e = t[k];
                    if (e.n == 0 && e.x == 0 && e.y == 0) continue;
                    d.l += e.l, d.a += e.a, d.b += e.b, d.x += e.x, d.y += e.y, d.n += e.n;
                    e = Delta{0, 0, 0, 0, 0, 0};
                    any = true;
                }
                changed[k] = 0;
                if (!any) continue;
                Seg& s = seg[k];
                const int n = s.n + d.n;
                const Seg old = s;
                if (n > 0) {
                    const float inv = 1.f / n;
                    s.l = (s.l * s.n + d.l) * inv, s.a = (s.a * s.n + d.a) * inv, s.b = (s.b * s.n + d.b) * inv;
                    s.x = (s.x * s.n + d.x) * inv, s.y = (s.y * s.n + d.y) * inv;
                }
                s.n = n;
                const float dl = s.l - old.l, da = s.a - old.a, db = s.b - old.b;
                changed[k] = dl * dl + da * da + db * db > EPS;
            }
        });
        std::swap(act[0], act[1]);
        parallel_for((int)act[1].size(), nthreads, [&](int, int i0, int i1) { std::fill(act[1].begin() + i0, act[1].begin() + i1, 0); });
        fresh = false;
        size_t total = 0;
        for (size_t v : moved) total += v;
        return total;
    }
};

// The levels below the reduction factor f: divided by 2, or by 3
int next_level(int f) { return f % 2 == 0 ? f / 2 : f % 3 == 0 ? f / 3 : 1; }

}  // namespace

// rgb: H * W * 3 uint8. labels: H * W, filled with 0 .. n - 1; every segment is 4-connected. Returns n.
// S: cell size, divisible by the reduction factor f. m, T: compactness and iterations of SLIC. m_ref, w_b:
// compactness of the refinement and weight of the boundary length. n0, nm, n1: sweeps on the reduced image, on each
// intermediate level, and at full resolution; a level stops early when a sweep moves nothing.
// min_size: components of the clustering with fewer pixels (of the full image) are merged.
extern "C" uint32_t crisp_cpu(const uint8_t* rgb, int H, int W, int S, int f, float m, int T, float m_ref, float w_b,
                              int n0, int nm, int n1, uint32_t min_size, int nthreads, uint32_t* labels) {
    // 1. cluster the reduced image
    Centers c;
    c.gh = (H + S - 1) / S, c.gw = (W + S - 1) / S;
    const size_t K = (size_t)c.gh * c.gw;
    c.L.assign(K, 0), c.A.assign(K, 0), c.B.assign(K, 0), c.x.assign(K, 0), c.y.assign(K, 0);
    const int h = (H + f - 1) / f, w = (W + f - 1) / f;
    Pass p;
    p.c = &c, p.h = h, p.w = w, p.s = S / f, p.f = f, p.o = f / 2, p.weight = (m / S) * (m / S);
    p.init();
    std::vector<uint8_t> L((size_t)h * w), A(L.size()), B(L.size());
    parallel_for(h, nthreads, [&](int, int y0, int y1) {
        for (int y = y0; y < y1; y++)
            for (int x = 0; x < w; x++) {
                const size_t i = (size_t)y * w + x;
                block_to_lab(rgb, H, W, f, y, x, L[i], A[i], B[i]);
            }
    });
    fit_iteration(c, p, L.data(), A.data(), B.data(), nthreads, true);
    for (int it = 0; it < T; it++) fit_iteration(c, p, L.data(), A.data(), B.data(), nthreads, false);
    std::vector<uint32_t> bufs[2];      // label maps of the levels above full resolution
    int which = 0;
    if (f > 1) bufs[0].resize(L.size());
    uint32_t* lab = f > 1 ? bufs[0].data() : labels;
    parallel_for(c.gh, nthreads, [&](int, int r0, int r1) { p.run(r0, r1, L.data(), A.data(), B.data(), nullptr, lab); });
    const uint32_t n = enforce_connectivity(lab, h, w, std::max<uint32_t>(1, min_size / (f * f)), c, nthreads);

    // statistics of the segments
    Refiner R;
    R.seg.resize(n);
    {
        std::vector<Acc> acc(n, Acc{0, 0, 0, 0, 0, 0});
        for (int y = 0; y < h; y++)
            for (int x = 0; x < w; x++) {
                const size_t i = (size_t)y * w + x;
                Acc& a = acc[lab[i]];
                a.l += L[i], a.a += A[i], a.b += B[i], a.x += x, a.y += y, a.n++;
            }
        for (uint32_t k = 0; k < n; k++) {
            const Acc& a = acc[k];
            const double inv = 1.0 / std::max<uint64_t>(1, a.n);
            R.seg[k] = Seg{(float)(a.l * inv), (float)(a.a * inv), (float)(a.b * inv),
                           (float)(p.o + f * a.x * inv), (float)(p.o + f * a.y * inv), (int32_t)a.n};
        }
    }

    // 2. refine on the level g (hg x wg); get(y, x, l, a, b) returns the color of a pixel of that level
    auto refine = [&](int g, int hg, int wg, int sweeps, auto get) {
        const RefineParams rp{(m_ref / S) * (m_ref / S), w_b, std::max(1, (S / g) * (S / g) / 16)};
        R.start(hg, wg);
        for (int it = 0; it < sweeps; it++)
            if (!R.sweep(lab, hg, wg, it & 1, rp, g, g / 2, get, nthreads)) break;
    };
    refine(f, h, w, n0, [&](int y, int x, uint8_t& l, uint8_t& a, uint8_t& b) {
        const size_t i = (size_t)y * w + x;
        l = L[i], a = A[i], b = B[i];
    });
    for (int g = f, hg = h, wg = w; g > 1;) {
        // 3. upsample to the next level
        const int g2 = next_level(g), r = g / g2, h2 = (H + g2 - 1) / g2, w2 = (W + g2 - 1) / g2;
        const uint32_t* src = lab;
        if (g2 > 1) { which ^= 1; bufs[which].resize((size_t)h2 * w2); }
        lab = g2 > 1 ? bufs[which].data() : labels;
        parallel_for(h2, nthreads, [&](int, int y0, int y1) {
            for (int y = y0; y < y1; y++) {
                const uint32_t* s = src + (size_t)std::min(hg - 1, y / r) * wg;
                uint32_t* d = lab + (size_t)y * w2;
                for (int x = 0; x < w2; x++) d[x] = s[std::min(wg - 1, x / r)];
            }
        });
        for (auto& s : R.seg) s.n *= r * r;
        g = g2, hg = h2, wg = w2;
        if (g > 1)
            refine(g, hg, wg, nm, [&](int y, int x, uint8_t& l, uint8_t& a, uint8_t& b) { block_to_lab(rgb, H, W, g, y, x, l, a, b); });
        else
            refine(1, H, W, n1, [&](int y, int x, uint8_t& l, uint8_t& a, uint8_t& b) { rgb_to_lab(rgb + ((size_t)y * W + x) * 3, l, a, b); });
    }
    return n;
}
