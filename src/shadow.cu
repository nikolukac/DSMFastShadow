// GPU part: annual sunlit fraction of a target window inside a larger DSM.
#include <algorithm>
#include <cmath>
#include <cfloat>
#include <cstdio>
#include <cstdlib>
#include <utility>
#include <vector>

#include <cuda_runtime.h>

#define CUDA_CHECK(call)                                                          \
    do {                                                                          \
        cudaError_t e = (call);                                                   \
        if (e != cudaSuccess) {                                                   \
            fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e),    \
                    __FILE__, __LINE__);                                          \
            exit(1);                                                              \
        }                                                                         \
    } while (0)

constexpr float kSectorDeg = 5.0f;     // sky sector size (azimuth and altitude)
constexpr float kMinAltitudeDeg = 1.0f; // lower sun counts as night
constexpr float kHitEps = 0.01f;       // m, a ray is blocked if the surface is this much above it

// Sparse voxel octree (SVO) of the DSM for the ray casting. A DSM column is solid from the ground up to its surface,
// so an octree node is empty above the highest surface in its footprint: each node is stored as that height, and the
// nodes of a level form a grid (level L: nodes of 2^L x 2^L cells; level `top`: one node).
constexpr int kSvoMaxLevels = 16;
constexpr int kSvoRun = 16; // free cells in a row before a ray tries an octree node again (fastest of 1-64)

struct Svo {
    const float* tops = nullptr;          // node heights on the device, level 1 first
    int top = 0;                          // the level with a single node
    int w[kSvoMaxLevels + 1] = {}, h[kSvoMaxLevels + 1] = {};
    unsigned int off[kSvoMaxLevels + 1] = {};
};

// One level of the octree from the level below (level 0: the DSM, sw x sh): each node is the highest of its children.
__global__ void svo_level(const float* __restrict__ src, int sw, int sh, float* __restrict__ dst, int dw, int dh)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x, j = blockIdx.y * blockDim.y + threadIdx.y;
    if (i >= dw || j >= dh) return;
    float m = -FLT_MAX;
    for (int y = 2 * j; y < min(2 * j + 2, sh); ++y)
        for (int x = 2 * i; x < min(2 * i + 2, sw); ++x) m = fmaxf(m, src[(size_t)y * sw + x]);
    dst[(size_t)j * dw + i] = m;
}

// Builds the octree of the DSM on the device (dsm_d: gw x gh) into tops_d. Returns the highest surface (the top node).
static float svo_build(const float* dsm_d, int gw, int gh, Svo& s, float*& tops_d)
{
    s.top = 1;
    while ((1 << s.top) < gw || (1 << s.top) < gh) ++s.top;
    size_t total = 0;
    for (int L = 1, w = gw, h = gh; L <= s.top; ++L) {
        w = (w + 1) / 2; h = (h + 1) / 2;
        s.w[L] = w; s.h[L] = h; s.off[L] = (unsigned int)total;
        total += (size_t)w * h;
    }
    CUDA_CHECK(cudaMalloc(&tops_d, total * sizeof(float)));
    for (int L = 1; L <= s.top; ++L)
        svo_level<<<dim3((s.w[L] + 15) / 16, (s.h[L] + 15) / 16), dim3(16, 16)>>>(
            L == 1 ? dsm_d : tops_d + s.off[L - 1], L == 1 ? gw : s.w[L - 1], L == 1 ? gh : s.h[L - 1],
            tops_d + s.off[L], s.w[L], s.h[L]);
    CUDA_CHECK(cudaGetLastError());
    s.tops = tops_d;
    float zmax;
    CUDA_CHECK(cudaMemcpy(&zmax, tops_d + s.off[s.top], sizeof(float), cudaMemcpyDeviceToHost));
    return zmax;
}

// The sunlit fraction from the shaded hours, in place.
__global__ void sunlit(float* __restrict__ v, size_t n, float daytime)
{
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) v[i] = daytime > 0.0f ? 1.0f - v[i] / daytime : 0.0f;
}

// Starts CUDA (creating its context takes about 0.08 s), so that this can overlap the reading of the tiles.
void gpu_init()
{
    CUDA_CHECK(cudaFree(0));
}

// Moves a ray from cell (ix, iy) to the next cell it has to test, entered at t: one cell on, then (after kSvoRun free
// cells) over every octree node whose surfaces all stay below the ray, going up a level after each jump and down one
// when a node is not free. tx, ty: t at the cell's next x and y face. Returns false once the ray is above every surface.
__device__ bool svo_step(const Svo& s, int gw, int gh, float zmax, int& ix, int& iy, float& t, float& tx, float& ty,
                         int sx, int sy, float dtx, float dty, float ox, float oy, float oz, float3 d, float dz, int& run)
{
    if (tx < ty) { t = tx; ix += sx; tx = (sx > 0 ? ix + 1.0f - ox : ox - ix) * dtx; }
    else         { t = ty; iy += sy; ty = (sy > 0 ? iy + 1.0f - oy : oy - iy) * dty; }
    if (oz + dz * t >= zmax) return false; // dz > 0: the line rises (the lowest sector's sun is at 2.5 degrees)
    if (++run < kSvoRun) return true;
    bool jumped = false;
    for (int L = 1; L > 0;) {
        if ((unsigned)ix >= (unsigned)gw || (unsigned)iy >= (unsigned)gh) break;
        const int nx = ix >> L, ny = iy >> L; // the node of level L ahead; the line's lowest point in it is at t
        if (!(oz + dz * t >= s.tops[s.off[L] + nx + ny * ((gw + (1 << L) - 1) >> L)])) { --L; continue; }
        const int S = 1 << L, x0 = nx << L, y0 = ny << L; // the node stays below the line: jump to its exit
        const float ex = (sx > 0 ? x0 + S - ox : ox - x0) * dtx;
        const float ey = (sy > 0 ? y0 + S - oy : oy - y0) * dty;
        jumped = true;
        if (ey <= ex) { t = ey; iy = sy > 0 ? y0 + S : y0 - 1; ix = min(max((int)floorf(ox + t * d.x), x0), x0 + S - 1); }
        else          { t = ex; ix = sx > 0 ? x0 + S : x0 - 1; iy = min(max((int)floorf(oy + t * d.y), y0), y0 + S - 1); }
        if (L < s.top) ++L;
    }
    if (!jumped) { run = 0; return true; }
    tx = (sx > 0 ? ix + 1.0f - ox : ox - ix) * dtx;
    ty = (sy > 0 ? iy + 1.0f - oy : oy - iy) * dty;
    return true;
}

// The sky sectors the sun visits in one azimuth column, by altitude (ascending).
constexpr int kMaxAlt = 18; // 90 / kSectorDeg
struct Column {
    int n = 0;
    float tan_alt[kMaxAlt];     // tangent of the sector-centre altitude
    float start[kMaxAlt];       // where the sector's sun ray starts: two cells along it, 2 cos(altitude) cells out
    float hours[kMaxAlt];       // the sector's hours
};

// One horizontal ray along the column's azimuth (d: unit vector in x, y) finds, for pixel (x, y), which sectors of the
// column are below its horizon there: a sector's sun is blocked when a surface rises kHitEps above the line from the
// pixel at the sun's slope. As a sun ray, that line starts two cells out along the sun's direction (to avoid
// self-shadowing on the pixel's own surface): the cells nearer than the lowest sun's start are tested for each sector
// that starts before them; beyond, the ray is the SVO traversal of the line of the lowest sector not yet blocked, which
// moves up a sector at every surface above it (only the sectors' slopes matter, not the exact horizon, so the ray
// jumps over more nodes), and it ends when the highest sector is blocked or the line is above all surfaces.
// Returns the shaded sectors (bit k: sector k of the column).
__device__ unsigned int horizon_mask(const float* __restrict__ dsm, int gw, int gh, int x, int y, float3 d, float cell,
                                     float zmax, const Column& col, const Svo& svo)
{
    const float ox = x + 0.5f, oy = y + 0.5f;            // the line starts at the pixel centre ...
    const float oz = dsm[(size_t)y * gw + x] + kHitEps;   // ... kHitEps above the surface
    int kb = 0;                                           // sectors 0 .. kb - 1 are below a far surface
    float line = col.tan_alt[0] * cell;                   // the slope of sector kb's line, metres per cell
    const float near_end = col.start[0];                  // the lowest sun starts farthest out
    unsigned int mask = 0;                                // sectors shaded by a cell nearer than near_end

    const float s0 = col.start[col.n - 1];                // the highest sun starts nearest
    int ix = (int)floorf(ox + s0 * d.x), iy = (int)floorf(oy + s0 * d.y);
    const int sx = d.x >= 0.0f ? 1 : -1, sy = d.y >= 0.0f ? 1 : -1;
    const float dtx = 1.0f / fmaxf(fabsf(d.x), 1e-8f), dty = 1.0f / fmaxf(fabsf(d.y), 1e-8f);
    float tx = (sx > 0 ? ix + 1.0f - ox : ox - ix) * dtx;
    float ty = (sy > 0 ? iy + 1.0f - oy : oy - iy) * dty;

    for (int run = 0;;) {
        float t; // cells from the pixel centre
        if (!svo_step(svo, gw, gh, zmax, ix, iy, t, tx, ty, sx, sy, dtx, dty, ox, oy, oz, d, line, run)) break;
        if ((unsigned)ix >= (unsigned)gw || (unsigned)iy >= (unsigned)gh) break;
        const float h = dsm[(size_t)iy * gw + ix];
        if (t <= near_end) {                              // a near cell: only the suns that start before it see it
            for (int k = 0; k < col.n; ++k)
                if (t > col.start[k] && h - (oz + col.tan_alt[k] * cell * t) > 0.0f) mask |= 1u << k;
        }
        else if (h - (oz + line * t) > 0.0f) {            // the surface blocks sector kb: move up to the next free one
            do ++kb; while (kb < col.n && h - (oz + col.tan_alt[kb] * cell * t) > 0.0f);
            if (kb == col.n) break;                       // every sun of the column is blocked
            line = col.tan_alt[kb] * cell;
        }
    }
    return mask | ((1u << kb) - 1u);
}

// One thread per target pixel: its horizon mask for the column, and the shaded hours. With `blocked` (n * tw * th
// bytes), the shaded sectors are also marked per pixel.
// pass 0: every pixel. Checkerboard (--checkerboard): pass 1 the "black" pixels ((lx + ly) even), which also store
// their shaded-sector masks in `masks`; pass 2 the "white" pixels, which take the mask of their four (black)
// neighbours when all four agree and cast their own ray otherwise.
__global__ void horizon(const float* __restrict__ dsm, int gw, int gh, int x0, int y0, int tw, int th,
                        float3 d, float cell, float zmax, Column col, float* __restrict__ shaded, Svo svo,
                        unsigned char* __restrict__ blocked, int pass, unsigned int* __restrict__ masks)
{
    const int gx = blockIdx.x * blockDim.x + threadIdx.x;
    const int ly = blockIdx.y * blockDim.y + threadIdx.y;
    const int lx = pass == 0 ? gx : 2 * gx + ((ly + (pass == 2)) & 1);
    if (lx >= tw || ly >= th) return;
    const int x = x0 + lx, y = y0 + ly;
    const size_t p = (size_t)ly * tw + lx, n_target = (size_t)tw * th;

    unsigned int mask = 0; // the shaded sectors (bit k: sector k of the column)
    bool known = false;
    if (pass == 2 && lx > 0 && lx + 1 < tw && ly > 0 && ly + 1 < th) {
        const unsigned int m = masks[p - 1];
        known = masks[p + 1] == m && masks[p - tw] == m && masks[p + tw] == m;
        if (known) mask = m;
    }
    if (!known) mask = horizon_mask(dsm, gw, gh, x, y, d, cell, zmax, col, svo);
    if (pass == 1) masks[p] = mask;
    if (!mask) return;
    float sh = 0.0f;
    for (int k = 0; k < col.n; ++k)
        if ((mask >> k) & 1u) {
            sh += col.hours[k];
            if (blocked) blocked[k * n_target + p] = 1;
        }
    shaded[p] += sh;
}

// dsm: gw x gh heights (m), row-major, north up. Target window: (x0, y0, tw, th).
// sun: hourly (azimuth from north clockwise, altitude) in degrees.
// Returns, per target pixel, the fraction of daytime hours in direct sun. With `hourly`, also one band per entry of
// `sun` (tw * th each, band after band): 1 in direct sun, 0 in shade or with the sun below kMinAltitudeDeg; each hour
// uses the ray of its sky sector, so the fraction is the mean of the hourly bands over the daytime hours.
// checkerboard: half the pixels take their four neighbours' result when the four agree (faster, approximate).
std::vector<float> sunlit_fraction(const std::vector<float>& dsm, int gw, int gh, int x0, int y0, int tw, int th,
                                   float cell, const std::vector<std::pair<float, float>>& sun, std::vector<float>* hourly,
                                   bool checkerboard)
{
    // Bin the daytime hours into sky sectors; each sector's sun is at its centre. Each azimuth column of sectors is
    // traced once, by its horizon.
    const int nAz = (int)(360.0f / kSectorDeg), nAlt = (int)(90.0f / kSectorDeg);
    std::vector<float> hours(nAz * nAlt, 0.0f);
    std::vector<int> sector_of(sun.size(), -1); // the sector of each daytime hour
    float daytime = 0.0f;
    for (size_t k = 0; k < sun.size(); ++k) {
        const auto& [az, alt] = sun[k];
        if (alt < kMinAltitudeDeg) continue;
        int i = (int)(az / kSectorDeg) % nAz, j = std::min((int)(alt / kSectorDeg), nAlt - 1);
        hours[i * nAlt + j] += 1.0f;
        daytime += 1.0f;
        sector_of[k] = i * nAlt + j;
    }

    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    printf("GPU: %s\n", prop.name);

    const size_t nGrid = (size_t)gw * gh, nTarget = (size_t)tw * th;
    float *dsm_d, *shaded_d, *tops_d;
    CUDA_CHECK(cudaMalloc(&dsm_d, nGrid * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&shaded_d, nTarget * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(dsm_d, dsm.data(), nGrid * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(shaded_d, 0, nTarget * sizeof(float)));
    Svo svo;
    const float zmax = svo_build(dsm_d, gw, gh, svo, tops_d); // the octree, and the highest surface

    // with `hourly`: which target pixels each sector blocks
    unsigned char* blocked_d = nullptr;
    std::vector<int> slot(nAz * nAlt, -1);
    std::vector<std::vector<unsigned char>> blocked;
    if (hourly) CUDA_CHECK(cudaMalloc(&blocked_d, kMaxAlt * nTarget));

    // with the checkerboard: the shaded-sector masks of the black pixels
    unsigned int* masks_d = nullptr;
    if (checkerboard) CUDA_CHECK(cudaMalloc(&masks_d, nTarget * sizeof(unsigned int)));

    // one horizon ray per azimuth column the sun visits, for all its sectors
    // 8 x 16 pixels per block, so that a warp is 8 x 4 pixels: its rays walk closer together than in a 16 x 2 warp
    const dim3 block(8, 16), grid((tw + 7) / 8, (th + 15) / 16), half((tw + 15) / 16, (th + 15) / 16);
    const float rad = 3.14159265f / 180.0f;
    int sectors = 0, columns = 0;
    for (int i = 0; i < nAz; ++i) {
        Column col;
        int js[kMaxAlt];
        for (int j = 0; j < nAlt; ++j)
            if (hours[i * nAlt + j] > 0.0f) {
                js[col.n] = j;
                col.tan_alt[col.n] = tanf((j + 0.5f) * kSectorDeg * rad);
                col.start[col.n] = 2.0f * cosf((j + 0.5f) * kSectorDeg * rad);
                col.hours[col.n++] = hours[i * nAlt + j];
            }
        if (col.n == 0) continue;
        const float az = (i + 0.5f) * kSectorDeg * rad;
        const float3 d = make_float3(sinf(az), -cosf(az), 0.0f); // x east, y south
        if (hourly) CUDA_CHECK(cudaMemset(blocked_d, 0, col.n * nTarget));
        if (!checkerboard)
            horizon<<<grid, block>>>(dsm_d, gw, gh, x0, y0, tw, th, d, cell, zmax, col, shaded_d, svo, blocked_d, 0, nullptr);
        else {
            horizon<<<half, block>>>(dsm_d, gw, gh, x0, y0, tw, th, d, cell, zmax, col, shaded_d, svo, blocked_d, 1, masks_d);
            horizon<<<half, block>>>(dsm_d, gw, gh, x0, y0, tw, th, d, cell, zmax, col, shaded_d, svo, blocked_d, 2, masks_d);
        }
        CUDA_CHECK(cudaGetLastError());
        if (hourly)
            for (int k = 0; k < col.n; ++k) {
                slot[i * nAlt + js[k]] = (int)blocked.size();
                blocked.emplace_back(nTarget);
                CUDA_CHECK(cudaMemcpy(blocked.back().data(), blocked_d + k * nTarget, nTarget, cudaMemcpyDeviceToHost));
            }
        sectors += col.n;
        ++columns;
    }
    sunlit<<<(unsigned int)((nTarget + 255) / 256), 256>>>(shaded_d, nTarget, daytime);
    CUDA_CHECK(cudaGetLastError());
    std::vector<float> lit(nTarget); // allocated while the GPU works
    CUDA_CHECK(cudaDeviceSynchronize());
    printf("Traced %d azimuths for %d sky sectors (%g daytime hours)\n", columns, sectors, daytime);

    CUDA_CHECK(cudaMemcpy(lit.data(), shaded_d, nTarget * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(dsm_d));
    CUDA_CHECK(cudaFree(shaded_d));
    CUDA_CHECK(cudaFree(tops_d));
    if (blocked_d) CUDA_CHECK(cudaFree(blocked_d));
    if (masks_d) CUDA_CHECK(cudaFree(masks_d));

    if (hourly) {
        hourly->assign(sun.size() * nTarget, 0.0f);
        for (size_t k = 0; k < sun.size(); ++k) {
            if (sector_of[k] < 0) continue; // night
            const std::vector<unsigned char>& b = blocked[slot[sector_of[k]]];
            float* band = hourly->data() + k * nTarget;
            for (size_t p = 0; p < nTarget; ++p) band[p] = b[p] ? 0.0f : 1.0f;
        }
    }
    return lit;
}
