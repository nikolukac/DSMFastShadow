// GPU part: annual sunlit fraction of a target window inside a larger DSM.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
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
constexpr int kSvoRun = 4; // free cells in a row before a ray tries an octree node again

struct Svo {
    const float* tops = nullptr;          // node heights on the device, level 1 first
    int top = 0;                          // the level with a single node
    int w[kSvoMaxLevels + 1] = {}, h[kSvoMaxLevels + 1] = {};
    unsigned int off[kSvoMaxLevels + 1] = {};
};

static std::vector<float> svo_build(const std::vector<float>& dsm, int gw, int gh, Svo& s)
{
    while ((1 << s.top) < gw || (1 << s.top) < gh) ++s.top;
    size_t total = 0;
    for (int L = 1, w = gw, h = gh; L <= s.top; ++L) {
        w = (w + 1) / 2; h = (h + 1) / 2;
        s.w[L] = w; s.h[L] = h; s.off[L] = (unsigned int)total;
        total += (size_t)w * h;
    }
    std::vector<float> tops(total, std::numeric_limits<float>::lowest());
    for (int y = 0; y < gh; ++y)
        for (int x = 0; x < gw; ++x) {
            float& n = tops[s.off[1] + (x >> 1) + (size_t)(y >> 1) * s.w[1]];
            n = std::max(n, dsm[(size_t)y * gw + x]);
        }
    for (int L = 2; L <= s.top; ++L)
        for (int j = 0; j < s.h[L - 1]; ++j)
            for (int i = 0; i < s.w[L - 1]; ++i) {
                float& n = tops[s.off[L] + (i >> 1) + (size_t)(j >> 1) * s.w[L]];
                n = std::max(n, tops[s.off[L - 1] + i + (size_t)j * s.w[L - 1]]);
            }
    return tops;
}

// Moves a ray from cell (ix, iy) to the next cell it has to test, entered at t: one cell on, then (after kSvoRun free
// cells) over every octree node whose surfaces all stay below the ray, going up a level after each jump and down one
// when a node is not free. tx, ty: t at the cell's next x and y face. Returns false once the ray is above every surface.
__device__ bool svo_step(const Svo& s, int gw, int gh, float zmax, int& ix, int& iy, float& t, float& tx, float& ty,
                         int sx, int sy, float dtx, float dty, float ox, float oy, float oz, float3 d, float dz, int& run)
{
    if (tx < ty) { t = tx; ix += sx; } else { t = ty; iy += sy; }
    tx = (sx > 0 ? ix + 1.0f - ox : ox - ix) * dtx;
    ty = (sy > 0 ? iy + 1.0f - oy : oy - iy) * dty;
    if (dz >= 0.0f && oz + dz * t >= zmax) return false;
    if (++run < kSvoRun) return true;
    bool jumped = false;
    for (int L = 1; L > 0;) {
        if ((unsigned)ix >= (unsigned)gw || (unsigned)iy >= (unsigned)gh) return true;
        const int nx = ix >> L, ny = iy >> L, x0 = nx << L, y0 = ny << L, S = 1 << L;
        const float ex = (sx > 0 ? x0 + S - ox : ox - x0) * dtx; // t at the node's exit faces
        const float ey = (sy > 0 ? y0 + S - oy : oy - y0) * dty;
        const float zmin = oz + dz * (dz >= 0.0f ? t : fminf(ex, ey)); // the ray's lowest point in the node ahead
        if (!(zmin >= s.tops[s.off[L] + nx + ny * s.w[L]])) { --L; continue; }
        jumped = true;
        if (ey <= ex) { t = ey; iy = sy > 0 ? y0 + S : y0 - 1; ix = min(max((int)floorf(ox + t * d.x), x0), x0 + S - 1); }
        else          { t = ex; ix = sx > 0 ? x0 + S : x0 - 1; iy = min(max((int)floorf(oy + t * d.y), y0), y0 + S - 1); }
        tx = (sx > 0 ? ix + 1.0f - ox : ox - ix) * dtx;
        ty = (sy > 0 ? iy + 1.0f - oy : oy - iy) * dty;
        if (L < s.top) ++L;
    }
    if (!jumped) run = 0;
    return true;
}

// One thread per target pixel: cast a ray towards direction d over the DSM (cells along x and y, heights in metres,
// SVO-based traversal) and add `hours` if it is blocked; with `blocked`, also mark the pixel there.
__global__ void trace(const float* __restrict__ dsm, int gw, int gh, int x0, int y0, int tw, int th,
                      float3 d, float cell, float zmax, float hours, float* __restrict__ shaded, Svo svo,
                      unsigned char* __restrict__ blocked)
{
    const int lx = blockIdx.x * blockDim.x + threadIdx.x;
    const int ly = blockIdx.y * blockDim.y + threadIdx.y;
    if (lx >= tw || ly >= th) return;
    const int x = x0 + lx, y = y0 + ly;

    // Start two cells along the ray to avoid self-shadowing on the pixel's own surface.
    const float ox = x + 0.5f + 2.0f * d.x;
    const float oy = y + 0.5f + 2.0f * d.y;
    const float dz = d.z * cell; // metres climbed per cell of path
    const float oz = dsm[(size_t)y * gw + x] + 2.0f * dz;

    int ix = (int)floorf(ox), iy = (int)floorf(oy);
    const int sx = d.x >= 0.0f ? 1 : -1, sy = d.y >= 0.0f ? 1 : -1;
    const float dtx = 1.0f / fmaxf(fabsf(d.x), 1e-8f), dty = 1.0f / fmaxf(fabsf(d.y), 1e-8f);
    float tx = (sx > 0 ? ix + 1.0f - ox : ox - ix) * dtx;
    float ty = (sy > 0 ? iy + 1.0f - oy : oy - iy) * dty;

    for (int run = 0;;) {
        float t;
        if (!svo_step(svo, gw, gh, zmax, ix, iy, t, tx, ty, sx, sy, dtx, dty, ox, oy, oz, d, dz, run)) return;

        const float z = oz + dz * t;
        if ((unsigned)ix >= (unsigned)gw || (unsigned)iy >= (unsigned)gh || z > zmax) return;
        if (dsm[(size_t)iy * gw + ix] - z > kHitEps) {
            shaded[ly * tw + lx] += hours;
            if (blocked) blocked[ly * tw + lx] = 1;
            return;
        }
    }
}

// dsm: gw x gh heights (m), row-major, north up. Target window: (x0, y0, tw, th).
// sun: hourly (azimuth from north clockwise, altitude) in degrees.
// Returns, per target pixel, the fraction of daytime hours in direct sun. With `hourly`, also one band per entry of
// `sun` (tw * th each, band after band): 1 in direct sun, 0 in shade or with the sun below kMinAltitudeDeg; each hour
// uses the ray of its sky sector, so the fraction is the mean of the hourly bands over the daytime hours.
std::vector<float> sunlit_fraction(const std::vector<float>& dsm, int gw, int gh, int x0, int y0, int tw, int th,
                                   float cell, const std::vector<std::pair<float, float>>& sun, std::vector<float>* hourly)
{
    // Bin the daytime hours into sky sectors; each sector is traced once, from its centre.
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

    float zmax = dsm[0];
    for (float z : dsm) zmax = std::max(zmax, z);

    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    printf("GPU: %s\n", prop.name);

    const size_t nGrid = (size_t)gw * gh, nTarget = (size_t)tw * th;
    float *dsm_d, *shaded_d;
    CUDA_CHECK(cudaMalloc(&dsm_d, nGrid * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&shaded_d, nTarget * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(dsm_d, dsm.data(), nGrid * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(shaded_d, 0, nTarget * sizeof(float)));
    Svo svo;
    const std::vector<float> tops = svo_build(dsm, gw, gh, svo);
    float* tops_d;
    CUDA_CHECK(cudaMalloc(&tops_d, tops.size() * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(tops_d, tops.data(), tops.size() * sizeof(float), cudaMemcpyHostToDevice));
    svo.tops = tops_d;

    // with `hourly`: which target pixels each traced sector blocks
    unsigned char* blocked_d = nullptr;
    std::vector<int> slot(nAz * nAlt, -1);
    std::vector<std::vector<unsigned char>> blocked;
    if (hourly) CUDA_CHECK(cudaMalloc(&blocked_d, nTarget));

    const dim3 block(16, 16), grid((tw + 15) / 16, (th + 15) / 16);
    const float rad = 3.14159265f / 180.0f;
    int sectors = 0;
    for (int i = 0; i < nAz; ++i)
        for (int j = 0; j < nAlt; ++j) {
            if (hours[i * nAlt + j] == 0.0f) continue;
            const float az = (i + 0.5f) * kSectorDeg * rad, alt = (j + 0.5f) * kSectorDeg * rad;
            const float3 d = make_float3(cosf(alt) * sinf(az), -cosf(alt) * cosf(az), sinf(alt)); // x east, y south
            if (hourly) CUDA_CHECK(cudaMemset(blocked_d, 0, nTarget));
            trace<<<grid, block>>>(dsm_d, gw, gh, x0, y0, tw, th, d, cell, zmax, hours[i * nAlt + j], shaded_d, svo, blocked_d);
            CUDA_CHECK(cudaGetLastError());
            if (hourly) {
                slot[i * nAlt + j] = (int)blocked.size();
                blocked.emplace_back(nTarget);
                CUDA_CHECK(cudaMemcpy(blocked.back().data(), blocked_d, nTarget, cudaMemcpyDeviceToHost));
            }
            ++sectors;
        }
    CUDA_CHECK(cudaDeviceSynchronize());
    printf("Traced %d sky sectors (%g daytime hours)\n", sectors, daytime);

    std::vector<float> lit(nTarget);
    CUDA_CHECK(cudaMemcpy(lit.data(), shaded_d, nTarget * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(dsm_d));
    CUDA_CHECK(cudaFree(shaded_d));
    CUDA_CHECK(cudaFree(tops_d));
    if (blocked_d) CUDA_CHECK(cudaFree(blocked_d));
    for (float& v : lit) v = daytime > 0.0f ? 1.0f - v / daytime : 0.0f;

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
