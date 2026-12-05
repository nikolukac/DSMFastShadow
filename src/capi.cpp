// C interface of the FastShadowGPU library (fastshadow.dll / libfastshadow.so), for Python's ctypes
// (python/fastshadowgpu.py: Scene). The same GPU code as the command-line program, without the GeoTIFF I/O.
#include <algorithm>
#include <cstring>

#include "fastshadow.h"

#ifdef _WIN32
#define FSG_API extern "C" __declspec(dllexport)
#else
#define FSG_API extern "C" __attribute__((visibility("default")))
#endif

// Uploads a height grid (gw x gh float32, row-major, north up, metres) to the GPU and builds its octree. Returns a
// handle, or nullptr if the grid is too large or does not fit into the free GPU memory.
FSG_API void* fsg_scene_create(const float* dsm, int gw, int gh)
{
    g_quiet = true;
    const size_t cells = (size_t)gw * gh;
    if (!dsm || gw < 1 || gh < 1 || cells >> 32 || gw > (1 << 30) || gh > (1 << 30)) return nullptr;
    if (!gpu_fits(cells * sizeof(float) * 3 / 2 + ((size_t)64 << 20))) return nullptr; // heights + octree + margin
    return scene_upload(dsm, gw, gh);
}

FSG_API void fsg_scene_free(void* scene)
{
    if (scene) scene_free((Scene*)scene);
}

// The sunlit fraction of the window (x0, y0, tw, th) of the scene, cell size `cell` (m), at lon, lat (degrees), over
// days day0..day1 (1-365) and hours hour0..hour1 (0-23, local time of UTC offset tz). sunlit: tw * th floats. hourly:
// null, or (day1 - day0 + 1) * (hour1 - hour0 + 1) bands of tw * th floats. Returns 0, or 1 for invalid arguments and
// 2 if the result buffers do not fit into the free GPU memory.
FSG_API int fsg_sunlit(void* scene, int x0, int y0, int tw, int th, float cell, float lon, float lat,
                       int day0, int day1, int hour0, int hour1, double tz, float* sunlit, float* hourly)
{
    const Scene* s = (const Scene*)scene;
    if (!s || !sunlit || tw < 1 || th < 1 || x0 < 0 || y0 < 0 || x0 + tw > scene_width(s) || y0 + th > scene_height(s) ||
        !(cell > 0.0f) || day0 < 1 || day1 > 365 || day0 > day1 || hour0 < 0 || hour1 > 23 || hour0 > hour1)
        return 1;
    const size_t n = (size_t)tw * th;
    if (!gpu_fits(n * (sizeof(float) + (hourly ? 18 : 0)) + ((size_t)16 << 20))) return 2;
    // float lon, lat as in the program, so that both give the same sun positions
    const std::vector<std::pair<float, float>> sun = sun_positions(lon, lat, kYear, window_hours(day0, day1, hour0, hour1, tz));
    std::vector<float> bands;
    const std::vector<float> lit = sunlit_fraction(*s, x0, y0, tw, th, cell, sun, hourly ? &bands : nullptr);
    std::memcpy(sunlit, lit.data(), n * sizeof(float));
    if (hourly) std::memcpy(hourly, bands.data(), bands.size() * sizeof(float));
    return 0;
}
