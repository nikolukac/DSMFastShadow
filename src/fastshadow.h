// FastShadowGPU core, shared by the command-line program (main.cpp) and the library for Python (capi.cpp).
#pragma once
#include <cstddef>
#include <utility>
#include <vector>

// ---- GPU part (shadow.cu)
struct Scene; // the mosaic and its octree on the GPU

// dsm: gw x gh heights (m), row-major, north up. Uploads them and builds the octree.
Scene* scene_upload(const float* dsm, int gw, int gh);
void scene_free(Scene* s);
int scene_width(const Scene* s);
int scene_height(const Scene* s);

// Target window (x0, y0, tw, th) of the scene, cell size in m. sun: hourly (azimuth from north clockwise, altitude) in
// degrees. Returns per target pixel the fraction of daytime hours in direct sun; with `hourly`, also one band per entry
// of `sun` (tw * th each): 1 in direct sun, 0 in shade or with the sun below 1 degree.
std::vector<float> sunlit_fraction(const Scene& scene, int x0, int y0, int tw, int th, float cell,
                                   const std::vector<std::pair<float, float>>& sun, std::vector<float>* hourly);

void gpu_init();                     // starts CUDA
void gpu_done();                     // shuts CUDA down
bool gpu_fits(std::size_t bytes);    // whether the GPU has this much free memory
extern bool g_quiet;                 // no progress lines on stdout (the library sets it)

// ---- Sun position (sun.cpp)
constexpr int kYear = 2026;

// The hours of a window as hours since 1 January 00:00 UTC of kYear: days day0..day1 (1-365) and, on each of them, the
// hours hour0..hour1 (0-23, local time of UTC offset tz).
std::vector<double> window_hours(int day0, int day1, int hour0, int hour1, double tz);

// Sun (azimuth from north clockwise, altitude) in degrees at the given hours of `year`, with the PSA algorithm.
std::vector<std::pair<float, float>> sun_positions(double lon, double lat, int year, const std::vector<double>& hours);
