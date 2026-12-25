# FastShadowGPU

[![Version](https://img.shields.io/badge/version-1.1-blue)](https://github.com/nikolukac/DSMFastShadow/releases/tag/v1.1)
[![License](https://img.shields.io/badge/license-PolyForm%20Noncommercial%201.0.0-lightgrey)](LICENSE)
[![CUDA](https://img.shields.io/badge/CUDA-12-76B900?logo=nvidia&logoColor=white)](https://developer.nvidia.com/cuda-toolkit)
![C++17](https://img.shields.io/badge/C%2B%2B-17-00599C?logo=cplusplus)
[![Python](https://img.shields.io/badge/Python-3-3776AB?logo=python&logoColor=white)](python/fastshadowgpu.py)

[![DOI Remote Sensing 2026](https://img.shields.io/badge/DOI-10.3390%2Frs18173044-blue)](https://doi.org/10.3390/rs18173044)
[![DOI ICRERA 2025](https://img.shields.io/badge/DOI-10.1109%2FICRERA66237.2025.11284254-blue)](https://doi.org/10.1109/ICRERA66237.2025.11284254)

**Version 1.1**

GPU-accelerated shadowing over high-resolution digital surface models (DSMs), with rays cast
through a sparse voxel octree (SVO) of the heights. For a target tile (or several),
FastShadowGPU computes the fraction of daytime hours in which each pixel gets direct sun, with
the neighbouring tiles as shadow casters: over a whole year by default, or over chosen days and
hours, optionally with one band per hour.

![Example input and output](example/preview.avif)

*The example's target tile at full resolution (2000 × 2000 pixels of 0.5 m):
heights above ground and the annual sunlit fraction, with the eight neighbouring tiles as shadow
casters.*

## How it works

1. All GeoTIFF tiles in a folder are decoded in parallel into one height grid (the mosaic),
   while CUDA starts; the octree below is built on the GPU.
2. Hourly sun positions (one year, or the chosen days and hours) are computed for the given
   longitude and latitude with the PSA algorithm (Blanco-Muriel et al., *Solar Energy* 70(5), 2001).
3. Daytime hours (sun at least 1° above the horizon) are binned into 5° × 5° sky sectors.
4. For every azimuth the sun visits, each pixel of the target tile finds which of that
   azimuth's sectors are blocked: a sector's sun (the sector centre) is blocked when a surface
   of the whole mosaic rises above the line from the pixel at the sun's slope. The pixel is
   shaded for all hours of the blocked sectors.
5. The output is `1 - shaded hours / daytime hours`.

Each azimuth is one CUDA kernel launch with one thread per target pixel, which casts one
horizontal ray through a sparse voxel octree (SVO) of the height grid. Each octree node stores
the highest surface in its footprint. The ray follows the slope of the lowest sun of the
azimuth not yet blocked and moves up a sector at every surface that blocks it (only the
sectors' slopes matter, not the exact horizon), so it jumps over every node that stays below
that line and tests cells one by one only near surfaces; it ends as soon as the azimuth's
highest sun is blocked or nothing ahead can rise above the line. In the example, 4,337
daytime hours collapse into 264 sectors in 47 azimuths.

## Build

You need an NVIDIA GPU with the CUDA Toolkit, CMake 3.24 or newer, a C++17 compiler,
libtiff and zlib.

Windows (Visual Studio 2022, libtiff and zlib from [vcpkg](https://vcpkg.io) via `vcpkg.json`):

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_TOOLCHAIN_FILE=<vcpkg root>/scripts/buildsystems/vcpkg.cmake
cmake --build build --config Release
```

(`CMAKE_BUILD_TYPE` matters with single-configuration generators such as Ninja, where
`--config` is ignored.)

Linux:

```bash
sudo apt install libtiff-dev zlib1g-dev
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
```

The build makes the program `FastShadowGPU` and the library `fastshadow` (`fastshadow.dll`,
`libfastshadow.so` on Linux) for the Python module. The code is built for the GPU in the build
machine. For another GPU, add for example `-DCMAKE_CUDA_ARCHITECTURES=86`. Tested on Windows 11
with CUDA 12.6 and Visual Studio 2022.

## Usage

```
FastShadowGPU <tiles_dir> <target_tile>[,<target_tile>...] <lon> <lat> [output]
              [--start-day D] [--end-day D] [--start-hour H] [--end-hour H] [--timezone UTC_OFFSET] [--hourly]
```

| Argument | Meaning |
|---|---|
| `tiles_dir` | Folder with the target tile and its neighbours: single-band float32 GeoTIFFs, north up, same square pixel size, heights in metres |
| `target_tile` | File name of the tile to compute; several, comma-separated, or `"*"` for every tile in the folder |
| `lon`, `lat` | Longitude and latitude of the site in degrees, for the sun path |
| `output` | Output file, by default `<target>_sunlit.tif` in the current folder; with a comma list or `"*"`, the folder (created if needed) for their `<target>_sunlit.tif` files |
| `--start-day`, `--end-day` | First and last day of the year, 1–365 (default 1 and 365) |
| `--start-hour`, `--end-hour` | First and last hour of each of these days, 0–23 (default 0 and 23) |
| `--timezone` | UTC offset of these hours, e.g. `1` for CET (default `0`, UTC) |
| `--hourly` | Also write one band per hour of the window |
| `--version` | Print the version and exit |

The output is a float32 GeoTIFF on the grid and in the CRS of the target tile, DEFLATE-compressed
at zlib's fastest level (files 3-12 % larger than at the default level). Band 1 is
the fraction of the window's daytime hours (sun at least 1° above the horizon) in direct
sun: 1 means direct sun in every daytime hour, 0 shade in all of them. With `--hourly`,
bands 2, 3, ... hold the hours of the window in order (day by day, hour by hour), named
`day D hour HH`: 1 for direct sun, 0 for shade or the sun below 1°. Each hour uses the test
of its sky sector, so band 1 is the mean of the hourly bands over the daytime hours. The
hourly bands are stored only on request: for a whole year they would be 8,760 bands.

Several targets are computed in one run on the same mosaic: the tiles are read, uploaded to
the GPU and indexed once, and each result is written while the next target is computed. Each
target gets exactly the result of a run of its own on the same folder.

## Example

`example/tiles` holds nine 1 km × 1 km tiles (2000 × 2000 pixels of 0.5 m) of the centre
of Maribor, Slovenia, in EPSG:3794. They are normalised DSMs (heights above ground)
derived from Slovenian national airborne LiDAR data, with heights rounded to 1 cm to keep
the repository small. The target is the middle tile.

```bash
build/Release/FastShadowGPU example/tiles nDMP_549_157.tif 15.6459 46.5547
```

(On Linux the executable is `build/FastShadowGPU`.)

```
9 tiles, mosaic 6000 x 6000 px, pixel 0.5 m; target nDMP_549_157.tif (2000 x 2000) at (2000, 2000)
GPU: NVIDIA GeForce RTX 4090
Traced 47 azimuths for 264 sky sectors (4337 daytime hours)
Shadowing: 0.04 s
Wrote nDMP_549_157_sunlit.tif
```

"Shadowing" is the GPU part; the whole run, with reading the nine tiles, starting CUDA and
writing the result, takes about 0.17 s on an RTX 4090.

All nine tiles in one run, into the folder `sunlit/`:

```bash
build/Release/FastShadowGPU example/tiles "*" 15.6459 46.5547 sunlit
```

This takes 0.35 s, against 1.7 s for nine separate runs: about 0.04 s per tile.

The summer solstice from 4:00 to 21:00 CET, with one band per hour:

```bash
build/Release/FastShadowGPU example/tiles nDMP_549_157.tif 15.6459 46.5547 solstice.tif \
    --start-day 172 --end-day 172 --start-hour 4 --end-hour 21 --timezone 1 --hourly
```

```
9 tiles, mosaic 6000 x 6000 px, pixel 0.5 m; target nDMP_549_157.tif (2000 x 2000) at (2000, 2000)
Window: days 172-172, hours 04-21 (UTC+1), 18 hours, one band per hour
GPU: NVIDIA GeForce RTX 4090
Traced 15 azimuths for 15 sky sectors (15 daytime hours)
Shadowing: 0.09 s
Wrote solstice.tif
```

`solstice.tif` has 19 bands: the sunlit fraction of the 15 daytime hours (0.63 on average
over the tile) and the 18 hours from 4:00 to 21:00.

## Python

`python/fastshadowgpu.py` works in two ways:

- `sunlit()` from GeoTIFF tiles, by running the program; it keeps the georeferencing.
- `Scene` from a NumPy height grid, in the same process through the library; it is about eight
  times faster per call and needs no files, so it suits many windows or time spans of one area.

### Build for Python

The build above already makes both the program and the library. To build only what Python needs:

```bash
pip install numpy rasterio                                # rasterio only for sunlit() on GeoTIFFs
cmake -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_TOOLCHAIN_FILE=<vcpkg root>/scripts/buildsystems/vcpkg.cmake
cmake --build build --config Release --target FastShadowGPU fastshadow
```

On Linux leave out the toolchain file. The library alone (for `Scene` only) needs only CUDA, not
libtiff or zlib. Without them CMake builds just the library; with them, build it alone with:

```bash
cmake --build build --config Release --target fastshadow
```

The module finds the program in `build/Release/` (Windows) or `build/` (Linux), else in the
`FASTSHADOWGPU_EXE` environment variable or its `exe` argument, and the library
(`fastshadow.dll`, `libfastshadow.so`) likewise, or in `FASTSHADOWGPU_LIB` or its `lib`
argument. The library runs with only the C++ runtime. Run Python from the
repository folder, or add `python/` to `sys.path` or `PYTHONPATH`.

### Run

```python
import sys
sys.path.append("python")
import fastshadowgpu

r = fastshadowgpu.sunlit("example/tiles", "nDMP_549_157.tif", 15.6459, 46.5547,
                         start_day=172, end_day=172, start_hour=4, end_hour=21,
                         timezone=1, hourly=True)
print(r.sunlit.shape, r.sunlit.mean())  # (2000, 2000) 0.63
print(r.hourly.shape)                   # (18, 2000, 2000): 1 direct sun, 0 shade or night
print(r.hours[8])                       # (172, 12): the band of 12:00
noon = r.hourly[r.hours.index((172, 12))]

year = fastshadowgpu.sunlit("example/tiles", "nDMP_549_157.tif", 15.6459, 46.5547)
print(year.sunlit.mean())               # 0.51, the whole year (no hourly bands)

tiles = fastshadowgpu.sunlit("example/tiles", "*", 15.6459, 46.5547)
print(len(tiles), tiles[4].sunlit.mean())  # 9 0.51: every tile in one run, as a list
```

The result also carries `transform` and `crs` (rasterio) for writing or plotting; pass
`output="file.tif"` to keep the GeoTIFF as well (with several targets, `output` is a folder).
A list of file names (also a list of one), a comma-separated string, or `"*"`, gives a list of
results from one run, each with its tile's file name in `name`.

From a height grid in memory, `Scene` uploads it to the GPU once and computes any window and time
span of it, with no files and no new process:

```python
import numpy as np
dsm = np.load("mosaic.npy")                      # heights in metres, north up, here 6000 x 6000 of 0.5 m
with fastshadowgpu.Scene(dsm, cell=0.5) as scene:
    centre = scene.sunlit(15.6459, 46.5547, window=(2000, 2000, 2000, 2000))   # x0, y0, width, height
    june = scene.sunlit(15.6459, 46.5547, window=(2000, 2000, 2000, 2000),
                        start_day=152, end_day=181, start_hour=8, end_hour=16, timezone=1)
print(centre.sunlit.mean())                      # 0.51 for the example's mosaic
```

The results are the same as the program's. A call on the example's centre tile takes about
0.03 s once the scene is uploaded, against about 0.2 s for running the program. Shadows come only
from the grid, so include the neighbours of the window.

## Limitations

- Shadows cast from outside the mosaic are missing. Give the target enough neighbours
  for the lowest sun that matters: at 5° elevation, a 30 m building casts a 340 m shadow.
- Every GeoTIFF in the folder is loaded into one mosaic on the GPU, so keep only the targets
  and their neighbours there; results of earlier runs (`*_sunlit.tif`) are skipped. The
  mosaic must fit into the GPU's memory (about 5.3 bytes per mosaic pixel, plus 4 bytes per
  target pixel, and 18 more with `--hourly`) and into the host's (4 bytes per mosaic pixel),
  with below 2^32 pixels and no side above 2^30.
- All hours in a sky sector share the shadow test of the sector centre.
- A sector's sun counts surfaces from two pixels away along its direction (2 cos(altitude)
  pixels horizontally), to avoid self-shadowing on the pixel's own surface.
- Sun positions are for 2026, at the full hours of `--timezone` (UTC by default). Over a
  whole year the time zone does not change the result; for a window of hours it does.
- Days and hours form one window per day (e.g. 8:00–16:00 of every day in June); a window
  across midnight needs two runs.

## Citation

If you use FastShadowGPU, please cite:

**APA**

- Lukač, N., & Žalik, B. (2026). GPU-based solar irradiance estimation over digital surface models using structurally lossless viewshed compression. *Remote Sensing*, *18*(17), Article 3044. https://doi.org/10.3390/rs18173044
- Lukač, N., Mongus, D., Štumberger, G., & Bizjak, M. (2025). GPU-accelerated sparse voxel octree for irradiance simulation using remote sensing data. In *2025 14th International Conference on Renewable Energy Research and Applications (ICRERA)* (pp. 665–669). IEEE. https://doi.org/10.1109/ICRERA66237.2025.11284254
- Lukač, N., Žlaus, D., Seme, S., Žalik, B., & Štumberger, G. (2013). Rating of roofs' surfaces regarding their solar potential and suitability for PV systems, based on LiDAR data. *Applied Energy*, *102*, 803–812. https://doi.org/10.1016/j.apenergy.2012.08.042

**BibTeX**

```bibtex
@article{lukac2026viewshed,
  author  = {Luka{\v{c}}, Niko and {\v{Z}}alik, Borut},
  title   = {{GPU}-Based Solar Irradiance Estimation over Digital Surface Models Using Structurally Lossless Viewshed Compression},
  journal = {Remote Sensing},
  volume  = {18},
  number  = {17},
  pages   = {3044},
  year    = {2026},
  doi     = {10.3390/rs18173044}
}

@inproceedings{lukac2025svo,
  author    = {Luka{\v{c}}, Niko and Mongus, Domen and {\v{S}}tumberger, Gorazd and Bizjak, Marko},
  title     = {{GPU}-accelerated Sparse Voxel Octree for Irradiance Simulation using Remote Sensing Data},
  booktitle = {International Conference on Renewable Energy Research and Applications (ICRERA)},
  publisher = {IEEE},
  year      = {2025},
  doi       = {10.1109/ICRERA66237.2025.11284254}
}

@article{lukac2013rating,
  author  = {Luka{\v{c}}, Niko and {\v{Z}}laus, Danijel and Seme, Sebastijan and {\v{Z}}alik, Borut and {\v{S}}tumberger, Gorazd},
  title   = {Rating of roofs' surfaces regarding their solar potential and suitability for {PV} systems, based on {LiDAR} data},
  journal = {Applied Energy},
  volume  = {102},
  pages   = {803--812},
  year    = {2013},
  doi     = {10.1016/j.apenergy.2012.08.042}
}
```

## Acknowledgement

Developed at the Faculty of Electrical Engineering and Computer Science, University of
Maribor, with financial support from the Slovenian Research and Innovation Agency
(research project J7-50095, SAMPA, and research core funding P2-0041).

## License

[PolyForm Noncommercial 1.0.0](LICENSE), © 2026 Niko Lukač, University of Maribor.
