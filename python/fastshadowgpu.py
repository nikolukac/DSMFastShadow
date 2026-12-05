"""Python wrapper of FastShadowGPU: runs the executable and returns the result as NumPy arrays.

    import fastshadowgpu
    r = fastshadowgpu.sunlit("example/tiles", "nDMP_549_157.tif", 15.6459, 46.5547,
                             start_day=172, end_day=172, start_hour=6, end_hour=20, timezone=1, hourly=True)
    r.sunlit      # 2D float32: fraction of the window's daytime hours in direct sun
    r.hourly      # 3D float32 (hours, rows, cols): 1 direct sun, 0 shade or sun below 1 degree; None without hourly
    r.hours       # [(day, hour), ...] of the hourly bands (local time)
    r.transform, r.crs   # georeferencing of the target tile (rasterio)
    rs = fastshadowgpu.sunlit("example/tiles", "*", 15.6459, 46.5547)   # every tile, one run: a list of Results

Needs numpy and rasterio. The executable is looked up in `exe`, the FASTSHADOWGPU_EXE environment variable, then in
the repository's build folders (build/Release/FastShadowGPU.exe on Windows, build/FastShadowGPU on Linux).
"""
import os
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import rasterio

_REPO = Path(__file__).resolve().parent.parent


@dataclass
class Result:
    sunlit: np.ndarray
    hourly: Optional[np.ndarray]
    hours: List[Tuple[int, int]]
    transform: "rasterio.Affine"
    crs: Optional["rasterio.crs.CRS"]
    path: Optional[Path]
    log: str


def find_exe(exe=None):
    for c in (exe, os.environ.get("FASTSHADOWGPU_EXE"), _REPO / "build" / "Release" / "FastShadowGPU.exe",
              _REPO / "build" / "FastShadowGPU.exe", _REPO / "build" / "FastShadowGPU"):
        if c and Path(c).is_file():
            return Path(c)
    raise FileNotFoundError("FastShadowGPU executable not found: build it (see README) or pass exe=")


def sunlit(tiles_dir, target, lon, lat, start_day=1, end_day=365, start_hour=0, end_hour=23, timezone=0.0,
           hourly=False, output=None, exe=None):
    """Runs FastShadowGPU on `target` (a file name in `tiles_dir`, whose other GeoTIFFs cast shadows too) and returns
    a Result. With a list of file names, or "*" for every GeoTIFF in `tiles_dir`, all of them are computed in one run
    on the same mosaic (read once, so much faster than one call per tile) and a list of Results is returned.

    Days of the year 1-365 and hours 0-23 are inclusive and in local time (`timezone`: UTC offset in hours).
    `output`: the GeoTIFF to keep (path), or with several targets the folder for their `<target>_sunlit.tif` files;
    without it the results are read from temporary files and not kept."""
    several = not isinstance(target, (str, os.PathLike)) or str(target) == "*"
    if str(target) == "*":
        names = sorted(p.name for p in Path(tiles_dir).iterdir() if p.suffix.lower() in (".tif", ".tiff"))
    else:
        names = [Path(t).name for t in (target if several else [target])]
    opts = ["--start-day", str(start_day), "--end-day", str(end_day), "--start-hour", str(start_hour),
            "--end-hour", str(end_hour), "--timezone", str(timezone)] + (["--hourly"] if hourly else [])
    hours = [(d, h) for d in range(start_day, end_day + 1) for h in range(start_hour, end_hour + 1)]
    results = []
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(output) if output else (Path(tmp) if several else Path(tmp) / "sunlit.tif")
        args = [str(find_exe(exe)), str(tiles_dir), ",".join(names), str(lon), str(lat), str(out)]
        p = subprocess.run(args + opts, capture_output=True, text=True)
        if p.returncode != 0:
            raise RuntimeError(f"FastShadowGPU failed ({p.returncode}):\n{p.stdout}{p.stderr}")
        for n in names:
            path = out / (Path(n).stem + "_sunlit.tif") if several else out
            with rasterio.open(path) as src:
                data = src.read()
                transform, crs = src.transform, src.crs
            results.append(Result(sunlit=data[0], hourly=data[1:] if hourly else None, hours=hours if hourly else [],
                                  transform=transform, crs=crs, path=path if output else None, log=p.stdout))
    return results if several else results[0]


if __name__ == "__main__":   # python fastshadowgpu.py <tiles_dir> <target> <lon> <lat>: a quick check
    import sys
    r = sunlit(*sys.argv[1:3], float(sys.argv[3]), float(sys.argv[4]))
    print(r.log)
    print(f"sunlit fraction: shape {r.sunlit.shape}, mean {r.sunlit.mean():.4f}")
