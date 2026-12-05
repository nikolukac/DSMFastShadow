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
    name: str = ""   # the target tile's file name


def tiles(tiles_dir):
    """The tiles the executable reads, sorted: the GeoTIFFs of the folder, without results of runs (*_sunlit.tif)."""
    return sorted(p.name for p in Path(tiles_dir).iterdir() if p.is_file() and p.suffix.lower() in (".tif", ".tiff")
                  and not p.name.lower().endswith("_sunlit.tif"))


def find_exe(exe=None):
    for c in (exe, os.environ.get("FASTSHADOWGPU_EXE"), _REPO / "build" / "Release" / "FastShadowGPU.exe",
              _REPO / "build" / "FastShadowGPU.exe", _REPO / "build" / "FastShadowGPU"):
        if c and Path(c).is_file():
            return Path(c)
    raise FileNotFoundError("FastShadowGPU executable not found: build it (see README) or pass exe=")


def sunlit(tiles_dir, target, lon, lat, start_day=1, end_day=365, start_hour=0, end_hour=23, timezone=0.0,
           hourly=False, output=None, exe=None):
    """Runs FastShadowGPU on `target` (a file name in `tiles_dir`, whose other GeoTIFFs cast shadows too) and returns
    a Result. With a list of file names, a comma-separated string, or "*" for every tile of `tiles_dir`, all of them
    are computed in one run on the same mosaic (read once, so much faster than one call per tile) and a list of
    Results is returned, in the order given ("*": sorted by name).

    Days of the year 1-365 and hours 0-23 are inclusive and in local time (`timezone`: UTC offset in hours).
    `output`: the GeoTIFF to keep (path), or for a list the folder for its `<target>_sunlit.tif` files; without it the
    results are read from temporary files and not kept."""
    single = isinstance(target, (str, os.PathLike)) and str(target) != "*" and "," not in str(target)
    star = isinstance(target, (str, os.PathLike)) and str(target) == "*"
    if star:
        names = tiles(tiles_dir)
    elif isinstance(target, (str, os.PathLike)):
        names = [Path(n.strip()).name for n in str(target).split(",") if n.strip()]
    else:
        names = [Path(t).name for t in target]
    names = list(dict.fromkeys(names))   # each target once, as the executable does
    if not names:
        raise ValueError("no target tiles")
    folder = star or len(names) > 1        # the executable then writes <target>_sunlit.tif files into a folder
    opts = ["--start-day", str(start_day), "--end-day", str(end_day), "--start-hour", str(start_hour),
            "--end-hour", str(end_hour), "--timezone", str(timezone)] + (["--hourly"] if hourly else [])
    hours = [(d, h) for d in range(start_day, end_day + 1) for h in range(start_hour, end_hour + 1)]
    results = []
    with tempfile.TemporaryDirectory() as tmp:
        if folder or (output and not single):  # `output` of a list (also of one name) is a folder
            out_dir = Path(output) if output else Path(tmp)
            out_dir.mkdir(parents=True, exist_ok=True)
            paths = [out_dir / (Path(n).stem + "_sunlit.tif") for n in names]
            out = out_dir if folder else paths[0]
        else:
            out = Path(output) if output else Path(tmp) / "sunlit.tif"
            paths = [out]
        args = [str(find_exe(exe)), str(tiles_dir), "*" if star else ",".join(names), str(lon), str(lat), str(out)]
        p = subprocess.run(args + opts, capture_output=True, text=True)
        if p.returncode != 0:
            raise RuntimeError(f"FastShadowGPU failed ({p.returncode}):\n{p.stdout}{p.stderr}")
        for n, path in zip(names, paths):
            with rasterio.open(path) as src:
                data = src.read()
                transform, crs = src.transform, src.crs
            results.append(Result(sunlit=data[0], hourly=data[1:] if hourly else None, hours=hours if hourly else [],
                                  transform=transform, crs=crs, path=path if output else None, log=p.stdout, name=n))
    return results[0] if single else results


if __name__ == "__main__":   # python fastshadowgpu.py <tiles_dir> <target or list or "*"> <lon> <lat>: a quick check
    import sys
    r = sunlit(sys.argv[1], sys.argv[2], float(sys.argv[3]), float(sys.argv[4]))
    rs = r if isinstance(r, list) else [r]
    print(rs[0].log)
    for x in rs:
        print(f"{x.name}: sunlit fraction, shape {x.sunlit.shape}, mean {x.sunlit.mean():.4f}")
