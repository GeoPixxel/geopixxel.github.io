#!/usr/bin/env python
"""Europe-framed recreation of the NASA SVS "A Year in the Life of Earth's CO2".

Same data and colour language as the global `make_video.py` and the India
reframe (`make_india_video.py`), but the study area is Europe: a regional
PlateCarree map (lon -25..40, lat 33..72) with coastlines and country borders,
instead of the global Mollweide globe / Survey of India overlay.

Reuses the already-downloaded full-year CAMS XCO2 cube
(`data/fullyear_unz/data_sfc.nc`, 365 daily column-mean fields, 2024-03-01 ->
2025-02-28). No new download.

Europe's box straddles the 0/360 meridian, so the loader crops the two
longitude wings (335..360 and 0..40) and re-stitches them into a monotonic
-25..40 strip. The cropped cube is cached to data/europe_cube.npz so the heavy
9.5 GB netCDF read (CAMS chunking) happens only once.

  1. crop+stitch the cube to the Europe box, cache to npz
  2. render (T-1)*interp+1 frames in parallel, each temporally interpolated
     from its two bracketing days
  3. encode with ffmpeg h264_videotoolbox (melissa_viz has no libx264)

Usage:
  python make_europe_video.py --probe          # build cache, print stats, 2 test frames
  python make_europe_video.py --interp 7 --fps 30 \
      --out output/co2_2024_europe_1080p30.mp4
Single test frame: --test-frame 150  (writes frames_europe/_test.png, no video)
"""
import argparse
import os
import subprocess
from multiprocessing import Pool

import numpy as np
import pandas as pd
import xarray as xr
import matplotlib
matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from PIL import Image

import sys
HERE = os.path.dirname(__file__)
sys.path.insert(0, HERE)
from co2_colormap import co2_cmap

# --- Europe framing ----------------------------------------------------------
LON0, LON1, LAT0, LAT1 = -25.0, 40.0, 33.0, 72.0
# Default colorbar range (ppmv). Overridden by --vmin/--vmax; --probe prints a
# recommendation computed from the actual Europe cube percentiles.
VMIN, VMAX = 416.0, 436.0

NC = os.path.join(HERE, "..", "data", "fullyear_unz", "data_sfc.nc")
CACHE = os.path.join(HERE, "..", "data", "europe_cube.npz")
BASEMAP = os.path.join(HERE, "..", "assets", "basemap", "GRAY_50M_SR_OB.tif")
FRAMES_DIR = os.path.join(HERE, "..", "frames_europe", "seq")

THEMES = {
    "dark":  {"bg": "black", "fg": "white", "frame": (0.40, 0.44, 0.44),
              "bdy": (0.95, 0.95, 0.95), "cb_outline": (0.55, 0.55, 0.55)},
    "light": {"bg": "white", "fg": "black", "frame": (0.30, 0.30, 0.30),
              "bdy": (0.15, 0.15, 0.15), "cb_outline": (0.35, 0.35, 0.35)},
}

# globals for workers
_DAYS = _TIMES = _INTERP = _BASEMAP = _THEME = _VMIN = _VMAX = None


def load_basemap_crop():
    """Grey shaded-relief cropped to the Europe box, brightened + green-tinted to
    match the global render so continents read through the translucent CO2.
    The box is contiguous in the basemap's -180..180 frame (no seam)."""
    Image.MAX_IMAGE_PIXELS = None
    img = Image.open(BASEMAP).convert("RGB")
    W, H = img.width, img.height           # global -180..180 / 90..-90
    px0 = int((LON0 + 180) / 360 * W)
    px1 = int((LON1 + 180) / 360 * W)
    py0 = int((90 - LAT1) / 180 * H)
    py1 = int((90 - LAT0) / 180 * H)
    crop = img.crop((px0, py0, px1, py1))
    arr = np.asarray(crop).astype(np.float32) / 255.0
    tint = np.array([0.82, 0.88, 0.82])
    arr = 0.42 + 0.58 * arr
    return np.clip(arr * tint, 0, 1)


def build_europe_cube():
    """Crop the global cube to the Europe box (wrap-aware) and stitch to a
    monotonic -25..40 strip, north-up. Reads the whole netCDF cube once
    (CAMS chunking punishes strided/per-slice reads). Caches to npz."""
    ds = xr.open_dataset(NC)
    da = ds["tcco2"].squeeze()
    tdim = [d for d in da.dims if "time" in d][0]
    da = da.transpose(tdim, "latitude", "longitude")
    lon = da["longitude"].values           # 0..359.9
    lat = da["latitude"].values            # -90..90 (ascending)
    times = list(pd.to_datetime(ds[tdim].values))

    latm = (lat >= LAT0) & (lat <= LAT1)
    # two wings: west = 335..360 (=-25..0), east = 0..40
    lonm = (lon >= 360.0 + LON0) | (lon <= LON1)

    print("reading full cube once (~9.5 GB, CAMS chunking) ...", flush=True)
    full = da.values                        # (T, nlat, nlon) float
    sub = np.asarray(full[:, latm][:, :, lonm], dtype=np.float32)
    del full

    lon_sub = lon[lonm].astype(np.float64)
    lon180 = ((lon_sub + 180.0) % 360.0) - 180.0   # -25..40
    order = np.argsort(lon180)
    sub = sub[:, :, order]
    lon180 = lon180[order]

    lat_sub = lat[latm].astype(np.float64)
    if lat_sub[0] < lat_sub[-1]:            # ascending -> flip to north-up
        sub = sub[:, ::-1, :]
        lat_sub = lat_sub[::-1]

    sub = np.ascontiguousarray(sub)
    np.savez_compressed(CACHE, cube=sub,
                        times=np.array([np.datetime64(t) for t in times]),
                        lon=lon180, lat=lat_sub)
    ds.close()
    return sub, times


def load_europe_cube():
    if os.path.exists(CACHE):
        z = np.load(CACHE, allow_pickle=False)
        cube = z["cube"]
        times = list(pd.to_datetime(z["times"]))
        return cube, times
    return build_europe_cube()


def render_field(field, date_str, out_path, basemap, theme, vmin, vmax):
    th = THEMES[theme]
    proj = ccrs.PlateCarree()
    fig = plt.figure(figsize=(19.2, 10.8), dpi=100)
    fig.patch.set_facecolor(th["bg"])

    # Map axes sized to keep Europe's true aspect, centred, black margins
    # (the NASA "subject on space" layout).
    aspect = (LON1 - LON0) * np.cos(np.deg2rad((LAT0 + LAT1) / 2)) / (LAT1 - LAT0)
    ah = 0.86
    aw = ah * (10.8 / 19.2) * aspect
    ax = fig.add_axes([0.5 - aw / 2, 0.09, aw, ah], projection=proj)
    ax.set_extent([LON0, LON1, LAT0, LAT1], crs=proj)
    ax.patch.set_facecolor(th["bg"])
    ax.axis("off")

    ax.imshow(basemap, origin="upper", extent=[LON0, LON1, LAT0, LAT1],
              transform=proj, interpolation="bilinear", zorder=1)
    ax.imshow(field, origin="upper", extent=[LON0, LON1, LAT0, LAT1],
              transform=proj, cmap=co2_cmap(), vmin=vmin, vmax=vmax,
              alpha=0.82, interpolation="bilinear", zorder=2)

    ax.add_feature(cfeature.COASTLINE.with_scale("50m"), linewidth=0.45,
                   edgecolor=(0.60, 0.65, 0.65), zorder=3)
    ax.add_feature(cfeature.BORDERS.with_scale("50m"), linewidth=0.35,
                   edgecolor=th["bdy"], alpha=0.75, zorder=4)
    for sp in ax.spines.values():
        sp.set_visible(False)

    _overlay(fig, date_str, th, vmin, vmax)
    fig.savefig(out_path, facecolor=th["bg"])
    plt.close(fig)


def _overlay(fig, date_str, th, vmin, vmax):
    fg = th["fg"]
    fig.text(0.035, 0.93, "Carbon Dioxide over Europe", color=fg, fontsize=36,
             fontweight="bold", ha="left", va="center")
    fig.text(0.035, 0.885, "Column-mean concentration — "
             "Copernicus Atmosphere Monitoring Service",
             color=fg, fontsize=15, ha="left", va="center", alpha=0.85)
    fig.text(0.035, 0.07, date_str, color=fg, fontsize=32, fontweight="bold",
             ha="left", va="center")
    # colorbar bottom-right
    cax = fig.add_axes([0.70, 0.085, 0.265, 0.028])
    norm = mpl.colors.Normalize(vmin=vmin, vmax=vmax)
    cb = mpl.colorbar.ColorbarBase(cax, cmap=co2_cmap(), norm=norm,
                                   orientation="horizontal")
    ticks = np.linspace(vmin, vmax, 5).round().astype(int)
    cb.set_ticks(ticks)
    cb.ax.set_xticklabels([str(t) for t in ticks], color=fg, fontsize=15)
    cb.outline.set_edgecolor(th["cb_outline"])
    cb.ax.tick_params(color=fg, length=4)
    fig.text(0.832, 0.145, "Carbon Dioxide", color=fg, fontsize=19,
             fontweight="bold", ha="center", va="center")
    fig.text(0.832, 0.045, "parts per million", color=fg, fontsize=13,
             ha="center", va="center")


# --- parallel driver ---------------------------------------------------------
def _init(days, times, interp, basemap, theme, vmin, vmax, frames_dir):
    global _DAYS, _TIMES, _INTERP, _BASEMAP, _THEME, _VMIN, _VMAX, FRAMES_DIR
    _DAYS, _TIMES, _INTERP = days, times, interp
    _BASEMAP, _THEME, _VMIN, _VMAX = basemap, theme, vmin, vmax
    FRAMES_DIR = frames_dir


def _render_one(i):
    out = os.path.join(FRAMES_DIR, f"f{i:05d}.png")
    if os.path.exists(out):
        return out
    T = len(_DAYS)
    pos = i / _INTERP
    a = min(int(np.floor(pos)), T - 1)
    b = min(a + 1, T - 1)
    w = pos - a
    field = _DAYS[a] if b == a else (1.0 - w) * _DAYS[a] + w * _DAYS[b]
    t = _TIMES[a] + (_TIMES[b] - _TIMES[a]) * w
    date_str = pd.Timestamp(t).strftime("%d %b %Y")
    render_field(field, date_str, out, _BASEMAP, _THEME, _VMIN, _VMAX)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(HERE, "..", "output",
                    "co2_2024_europe_1080p30.mp4"))
    ap.add_argument("--interp", type=int, default=7)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--procs", type=int, default=max(1, os.cpu_count() - 2))
    ap.add_argument("--theme", default="dark", choices=["dark", "light"])
    ap.add_argument("--vmin", type=float, default=None)
    ap.add_argument("--vmax", type=float, default=None)
    ap.add_argument("--probe", action="store_true",
                    help="build cache, print stats, render summer+winter test frames, exit")
    ap.add_argument("--test-frame", type=int, default=-1,
                    help="render only this day index to frames_europe/_test.png")
    args = ap.parse_args()

    print("loading Europe cube ...", flush=True)
    days, times = load_europe_cube()
    p1, p50, p99 = np.nanpercentile(days, [1, 50, 99])
    dmean = days.reshape(len(days), -1).mean(axis=1)
    print("cube %s  field range %.1f-%.1f  p1/p50/p99 %.1f/%.1f/%.1f  "
          "daily-mean %.1f-%.1f ppmv"
          % (days.shape, np.nanmin(days), np.nanmax(days), p1, p50, p99,
             dmean.min(), dmean.max()), flush=True)
    rec_min = float(np.floor(p1 / 2) * 2)
    rec_max = float(np.ceil(p99 / 2) * 2)
    print("recommended colorbar: %.0f - %.0f ppmv" % (rec_min, rec_max), flush=True)

    vmin = args.vmin if args.vmin is not None else (VMIN if VMIN else rec_min)
    vmax = args.vmax if args.vmax is not None else (VMAX if VMAX else rec_max)
    if args.vmin is None and args.vmax is None:
        vmin, vmax = rec_min, rec_max
    print("using colorbar %.0f - %.0f ppmv" % (vmin, vmax), flush=True)

    basemap = load_basemap_crop()

    if args.probe or args.test_frame >= 0:
        os.makedirs(os.path.join(HERE, "..", "frames_europe"), exist_ok=True)
        if args.test_frame >= 0:
            idxs = [("_test", args.test_frame)]
        else:
            # summer drawdown (~mid-Jul, idx~135) + winter max (~early Jan, idx~310)
            idxs = [("_summer", 135), ("_winter", 310)]
        for tag, k in idxs:
            out = os.path.join(HERE, "..", "frames_europe", f"{tag}.png")
            render_field(days[k], pd.Timestamp(times[k]).strftime("%d %b %Y"),
                         out, basemap, args.theme, vmin, vmax)
            print("wrote", os.path.abspath(out), flush=True)
        return

    frames_dir = FRAMES_DIR if args.theme == "dark" else \
        FRAMES_DIR.replace("/seq", "/seq_light")
    os.makedirs(frames_dir, exist_ok=True)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)

    T = len(days)
    n_out = T if args.interp <= 1 else (T - 1) * args.interp + 1
    print("days %d  frames %d  -> %.1fs @ %dfps"
          % (T, n_out, n_out / args.fps, args.fps), flush=True)

    with Pool(args.procs, initializer=_init,
              initargs=(days, times, args.interp, basemap, args.theme,
                        vmin, vmax, frames_dir)) as p:
        for k, _ in enumerate(p.imap_unordered(_render_one, range(n_out),
                                                chunksize=4)):
            if k % 100 == 0:
                print("  rendered %d/%d" % (k, n_out), flush=True)

    ffmpeg = os.path.expanduser("~/miniconda3/envs/melissa_viz/bin/ffmpeg")
    print("encoding ...", flush=True)
    subprocess.run([ffmpeg, "-y", "-framerate", str(args.fps),
                    "-i", os.path.join(frames_dir, "f%05d.png"),
                    "-c:v", "h264_videotoolbox", "-b:v", "12M",
                    "-pix_fmt", "yuv420p", "-vf", "scale=1920:1080",
                    args.out], check=True)
    print("DONE ->", os.path.abspath(args.out))


if __name__ == "__main__":
    main()
