#!/usr/bin/env python
"""
The Saltiest Water in the Atlantic -- Sea Surface Salinity around the Azores
---------------------------------------------------------------------------
Azores-centered recreation of NASA-SVS "A Decade of Sea Surface Salinity" (5017).
A globe that opens on a wide North Atlantic and flies in to park over the Azores,
where relentless evaporation under the Azores High builds the subtropical gyre
into the saltiest surface water in the whole Atlantic.  Through the fly-in the
12-month SMAP climatology cycles once, so the salinity maximum breathes with the
seasons.

Reuses the SMAP SSS monthly climatology (data/sss_clim.nc) already built for
the global salinity piece (36,37 sea_surface_salinity_viz), symlinked.
Data: SMAP JPL CAP Level-3 monthly SSS V5 (0.25 deg), PO.DAAC.
"""
import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
import argparse, pathlib
from multiprocessing import Pool
import numpy as np
import xarray as xr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib.colors import LinearSegmentedColormap, Normalize
import cartopy.crs as ccrs
import cartopy.feature as cfeature

# ----------------------------------------------------------------- CONFIG
ROOT   = pathlib.Path(__file__).resolve().parents[1]
DATA   = ROOT / "data"
FRAMES = ROOT / "frames"
FRAMES.mkdir(exist_ok=True)

FIG_W, FIG_H = 1920, 1080
DPI          = 100
NFRAMES      = 1020                 # ~34 s at 30 fps
FPS          = 30

# focus the color scale on the Atlantic subtropical range so the salinity
# maximum glows bright and fresher subpolar water reads dark
SSS_MIN, SSS_MAX = 34.3, 37.8       # PSU, linear
START_MONTH = 0                     # 0 = January; cycle Jan -> Jan once

AZ_LON, AZ_LAT = -28.0, 38.5        # the Azores

# camera keyframes: (frac, lon, lat, zoom_km half-height).  A gentle pull-back
# reveal, kept inside the immersive (frame-filling) range -- at this 16:9 aspect
# the Orthographic disk fills the width near ry~3580 km; larger exceeds the disk
# and pillarboxes, so we stay <= ~3560 and never "zoom out" past the full gyre.
CAM = [
    (0.00, -30.0, 36.2, 2550.0),    # close over the Azores, salty water filling frame
    (0.45, -30.0, 36.5, 3050.0),
    (1.00, -29.5, 37.0, 3560.0),    # pull back: full subtropical gyre + Azores revealed
]

MONTHS = ["January","February","March","April","May","June",
          "July","August","September","October","November","December"]

# -------------------------------------------- haline-style salinity colormap
_HALINE = [
    (0.00, "#2b1a52"), (0.14, "#243a93"), (0.32, "#1f6fae"),
    (0.52, "#1f9f9b"), (0.70, "#5cbf6a"), (0.86, "#c3dd4a"),
    (1.00, "#f7f4b0"),
]
OCEAN_CMAP   = LinearSegmentedColormap.from_list("haline_sss", _HALINE, N=512)
LAND_COLOR   = "#2a2a2e"
NODATA_COLOR = "#0a0a16"


def _smooth(a, b, t):
    t = min(max(t, 0.0), 1.0); t = t * t * (3 - 2 * t)
    return a + (b - a) * t

def camera_at(frac):
    for i in range(len(CAM) - 1):
        f0, f1 = CAM[i][0], CAM[i + 1][0]
        if f0 <= frac <= f1:
            t = (frac - f0) / max(f1 - f0, 1e-9)
            _, lo0, la0, z0 = CAM[i]; _, lo1, la1, z1 = CAM[i + 1]
            return _smooth(lo0, lo1, t), _smooth(la0, la1, t), _smooth(z0, z1, t)
    return CAM[-1][1:]


def load_months():
    f = DATA / "sss_clim.nc"
    ds  = xr.open_dataset(f)
    sss = ds["smap_sss"]
    lat = sss["lat"].values; lon = sss["lon"].values
    cube = sss.values.astype(np.float32)
    attrs = {**ds.attrs, **sss.attrs}
    meta = {"years": attrs.get("clim_years", "?"),
            "sensor": attrs.get("sensor", "NASA Soil Moisture Active Passive (SMAP)"),
            "product": attrs.get("product", "SMAP JPL CAP monthly SSS V5")}
    ds.close()
    print(f"  loaded SSS cube {cube.shape}  years={meta['years']}", flush=True)
    return lat, lon, cube, meta


def rgba_texture(frame, norm):
    rgba = OCEAN_CMAP(norm(frame))
    rgba[np.isnan(frame)] = (0, 0, 0, 0)
    return rgba


def month_blend(cube, frac):
    """Cycle Jan->Jan once across the full animation; smooth month cross-fade."""
    order = [(START_MONTH + k) % 12 for k in range(13)]
    pos = frac * 12.0
    a = int(np.floor(pos)); a = min(a, 11); f = pos - a
    m0, m1 = order[a], order[a + 1]
    blend = (1 - f) * cube[m0] + f * cube[m1]
    both_nan = np.isnan(cube[m0]) & np.isnan(cube[m1])
    blend = np.where(np.isnan(blend) & ~both_nan,
                     np.nanmean(np.stack([cube[m0], cube[m1]]), axis=0), blend)
    return blend, (m0 if f < 0.5 else m1)


_W = {}   # per-worker shared state (cube etc.), set by _init

def _init():
    lat, lon, cube, meta = load_months()
    _W.update(lat=lat, lon=lon, cube=cube, meta=meta,
              norm=Normalize(vmin=SSS_MIN, vmax=SSS_MAX))

def render_frame(i, lat=None, lon=None, cube=None, meta=None, norm=None):
    if cube is None:
        lat, lon, cube, meta, norm = (_W["lat"], _W["lon"], _W["cube"],
                                      _W["meta"], _W["norm"])
    out = FRAMES / f"frame_{i:04d}.png"
    if out.exists():
        return
    frac = i / (NFRAMES - 1)
    loncen, latcen, zk = camera_at(frac)
    blend, mo_idx = month_blend(cube, frac)
    extent = [lon.min(), lon.max(), lat.min(), lat.max()]

    proj = ccrs.Orthographic(central_longitude=loncen, central_latitude=latcen)
    fig = plt.figure(figsize=(FIG_W/DPI, FIG_H/DPI), dpi=DPI)
    fig.patch.set_facecolor("black")
    ax = fig.add_axes([0, 0, 1, 1], projection=proj)
    ry = zk * 1000.0
    rx = ry * (FIG_W / FIG_H)
    ax.set_extent([-rx, rx, -ry, ry], crs=proj)
    ax.patch.set_facecolor(NODATA_COLOR)
    ax.add_feature(cfeature.OCEAN.with_scale("110m"), facecolor=NODATA_COLOR, zorder=0)
    tex = rgba_texture(blend, norm)
    ax.imshow(tex, origin="upper", extent=extent, transform=ccrs.PlateCarree(),
              interpolation="bilinear", zorder=1)
    ax.add_feature(cfeature.LAND.with_scale("110m"), facecolor=LAND_COLOR, zorder=2)
    ax.coastlines("50m", linewidth=0.3, color="#666", zorder=3)
    ax.gridlines(crs=ccrs.PlateCarree(), draw_labels=False,
                 xlocs=range(-180, 181, 15), ylocs=range(-90, 91, 15),
                 linewidth=0.3, color="white", alpha=0.16, zorder=4)

    # Azores marker (fades in early; we start near the islands)
    mk_a = float(np.clip((frac - 0.05) / 0.12, 0, 1))
    if mk_a > 0:
        ax.plot(AZ_LON, AZ_LAT, marker="o", markersize=6, markerfacecolor="none",
                markeredgecolor="white", markeredgewidth=1.4, alpha=mk_a,
                transform=ccrs.PlateCarree(), zorder=6)
        ax.text(AZ_LON + 1.4, AZ_LAT + 1.4, "Azores", color="white", fontsize=12,
                weight="bold", alpha=mk_a, transform=ccrs.PlateCarree(), zorder=6,
                ha="left", va="bottom")

    # title + subtitle
    fig.text(0.5, 0.955, "The Saltiest Water in the Atlantic",
             ha="center", color="white", fontsize=22, weight="bold")
    fig.text(0.5, 0.915,
             f"Sea surface salinity around the Azores  ·  {meta['sensor']}",
             ha="center", color="white", fontsize=11,
             bbox=dict(facecolor="black", alpha=0.45, edgecolor="none",
                       boxstyle="round,pad=0.35"))
    # explainer (top-left)
    fig.text(0.015, 0.845,
             "Under the Azores High, relentless evaporation concentrates salt:\n"
             "the subtropical gyre is the Atlantic's saltiest surface water.\n"
             "bright = salty   ·   dark = fresher",
             ha="left", va="top", color="#cfe", fontsize=10, linespacing=1.4)

    # month + years (right block), with dark backing for legibility
    _bb = dict(facecolor="black", alpha=0.4, edgecolor="none",
               boxstyle="round,pad=0.3")
    fig.text(0.875, 0.56, MONTHS[mo_idx], ha="center", va="center",
             color="white", fontsize=24, weight="bold", bbox=_bb)
    fig.text(0.875, 0.515, "climatological monthly mean", ha="center", va="center",
             color="#cfe", fontsize=10, bbox=_bb)
    fig.text(0.875, 0.482, f"average of {meta['years']}", ha="center", va="center",
             color="#9ab", fontsize=10, bbox=_bb)

    # colorbar
    cax = fig.add_axes([0.08, 0.06, 0.28, 0.022])
    cb = mpl.colorbar.ColorbarBase(cax, cmap=OCEAN_CMAP, norm=norm,
                                   orientation="horizontal")
    cb.set_ticks([34.5, 35, 35.5, 36, 36.5, 37, 37.5])
    cax.set_xticklabels(["34.5","35","35.5","36","36.5","37","37.5"],
                        color="white", fontsize=8)
    cb.set_label("sea surface salinity  (practical salinity units, PSU)",
                 color="white", fontsize=9)
    cb.outline.set_edgecolor("#888")

    fig.savefig(out, facecolor="black")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--count", type=int, default=None)
    ap.add_argument("--procs", type=int, default=max(1, os.cpu_count() - 3))
    args = ap.parse_args()
    n = args.count if args.count is not None else NFRAMES - args.start
    idx = list(range(args.start, min(args.start + n, NFRAMES)))
    print(f"rendering frames [{idx[0]}..{idx[-1]}] on {args.procs} procs", flush=True)
    if len(idx) <= 2:                       # test path: no pool
        lat, lon, cube, meta = load_months()
        norm = Normalize(vmin=SSS_MIN, vmax=SSS_MAX)
        for i in idx:
            render_frame(i, lat, lon, cube, meta, norm)
        print("wrote", [str(FRAMES / f"frame_{i:04d}.png") for i in idx]); return
    with Pool(args.procs, initializer=_init) as p:
        for k, _ in enumerate(p.imap_unordered(render_frame, idx, chunksize=8), 1):
            if k % 40 == 0:
                print(f"  {k}/{len(idx)}", flush=True)
    print(f"DONE -> {FRAMES}", flush=True)


if __name__ == "__main__":
    main()
