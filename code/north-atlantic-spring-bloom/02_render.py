#!/usr/bin/env python
"""
Where the Ocean Blooms -- the North Atlantic Spring Bloom around the Azores
--------------------------------------------------------------------------
Azores-centered recreation of NASA-SVS ocean-color / "Super Blooms" (svs 10971)
and the SeaWiFS North Atlantic Bloom.  A globe that opens close over the Azores
and pulls back to reveal the North Atlantic greening: each spring, winter-churned
nutrients plus returning light trigger one of Earth's largest phytoplankton
blooms across the subpolar North Atlantic, while the subtropical water around the
Azores stays a clear blue "ocean desert".  The 12-month chlorophyll climatology
cycles once, so the bloom erupts and fades through the seasons.

Reuses the VIIRS ocean-color monthly climatology (data/chl_clim.nc) built for the
global chlorophyll piece (25 ocean_chlorophyll_viz), symlinked.
Data: NASA VIIRS (Suomi-NPP) chlorophyll-a monthly climatology, 2016-2021.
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
from scipy.ndimage import gaussian_filter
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

CHL_MIN, CHL_MAX = 0.03, 12.0       # mg m^-3, log-scaled; focused on the N Atlantic
START_MONTH  = 0                    # January
MONTH_SPAN   = 7                    # Jan -> Aug: winter quiet builds to the peak bloom,
                                    # so the greening climaxes with the pull-back reveal

AZ_LON, AZ_LAT = -28.0, 38.5        # the Azores
SENSOR = "NASA VIIRS (Suomi-NPP) ocean color"
YEARS  = "2016–2021"

# camera keyframes: (frac, lon, lat, zoom_km half-height).  Pull-back reveal,
# kept inside the immersive range (ry <= ~3560 km or the Orthographic disk
# pillarboxes into a strip).  Centered a little north of the Azores so the
# subpolar bloom belt AND the islands share the frame.
CAM = [
    (0.00, -30.0, 41.0, 2550.0),    # close over the Azores / subtropical edge
    (0.45, -30.0, 42.5, 3060.0),
    (1.00, -29.5, 43.5, 3560.0),    # pull back: the North Atlantic bloom + Azores
]

MONTHS = ["January","February","March","April","May","June",
          "July","August","September","October","November","December"]

# ------------------------------------------------- ocean-color colormap (OBPG)
_OC = [
    (0.00, "#1b0f3b"), (0.10, "#1f2d8f"), (0.25, "#2166d8"),
    (0.40, "#1fb6d6"), (0.55, "#36c96a"), (0.70, "#c8e14a"),
    (0.84, "#f6a21e"), (0.94, "#e9521a"), (1.00, "#9e1a1a"),
]
OCEAN_CMAP   = LinearSegmentedColormap.from_list("obpg_chl", _OC, N=512)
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
    f = DATA / "chl_clim.nc"
    ds = xr.open_dataset(f)
    chl = ds["chlor_a"]
    lat = chl["lat"].values; lon = chl["lon"].values
    cube = chl.values.astype(np.float32)
    ds.close()
    logc = np.log10(np.clip(cube, CHL_MIN, CHL_MAX))
    logc[~np.isfinite(cube)] = np.nan
    # light nan-aware smooth: knocks down winter high-latitude speckle / seams
    # without blurring the bloom structure
    for m in range(logc.shape[0]):
        a = logc[m]; valid = np.isfinite(a)
        af = np.where(valid, a, 0.0)
        num = gaussian_filter(af, sigma=0.9)
        den = gaussian_filter(valid.astype(np.float32), sigma=0.9)
        with np.errstate(invalid="ignore", divide="ignore"):
            sm = num / den
        sm[den < 0.25] = np.nan
        logc[m] = sm
    print(f"  loaded + smoothed chlorophyll cube {cube.shape}", flush=True)
    return lat, lon, logc


def rgba_texture(logframe, norm):
    rgba = OCEAN_CMAP(norm(logframe))
    rgba[np.isnan(logframe)] = (0, 0, 0, 0)
    return rgba


def month_blend(logc, frac):
    pos = frac * MONTH_SPAN
    a = int(np.floor(pos)); a = min(a, MONTH_SPAN - 1); f = pos - a
    m0, m1 = (START_MONTH + a) % 12, (START_MONTH + a + 1) % 12
    blend = (1 - f) * logc[m0] + f * logc[m1]
    both_nan = np.isnan(logc[m0]) & np.isnan(logc[m1])
    blend = np.where(np.isnan(blend) & ~both_nan,
                     np.nanmean(np.stack([logc[m0], logc[m1]]), axis=0), blend)
    return blend, (m0 if f < 0.5 else m1)


_W = {}
def _init():
    lat, lon, logc = load_months()
    _W.update(lat=lat, lon=lon, logc=logc,
              norm=Normalize(vmin=np.log10(CHL_MIN), vmax=np.log10(CHL_MAX)))

def render_frame(i, lat=None, lon=None, logc=None, norm=None):
    if logc is None:
        lat, lon, logc, norm = _W["lat"], _W["lon"], _W["logc"], _W["norm"]
    out = FRAMES / f"frame_{i:04d}.png"
    if out.exists():
        return
    frac = i / (NFRAMES - 1)
    loncen, latcen, zk = camera_at(frac)
    blend, mo_idx = month_blend(logc, frac)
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

    mk_a = float(np.clip((frac - 0.05) / 0.12, 0, 1))
    if mk_a > 0:
        ax.plot(AZ_LON, AZ_LAT, marker="o", markersize=6, markerfacecolor="none",
                markeredgecolor="white", markeredgewidth=1.4, alpha=mk_a,
                transform=ccrs.PlateCarree(), zorder=6)
        ax.text(AZ_LON + 1.4, AZ_LAT - 1.4, "Azores", color="white", fontsize=12,
                weight="bold", alpha=mk_a, transform=ccrs.PlateCarree(), zorder=6,
                ha="left", va="top")

    fig.text(0.5, 0.955, "Where the Ocean Blooms",
             ha="center", color="white", fontsize=22, weight="bold")
    fig.text(0.5, 0.915,
             f"The North Atlantic spring bloom around the Azores  ·  {SENSOR}",
             ha="center", color="white", fontsize=11,
             bbox=dict(facecolor="black", alpha=0.45, edgecolor="none",
                       boxstyle="round,pad=0.35"))
    fig.text(0.015, 0.845,
             "Each spring, nutrients and returning light trigger a vast\n"
             "phytoplankton bloom across the North Atlantic.  The Azores sit\n"
             "at its edge.   green/red = life-rich   ·   blue = clear ocean desert",
             ha="left", va="top", color="#cfe", fontsize=10, linespacing=1.4)

    _bb = dict(facecolor="black", alpha=0.4, edgecolor="none",
               boxstyle="round,pad=0.3")
    fig.text(0.875, 0.56, MONTHS[mo_idx], ha="center", va="center",
             color="white", fontsize=24, weight="bold", bbox=_bb)
    fig.text(0.875, 0.515, "climatological monthly mean", ha="center", va="center",
             color="#cfe", fontsize=10, bbox=_bb)
    fig.text(0.875, 0.482, f"average of {YEARS}", ha="center", va="center",
             color="#9ab", fontsize=10, bbox=_bb)

    cax = fig.add_axes([0.08, 0.06, 0.28, 0.022])
    cb = mpl.colorbar.ColorbarBase(cax, cmap=OCEAN_CMAP, norm=norm,
                                   orientation="horizontal")
    cb.set_ticks([np.log10(x) for x in (0.03, 0.1, 0.3, 1, 3, 10)])
    cax.set_xticklabels(["0.03","0.1","0.3","1","3","10"], color="white", fontsize=8)
    cb.set_label("chlorophyll-a  (milligrams per cubic meter, log scale)",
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
    if len(idx) <= 2:
        lat, lon, logc = load_months()
        norm = Normalize(vmin=np.log10(CHL_MIN), vmax=np.log10(CHL_MAX))
        for i in idx:
            render_frame(i, lat, lon, logc, norm)
        print("wrote", [str(FRAMES / f"frame_{i:04d}.png") for i in idx]); return
    with Pool(args.procs, initializer=_init) as p:
        for k, _ in enumerate(p.imap_unordered(render_frame, idx, chunksize=8), 1):
            if k % 40 == 0:
                print(f"  {k}/{len(idx)}", flush=True)
    print(f"DONE -> {FRAMES}", flush=True)


if __name__ == "__main__":
    main()
