#!/usr/bin/env python
"""Thirty Years of a Rising Sea: the Azores and the North Atlantic.

Since 1993, satellites have measured the height of the sea surface to the
millimetre.  In three decades the global ocean has risen about 10 cm -- and
around the Azores it has risen even more.  This Azores-centred globe shows sea
level relative to 1993 (red = higher than 1993, blue = lower) month by month
from 1993 to 2024, as the camera pulls back to reveal the whole North Atlantic,
with the global-mean-sea-level rise climbing alongside.

Recreates NASA-SVS sea-level-rise visualizations, re-centered on the Azores.
Data: NASA SSH reference simple grid v1.1 (NASA_SSH_REF_SIMPLE_GRID_V11,
PO.DAAC), the multi-mission altimetry sea-level record since 1992.
"""
import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
import argparse, pathlib, glob, re
from multiprocessing import Pool
import numpy as np
import xarray as xr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.colors import LinearSegmentedColormap, Normalize
from scipy.ndimage import gaussian_filter
import cartopy.crs as ccrs
import cartopy.feature as cfeature

ROOT   = pathlib.Path(__file__).resolve().parents[1]
DATA   = ROOT / "data"
FRAMES = ROOT / "frames"; FRAMES.mkdir(exist_ok=True)

FIG_W, FIG_H = 1920, 1080
DPI = 100
NFRAMES = 1050
FPS = 30
# North Atlantic window around the Azores (0-360 lon source -> plotted as -lon)
LON0, LON1 = 300.0, 358.0          # -60 .. -2
LAT0, LAT1 = 18.0, 60.0
AZ_LON, AZ_LAT = -28.0, 38.5

SL_VMIN, SL_VMAX = -16.0, 16.0     # cm relative to 1993
_SL_COLORS = ["#1b3a8f", "#2f6fc0", "#8fbfe0", "#f2f4f6",
              "#f6b98f", "#dd5f3a", "#8e1414"]
SL_CMAP = LinearSegmentedColormap.from_list("sl", _SL_COLORS, N=256)
SL_ALPHA = 0.95
FEATHER = 3.0
LAND_COLOR, NODATA = "#1a1916", "#05101e"

CAM = [
    (0.00, -28.0, 38.5, 2250.0),   # over the Azores
    (0.50, -27.0, 40.0, 2900.0),
    (1.00, -26.0, 41.5, 3560.0),   # pulled back to the North Atlantic
]


def _s(a, b, t):
    t = min(max(t, 0.0), 1.0); t = t * t * (3 - 2 * t)
    return a + (b - a) * t

def camera_at(frac):
    for i in range(len(CAM) - 1):
        f0, f1 = CAM[i][0], CAM[i + 1][0]
        if f0 <= frac <= f1:
            t = (frac - f0) / max(f1 - f0, 1e-9)
            _, lo0, la0, z0 = CAM[i]; _, lo1, la1, z1 = CAM[i + 1]
            return _s(lo0, lo1, t), _s(la0, la1, t), _s(z0, z1, t)
    return CAM[-1][1:]


def load_cube():
    fs = sorted(glob.glob(str(DATA / "NASA-SSH*.nc")))
    fs = [f for f in fs if int(re.search(r"_(\d{8})\.nc", f).group(1)[:4]) >= 1993]
    ym = [re.search(r"_(\d{8})\.nc", f).group(1) for f in fs]
    years = np.array([int(d[:4]) for d in ym])
    S = []; lat = lon = None
    for f in fs:
        d = xr.open_dataset(f); a = d["ssha"].values.astype("f4")
        if a.ndim == 3: a = a[0]
        S.append(a)
        if lat is None: lat = d["latitude"].values; lon = d["longitude"].values
        d.close()
    S = np.stack(S)                                   # (T,360,720) metres, 0-360 lon
    # global-mean sea level (area-weighted) relative to 1993, in mm
    w = np.cos(np.radians(lat))[None, :, None]
    wm = np.broadcast_to(w, S.shape); vv = np.isfinite(S)
    gm = (np.nansum(np.where(vv, S * wm, 0), (1, 2)) /
          np.nansum(np.where(vv, wm, 0), (1, 2)))
    ref_g = np.nanmean(gm[years == 1993])
    gmsl = (gm - ref_g) * 1000.0
    ok = np.isfinite(gmsl)                             # interp the odd gap month
    gmsl = np.interp(np.arange(len(gmsl)), np.flatnonzero(ok), gmsl[ok])

    # reference field = 1993 mean; subset the North-Atlantic window
    ref_map = np.nanmean(S[years == 1993], axis=0)
    mla = (lat >= LAT0) & (lat <= LAT1)
    mlo = (lon >= LON0) & (lon <= LON1)
    rel = (S[:, mla][:, :, mlo] - ref_map[mla][:, mlo]) * 100.0   # cm rel 1993
    rlat = lat[mla]; rlon = lon[mlo] - 360.0          # -> -60..-2
    # per-pixel temporal-mean fill of gaps, then temporal + spatial smooth
    tmean = np.nanmean(rel, axis=0)
    rel = np.where(np.isfinite(rel), rel, tmean[None]).astype("f4")
    # 3-month running mean to calm eddy jitter so the rise reads
    k = 3
    pad = np.pad(rel, ((k, k), (0, 0), (0, 0)), mode="edge")
    rel = np.stack([pad[i:i + 2 * k + 1].mean(0) for i in range(len(rel))]).astype("f4")
    for t in range(rel.shape[0]):
        rel[t] = gaussian_filter(np.nan_to_num(rel[t]), 1.5)
    if rlat[0] < rlat[-1]:                             # descending for origin upper
        rlat = rlat[::-1]; rel = rel[:, ::-1]
    print(f"  cube {rel.shape}  GMSL 1993->2024 +{gmsl[-6:].mean():.0f} mm", flush=True)
    return rlat, rlon, rel, gmsl, ym


def _blend(cube, frac):
    pos = frac * (cube.shape[0] - 1)
    a = int(np.floor(pos)); b = min(a + 1, cube.shape[0] - 1); f = pos - a
    fld = cube[a] if b == a else (1 - f) * cube[a] + f * cube[b]
    return fld, (a if f < 0.5 else b)


_W = {}
def _init():
    rlat, rlon, rel, gmsl, ym = load_cube()
    _W.update(rlat=rlat, rlon=rlon, rel=rel, gmsl=gmsl, ym=ym)

def render_frame(i, assets=None):
    A = assets or _W
    rlat, rlon, rel, gmsl, ym = A["rlat"], A["rlon"], A["rel"], A["gmsl"], A["ym"]
    out = FRAMES / f"frame_{i:04d}.png"
    if assets is None and out.exists():
        return
    frac = i / (NFRAMES - 1)
    loncen, latcen, zk = camera_at(frac)
    fld, mi = _blend(rel, frac)
    gnow = gmsl[int(round(frac * (len(gmsl) - 1)))]
    yr = ym[mi][:4]; mon = ym[mi][4:6]

    rgba = SL_CMAP(Normalize(SL_VMIN, SL_VMAX, clip=True)(fld)).astype("f4")
    rgba[..., 3] = SL_ALPHA
    tx = np.clip(np.minimum(rlon - rlon.min(), rlon.max() - rlon) / FEATHER, 0, 1)
    ty = np.clip(np.minimum(rlat - rlat.min(), rlat.max() - rlat) / FEATHER, 0, 1)
    rgba[..., 3] *= np.outer(ty, tx)
    extent = [rlon.min(), rlon.max(), rlat.min(), rlat.max()]

    proj = ccrs.Orthographic(central_longitude=loncen, central_latitude=latcen)
    fig = plt.figure(figsize=(FIG_W / DPI, FIG_H / DPI), dpi=DPI)
    fig.patch.set_facecolor("black")
    ax = fig.add_axes([0, 0, 1, 1], projection=proj)
    ry = zk * 1000.0; rx = ry * (FIG_W / FIG_H)
    ax.set_extent([-rx, rx, -ry, ry], crs=proj)
    ax.patch.set_facecolor(NODATA)
    ax.add_feature(cfeature.OCEAN.with_scale("110m"), facecolor=NODATA, zorder=0)
    ax.imshow(rgba, origin="upper", extent=extent, transform=ccrs.PlateCarree(),
              interpolation="bilinear", zorder=1)
    ax.add_feature(cfeature.LAND.with_scale("50m"), facecolor=LAND_COLOR, zorder=2)
    ax.coastlines("50m", linewidth=0.3, color="#555", zorder=3)
    ax.gridlines(xlocs=range(-180, 181, 10), ylocs=range(-90, 91, 10),
                 linewidth=0.3, color="white", alpha=0.12, zorder=4)

    mk = float(np.clip((frac - 0.03) / 0.1, 0, 1))
    if mk > 0:
        ax.plot(AZ_LON, AZ_LAT, "o", ms=6, mfc="none", mec="white", mew=1.4,
                alpha=mk, transform=ccrs.PlateCarree(), zorder=6)
        ax.text(AZ_LON + 1.2, AZ_LAT - 1.2, "Azores", color="white", fontsize=12,
                weight="bold", alpha=mk, transform=ccrs.PlateCarree(), zorder=6,
                path_effects=[pe.withStroke(linewidth=2.5, foreground="black")])

    fig.text(0.5, 0.955, "Thirty Years of a Rising Sea: the Azores & the North Atlantic",
             ha="center", color="white", fontsize=20, weight="bold",
             path_effects=[pe.withStroke(linewidth=3, foreground="black")])
    fig.text(0.5, 0.915, "Sea level relative to 1993  ·  satellite altimetry, 1993–2024",
             ha="center", color="white", fontsize=12,
             bbox=dict(facecolor="black", alpha=0.4, edgecolor="none",
                       boxstyle="round,pad=0.35"))

    # big year + GMSL counter (top-left)
    fig.text(0.022, 0.845, yr, color="white", fontsize=40, weight="bold",
             family="DejaVu Sans Mono",
             path_effects=[pe.withStroke(linewidth=3, foreground="black")])
    fig.text(0.022, 0.80, "Global mean sea level", color="#dfe7ee", fontsize=12,
             path_effects=[pe.withStroke(linewidth=2, foreground="black")])
    fig.text(0.022, 0.745, f"+{gnow:4.0f} mm", color="#ff8a5c", fontsize=34,
             weight="bold", family="DejaVu Sans Mono",
             path_effects=[pe.withStroke(linewidth=3, foreground="black")])
    fig.text(0.022, 0.715, "since 1993", color="#b9c4ce", fontsize=11,
             path_effects=[pe.withStroke(linewidth=2, foreground="black")])

    # rising GMSL line inset (bottom-left)
    gi = fig.add_axes([0.022, 0.07, 0.26, 0.14])
    gi.patch.set_alpha(0.0)
    nmax = int(round(frac * (len(gmsl) - 1)))
    xx = np.linspace(1993, 2024, len(gmsl))
    gi.plot(xx[:nmax + 1], gmsl[:nmax + 1], color="#ff8a5c", lw=2.2)
    gi.fill_between(xx[:nmax + 1], gmsl[:nmax + 1], SL_VMIN * 0 - 10,
                    color="#ff8a5c", alpha=0.18)
    gi.set_xlim(1993, 2024); gi.set_ylim(-8, 110)
    gi.set_facecolor("none")
    for s in gi.spines.values(): s.set_color("#7a8794")
    gi.spines["top"].set_visible(False); gi.spines["right"].set_visible(False)
    gi.tick_params(colors="#c9d3dc", labelsize=8)
    gi.set_xticks([1993, 2008, 2024]); gi.set_yticks([0, 50, 100])
    gi.set_ylabel("mm", color="#c9d3dc", fontsize=8)
    gi.set_title("Global mean sea-level rise", color="#dfe7ee", fontsize=9, pad=3)

    # colorbar (bottom-right)
    cax = fig.add_axes([0.72, 0.085, 0.235, 0.02])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=Normalize(SL_VMIN, SL_VMAX),
                      cmap=SL_CMAP), cax=cax, orientation="horizontal",
                      ticks=[-15, 0, 15])
    cb.set_label("Sea level vs 1993 (cm)   ← lower    higher →", color="white",
                 fontsize=10)
    cb.ax.xaxis.set_tick_params(color="white", labelcolor="white", labelsize=9)
    cb.outline.set_edgecolor("#8a929b")

    fig.text(0.985, 0.03, "NASA SSH reference grid (multi-mission altimetry) via PO.DAAC",
             ha="right", va="bottom", color="#99a", fontsize=9)

    fig.savefig(out, facecolor="black")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--count", type=int, default=None)
    ap.add_argument("--procs", type=int, default=max(1, os.cpu_count() - 3))
    a = ap.parse_args()
    n = a.count if a.count is not None else NFRAMES - a.start
    idx = list(range(a.start, min(a.start + n, NFRAMES)))
    print(f"render [{idx[0]}..{idx[-1]}] on {a.procs}", flush=True)
    if len(idx) <= 2:
        A = {}; rlat, rlon, rel, gmsl, ym = load_cube()
        A.update(rlat=rlat, rlon=rlon, rel=rel, gmsl=gmsl, ym=ym)
        for i in idx: render_frame(i, A)
        print("wrote", [str(FRAMES / f"frame_{i:04d}.png") for i in idx]); return
    with Pool(a.procs, initializer=_init) as p:
        for k, _ in enumerate(p.imap_unordered(render_frame, idx, chunksize=8), 1):
            if k % 50 == 0: print(f"  {k}/{len(idx)}", flush=True)
    print(f"DONE -> {FRAMES}", flush=True)


if __name__ == "__main__":
    main()
