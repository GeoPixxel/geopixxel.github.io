#!/usr/bin/env python
"""The Wind Beneath the Atlantic: an Ocean of Energy.

The open North Atlantic is one of the windiest places on Earth, and the Azores
sit in the thick of it -- in the belt of westerlies that sweeps across the ocean
toward Europe.  This globe shows the average 50-metre wind speed month by month
through 2023 (the height of a wind turbine's lower blades), with the winds
themselves streaming across the sea.  Watch the resource pulse with the seasons:
fierce in winter, gentler in summer, strong all year round.

Recreates NASA-SVS atmosphere visualizations, re-centered on the Azores.
Data: NASA MERRA-2 monthly-mean 50 m winds (M2TMNXSLV), 2023.
"""
import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
import argparse, glob, datetime as dt
from pathlib import Path
from multiprocessing import Pool
import numpy as np
import xarray as xr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, Normalize
from scipy.ndimage import gaussian_filter
import cartopy.crs as ccrs
import cartopy.feature as cfeature

ROOT   = Path(__file__).resolve().parents[1]
DATA   = ROOT / "data"
FRAMES = ROOT / "frames"; FRAMES.mkdir(exist_ok=True)
SIM    = FRAMES / "sim"
PC = ccrs.PlateCarree()

FIG_W, FIG_H = 1920, 1080
DPI = 100
WIN_START = dt.datetime(2023, 1, 16)
WIN_END   = dt.datetime(2023, 12, 16)
N_FRAMES  = 1050
HIST = 22
REGION = (-62.0, 6.0, 14.0, 60.0)
AZ_LON, AZ_LAT = -28.0, 38.5
AZ_BOX = (-32, -24, 36, 41)

VMIN, VMAX = 0.0, 16.0            # 50 m wind speed, m/s
_COLORS = ["#0a2a33", "#12566b", "#1f9ab0", "#49c08a",
           "#c9d64e", "#f2a23a", "#dd4a2a", "#f7d7c8"]
CMAP = LinearSegmentedColormap.from_list("wind", _COLORS, N=256)
ALPHA = 0.92
FEATHER = 3.0
SPD_VMAX = 20.0
NODATA = "#06101c"

CAM = [
    (0.00, -29.0, 40.0, 2900.0),
    (1.00, -27.0, 42.0, 3300.0),
]


def _s(a, b, t):
    t = min(max(t, 0.0), 1.0); t = t * t * (3 - 2 * t)
    return a + (b - a) * t

def camera_at(frac):
    t = (frac - CAM[0][0]) / max(CAM[1][0] - CAM[0][0], 1e-9)
    _, lo0, la0, z0 = CAM[0]; _, lo1, la1, z1 = CAM[1]
    return _s(lo0, lo1, t), _s(la0, la1, t), _s(z0, z1, t)


def load_cube():
    fs = sorted(glob.glob(str(DATA / "*.nc4")))
    w, e, s, n = REGION
    SPD = []; T = []
    lat = lon = None
    for f in fs:
        ds = xr.open_dataset(f)
        la = ds["lat"].values; lo = ds["lon"].values
        yi = np.where((la >= s) & (la <= n))[0]
        xi = np.where((lo >= w) & (lo <= e))[0]
        u = ds["U50M"].values[0, yi][:, xi].astype("f4")
        v = ds["V50M"].values[0, yi][:, xi].astype("f4")
        vu = ds["Var_U50M"].values[0, yi][:, xi].astype("f4")
        vv = ds["Var_V50M"].values[0, yi][:, xi].astype("f4")
        # mean scalar wind speed (RMS) from mean vector + sub-monthly variance
        rms = np.sqrt(np.clip(u * u + v * v + vu + vv, 0, None))
        SPD.append(gaussian_filter(rms, 0.8))
        T.append(dt.datetime.utcfromtimestamp(ds["time"].values[0].astype("datetime64[s]").astype(int)))
        if lat is None:
            lat = la[yi]; lon = lo[xi]
        ds.close()
    spd = np.stack(SPD)
    yb = (lat >= AZ_BOX[2]) & (lat <= AZ_BOX[3]); xb = (lon >= AZ_BOX[0]) & (lon <= AZ_BOX[1])
    az_mean = np.array([float(np.mean(s[yb][:, xb])) for s in spd])
    if lat[0] < lat[-1]:
        lat = lat[::-1]; spd = spd[:, ::-1]
    print(f"  cube {spd.shape}  speed {spd.min():.1f}..{spd.max():.1f} m/s", flush=True)
    return lat, lon, spd, T, az_mean


def _blend(cube, frac):
    pos = frac * (cube.shape[0] - 1)
    a = int(np.floor(pos)); b = min(a + 1, cube.shape[0] - 1); f = pos - a
    fld = cube[a] if b == a else (1 - f) * cube[a] + f * cube[b]
    return fld, f + a


_W = {}
def _init():
    lat, lon, spd, T, az = load_cube()
    _W.update(lat=lat, lon=lon, spd=spd, T=T, az=az,
              pos=np.load(SIM / "pos.npy", mmap_mode="r"),
              spdm=np.load(SIM / "spd.npy", mmap_mode="r"),
              age=np.load(SIM / "age.npy", mmap_mode="r"))


def _draw_wind(ax, i, A):
    pos, spd, age = A["pos"], A["spdm"], A["age"]
    s = i + HIST
    proj = ax.projection
    frames = list(range(max(0, s - HIST + 1), s + 1))
    ages_now = age[s]; svals = np.asarray(spd[s])
    xy = {}
    for f in frames:
        ll = np.asarray(pos[f]); p = proj.transform_points(PC, ll[:, 0], ll[:, 1])
        xy[f] = p[:, :2]
    segs, cols, lws = [], [], []
    for sk in range(1, len(frames)):
        fp, fc = frames[sk - 1], frames[sk]; back = s - fp
        valid = ages_now >= back
        ap, bp = xy[fp][valid], xy[fc][valid]
        if len(ap) == 0:
            continue
        fade = max(1.0 - (back - 1) / HIST, 0.0)
        sv = np.clip(svals[valid] / SPD_VMAX, 0, 1)
        c = np.empty((len(ap), 4), "f4"); c[:, :3] = 0.97
        c[:, 3] = (0.10 + 0.90 * fade) * (0.12 + 0.88 * sv ** 1.05) * 0.80
        segs.append(np.stack([ap, bp], axis=1)); cols.append(c)
        lws.append(0.32 + 0.6 * fade)
    if segs:
        S = np.concatenate(segs); C = np.concatenate(cols)
        LW = np.concatenate([np.full(len(s_), w) for s_, w in zip(segs, lws)])
        ax.add_collection(LineCollection(S, colors=C, linewidths=LW, zorder=5, capstyle="round"))


def render_frame(i, A=None):
    A = A or _W
    lat, lon, spd, T, az = A["lat"], A["lon"], A["spd"], A["T"], A["az"]
    out = FRAMES / f"frame_{i:04d}.png"
    if A is _W and out.exists():
        return
    frac = i / (N_FRAMES - 1)
    loncen, latcen, zk = camera_at(frac)
    fld, fpos = _blend(spd, frac)
    mi = int(round(fpos))
    aznow = np.interp(fpos, np.arange(len(az)), az)
    d = T[min(mi, len(T) - 1)]

    rgba = CMAP(Normalize(VMIN, VMAX, clip=True)(fld)).astype("f4")
    rgba[..., 3] = ALPHA
    tx = np.clip(np.minimum(lon - lon.min(), lon.max() - lon) / FEATHER, 0, 1)
    ty = np.clip(np.minimum(lat - lat.min(), lat.max() - lat) / FEATHER, 0, 1)
    rgba[..., 3] *= np.outer(ty, tx)
    extent = [lon.min(), lon.max(), lat.min(), lat.max()]

    proj = ccrs.Orthographic(central_longitude=loncen, central_latitude=latcen)
    fig = plt.figure(figsize=(FIG_W / DPI, FIG_H / DPI), dpi=DPI)
    fig.patch.set_facecolor("black")
    ax = fig.add_axes([0, 0, 1, 1], projection=proj)
    ry = zk * 1000.0; rx = ry * (FIG_W / FIG_H)
    ax.set_extent([-rx, rx, -ry, ry], crs=proj)
    ax.patch.set_facecolor(NODATA)
    ax.add_feature(cfeature.OCEAN.with_scale("110m"), facecolor=NODATA, zorder=0)
    ax.imshow(rgba, origin="upper", extent=extent, transform=PC, interpolation="bilinear", zorder=1)
    ax.add_feature(cfeature.LAND.with_scale("50m"), facecolor="none", zorder=2)
    ax.coastlines("50m", linewidth=0.4, color="#333", zorder=3)
    ax.gridlines(xlocs=range(-180, 181, 10), ylocs=range(-90, 91, 10),
                 linewidth=0.3, color="white", alpha=0.10, zorder=4)

    _draw_wind(ax, i, A)

    ax.plot(AZ_LON, AZ_LAT, marker="*", ms=13, mfc="white", mec="black", mew=0.6,
            transform=PC, zorder=7)
    ax.text(AZ_LON + 1.2, AZ_LAT - 1.8, "Azores", color="white", fontsize=12,
            weight="bold", transform=PC, zorder=7,
            path_effects=[pe.withStroke(linewidth=2.5, foreground="black")])

    fig.text(0.5, 0.955, "The Wind Beneath the Atlantic: an Ocean of Energy",
             ha="center", color="white", fontsize=20, weight="bold",
             path_effects=[pe.withStroke(linewidth=3, foreground="black")])
    fig.text(0.5, 0.915, "Average 50 m wind speed  ·  2023  ·  power in the wind ∝ speed³",
             ha="center", color="white", fontsize=12,
             bbox=dict(facecolor="black", alpha=0.4, edgecolor="none", boxstyle="round,pad=0.35"))
    fig.text(0.022, 0.86, f"{d:%B %Y}", color="white", fontsize=30, weight="bold",
             family="DejaVu Sans Mono", path_effects=[pe.withStroke(linewidth=3, foreground="black")])
    fig.text(0.022, 0.80, "Azores wind resource", color="#dfe7ee", fontsize=12,
             path_effects=[pe.withStroke(linewidth=2, foreground="black")])
    fig.text(0.022, 0.745, f"{aznow:4.1f} m/s", color="#8fe6b0", fontsize=36, weight="bold",
             family="DejaVu Sans Mono", path_effects=[pe.withStroke(linewidth=3, foreground="black")])
    fig.text(0.022, 0.715, "mean wind at 50 m", color="#b9c4ce", fontsize=11,
             path_effects=[pe.withStroke(linewidth=2, foreground="black")])

    cax = fig.add_axes([0.72, 0.085, 0.235, 0.02])
    cbar = fig.colorbar(plt.cm.ScalarMappable(norm=Normalize(VMIN, VMAX), cmap=CMAP),
                        cax=cax, orientation="horizontal", ticks=[0, 4, 8, 12, 16])
    cbar.set_label("Mean 50 m wind speed (m/s)  ·  windier →", color="white", fontsize=10)
    cbar.ax.xaxis.set_tick_params(color="white", labelcolor="white", labelsize=9)
    cbar.outline.set_edgecolor("#8a929b")
    fig.text(0.985, 0.03, "NASA MERRA-2 monthly-mean 50 m winds", ha="right", va="bottom",
             color="#99a", fontsize=9)

    fig.savefig(out, facecolor="black")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--count", type=int, default=None)
    ap.add_argument("--procs", type=int, default=max(1, os.cpu_count() - 3))
    a = ap.parse_args()
    n = a.count if a.count is not None else N_FRAMES - a.start
    idx = list(range(a.start, min(a.start + n, N_FRAMES)))
    print(f"render [{idx[0]}..{idx[-1]}] on {a.procs}", flush=True)
    if len(idx) <= 2:
        A = {}; lat, lon, spd, T, az = load_cube()
        A.update(lat=lat, lon=lon, spd=spd, T=T, az=az,
                 pos=np.load(SIM / "pos.npy", mmap_mode="r"),
                 spdm=np.load(SIM / "spd.npy", mmap_mode="r"),
                 age=np.load(SIM / "age.npy", mmap_mode="r"))
        for i in idx: render_frame(i, A)
        print("wrote", [str(FRAMES / f"frame_{i:04d}.png") for i in idx]); return
    with Pool(a.procs, initializer=_init) as p:
        for k, _ in enumerate(p.imap_unordered(render_frame, idx, chunksize=8), 1):
            if k % 50 == 0: print(f"  {k}/{len(idx)}", flush=True)
    print(f"DONE -> {FRAMES}", flush=True)


if __name__ == "__main__":
    main()
