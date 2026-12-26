#!/usr/bin/env python
"""
PACE phytoplankton-carbon eddy field off Kamchatka / the Kuril Islands
(NW Pacific), late-May 2025 spring bloom -- a replication of NASA's "Diatom
Carbon" scene from PACE_Tour_h264.mp4.

Honest labelling: PACE has no archived diatom-carbon product. We map the global
BGC **carbon_phyto** (total Phytoplankton Carbon); in this spring bloom diatoms
dominate the carbon, so it mirrors NASA's scene -- labelled "Phytoplankton
Carbon (diatom-dominated spring bloom)", not "Diatom Carbon".

Daily coverage is ~20% (cloudy subarctic spring), so each frame is a 7-day
CENTRED ROLLING COMPOSITE; sliding the window forward animates the eddies
evolving while keeping the field complete. Mercator projection via safe
inverse-sample (no imshow warp -> avoids the cartopy img_transform segfault).

Data: NASA PACE OCI L3 daily mapped BGC, 4 km (PACE_OCI_L3M_BGC, OB.DAAC).
Usage: python 02_render_kam.py [--sample N]
"""
import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
import sys, re, glob, pathlib, argparse, datetime as dt
import numpy as np
import xarray as xr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyBboxPatch, Ellipse, Circle
from scipy.ndimage import gaussian_filter
import cartopy.crs as ccrs
import cartopy.feature as cfeature

ROOT = pathlib.Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
FR   = ROOT / "output" / "frames"
FR.mkdir(parents=True, exist_ok=True)

# NW Pacific: Kamchatka / Kuril / Oyashio
LA0, LA1, LO0, LO1 = 44.0, 59.5, 148.0, 170.0
LON_GRID = [150,155,160,165,170]; LAT_GRID = [45,50,55]
NAVY, LAND, COAST = "#0a1420", "#2b2e33", "#474c55"
STROKE = [pe.withStroke(linewidth=2.6, foreground="#05080e", alpha=0.85)]
NORM_LOG = (1.0, 2.55)                         # log10 carbon_phyto (mg m^-3)
K = 7                                          # rolling composite window (days)
VAR = "carbon_phyto"
SUBT = "Kamchatka  ·  NW Pacific  ·  44\u201359.5\u00b0N, 148\u2013170\u00b0E"

DIATOM = LinearSegmentedColormap.from_list("diatom",
          ["#04120b","#0a3418","#15682b","#49a834","#a9cf3f","#ece98f","#ffffff"])

FIG_W, FIG_H, DPI, FPS = 1920, 1080, 100, 30
FR_PER_STEP, HOLD = 26, 20


def load_days():
    files = sorted(glob.glob(str(DATA/"*DAY.BGC*4km.nc")))
    arr, lat, lon = {}, None, None
    for f in files:
        d = re.search(r"\.(\d{8})\.", f).group(1)
        date = dt.datetime.strptime(d, "%Y%m%d").date()
        ds = xr.open_dataset(f).sel(lat=slice(LA1, LA0), lon=slice(LO0, LO1))
        a = ds[VAR].values.astype("float32"); a[a <= 0] = np.nan
        arr[date] = a
        lat, lon = ds["lat"].values, ds["lon"].values
    return arr, lat, lon


def fill_small(a):
    out = a.copy()
    for sigma, supp in ((0.8,0.22),(1.8,0.18),(3.5,0.14)):
        m = np.isfinite(out).astype("float32"); af = np.where(np.isfinite(out),out,0.0)
        den = gaussian_filter(m,sigma); cand = gaussian_filter(af,sigma)/np.maximum(den,1e-6)
        fm = (~np.isfinite(out)) & (den>supp); out[fm] = cand[fm]
    return out


def norm_log(a):
    with np.errstate(invalid="ignore"): l = np.log10(a)
    return np.clip((l-NORM_LOG[0])/(NORM_LOG[1]-NORM_LOG[0]), 0, 1)


def build_composites(arr):
    days = sorted(arr)
    dayset = set(days)
    centers = [d for d in days if sum((d+dt.timedelta(k)) in dayset
                                      for k in range(-(K//2), K//2+1)) >= 4]
    comps, labels = [], []
    for c in centers:
        stk = [arr[c+dt.timedelta(k)] for k in range(-(K//2), K//2+1) if c+dt.timedelta(k) in dayset]
        with np.errstate(invalid="ignore"):
            comp = np.nanmean(np.stack(stk,0), 0)
        comps.append(norm_log(fill_small(comp)))
        labels.append(c.strftime("%d %b %Y"))
    allmean = np.nanmean(np.stack([arr[d] for d in days],0),0)
    ocean = gaussian_filter(np.isfinite(allmean).astype("float32"), 0.6)
    return comps, labels, ocean


def mercator_sampler(lat, lon):
    """Precompute nearest-neighbour gather indices PlateCarree grid -> Mercator pixels."""
    proj = ccrs.Mercator()
    fig = plt.figure(figsize=(FIG_W/DPI, FIG_H/DPI), dpi=DPI)
    ax = fig.add_axes([0,0,1,1], projection=proj)
    ax.set_extent([LO0, LO1, LA0, LA1], crs=ccrs.PlateCarree())
    x0,x1 = ax.get_xlim(); y0,y1 = ax.get_ylim()
    plt.close(fig)
    xs = np.linspace(x0, x1, FIG_W); ys = np.linspace(y1, y0, FIG_H)   # upper origin
    Xm, Ym = np.meshgrid(xs, ys)
    ll = ccrs.PlateCarree().transform_points(proj, Xm.ravel(), Ym.ravel())
    LON = ll[:,0].reshape(FIG_H, FIG_W); LAT = ll[:,1].reshape(FIG_H, FIG_W)
    dlon = lon[1]-lon[0]; dlat = lat[1]-lat[0]                         # dlat<0 (descending)
    col = np.round((LON - lon[0]) / dlon).astype(int)
    row = np.round((LAT - lat[0]) / dlat).astype(int)
    valid = (col>=0)&(col<lon.size)&(row>=0)&(row<lat.size)
    return proj, (x0,x1,y0,y1), row.clip(0,lat.size-1), col.clip(0,lon.size-1), valid


def sample_rgba(field, ocean, row, col, valid):
    f = field[row, col]; oc = ocean[row, col]
    rgba = DIATOM(np.nan_to_num(f)); rgba[...,3] = np.where(valid, oc, 0.0)
    return rgba


def diatom_motif(fig):
    cx, cy, r = 0.085, 0.52, 0.058
    fig.patches.append(Circle((cx,cy), r, transform=fig.transFigure, facecolor="#0c2740",
                       edgecolor="#5b7fa0", linewidth=1.2, alpha=0.92, zorder=19))
    e = Ellipse((cx,cy), r*1.5, r*0.5, angle=38, transform=fig.transFigure, fill=False,
                edgecolor="#dCE8f5", linewidth=1.3, zorder=20); fig.add_artist(e)
    for t in np.linspace(-0.8,0.8,9):                          # striae
        ex = np.cos(np.deg2rad(38+90)); ey = np.sin(np.deg2rad(38+90))
        px = cx + t*r*0.75*np.cos(np.deg2rad(38)); py = cy + t*r*0.75*np.sin(np.deg2rad(38))
        fig.add_artist(plt.Line2D([px-0.010*ex,px+0.010*ex],[py-0.010*ey,py+0.010*ey],
                       transform=fig.transFigure, color="#a7c6e0", linewidth=0.6, zorder=20))
    fig.text(cx, cy-r-0.028, "pennate diatom", color="#c3d4e6", fontsize=11, ha="center",
             zorder=20, path_effects=STROKE)


def make_figure(lat, lon):
    proj, (x0,x1,y0,y1), row, col, valid = mercator_sampler(lat, lon)
    fig = plt.figure(figsize=(FIG_W/DPI, FIG_H/DPI), dpi=DPI); fig.patch.set_facecolor(NAVY)
    ax = fig.add_axes([0,0,1,1], projection=proj)
    ax.set_extent([LO0, LO1, LA0, LA1], crs=ccrs.PlateCarree()); ax.set_facecolor(NAVY)
    im = ax.imshow(np.zeros((FIG_H,FIG_W,4),"float32"), extent=[x0,x1,y0,y1],
                   transform=proj, origin="upper", zorder=3)
    ax.add_feature(cfeature.NaturalEarthFeature("physical","land","50m"),
                   facecolor=LAND, edgecolor=COAST, linewidth=0.6, zorder=5)
    ax.gridlines(xlocs=LON_GRID, ylocs=LAT_GRID, linewidth=0.5, color="white",
                 alpha=0.15, linestyle=(0,(2,5)), zorder=6)
    for lo in LON_GRID[:-1]:
        ax.text(lo, LA0+0.7, f"{lo}\u00b0E", color="#c3d0e2", fontsize=12, ha="center",
                va="bottom", transform=ccrs.PlateCarree(), zorder=7, path_effects=STROKE)
    for la in LAT_GRID:
        ax.text(LO1-0.5, la, f"{la}\u00b0N", color="#c3d0e2", fontsize=12, ha="right",
                va="center", transform=ccrs.PlateCarree(), zorder=7, path_effects=STROKE)
    # title (top-right, NASA layout)
    fig.text(0.965, 0.90, "Phytoplankton", color="white", fontsize=44, weight="bold",
             ha="right", zorder=20, path_effects=STROKE)
    # info panel top-left
    fig.patches.append(FancyBboxPatch((0.022,0.845),0.40,0.12, transform=fig.transFigure,
        boxstyle="round,pad=0.006,rounding_size=0.012", facecolor="#05080e", alpha=0.42,
        edgecolor="#2a3340", linewidth=1.0, zorder=18))
    fig.text(0.037, 0.918, "Spring bloom off Kamchatka", color="white", fontsize=20,
             weight="bold", zorder=20, path_effects=STROKE)
    fig.text(0.037, 0.884, SUBT, color="#9fb0c4", fontsize=12.5, zorder=20)
    fig.text(0.037, 0.858, "7-day rolling composite  ·  eddies stirring the diatom bloom",
             color="#9fb0c4", fontsize=12, zorder=20)
    # colourbar bottom-right
    cax = fig.add_axes([0.70, 0.095, 0.235, 0.022]); cax.set_zorder(20)
    cax.imshow(np.linspace(0,1,256)[None,:], aspect="auto", cmap=DIATOM, extent=[0,1,0,1])
    cax.set_xticks([]); cax.set_yticks([])
    for s in cax.spines.values(): s.set_edgecolor("#ffffff"); s.set_linewidth(0.6)
    fig.text(0.70, 0.128, "Phytoplankton Carbon", color="#cfe6d8", fontsize=17, weight="bold",
             zorder=20, path_effects=STROKE)
    fig.text(0.70, 0.074, "Less", color="#c2cde0", fontsize=12, zorder=20)
    fig.text(0.935, 0.074, "More", color="#c2cde0", fontsize=12, ha="right", zorder=20)
    dtext = fig.text(0.5, 0.055, "", color="white", fontsize=26, ha="center", weight="bold",
                     zorder=20, path_effects=STROKE)
    fig.text(0.022, 0.028, "DATA FROM NASA PACE   ·   OCEAN COLOR INSTRUMENT (OCI)   ·   PHYTOPLANKTON CARBON (carbon_phyto)",
             color="#9fb0c4", fontsize=11.5, zorder=20, path_effects=STROKE)
    return fig, im, dtext, (row, col, valid)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--sample", type=int, default=0)
    args = ap.parse_args()
    arr, lat, lon = load_days()
    comps, labels, ocean = build_composites(arr)
    print(f"days={len(arr)} composites={len(comps)} grid={ocean.shape} "
          f"oceanfrac={ocean.mean():.2f}  centers {labels[0]} .. {labels[-1]}")
    fig, im, dtext, (row,col,valid) = make_figure(lat, lon)

    seq = []
    for _ in range(HOLD): seq.append(0.0)
    for i in range(len(comps)-1):
        for f in range(FR_PER_STEP): seq.append(i + f/FR_PER_STEP)
    for _ in range(HOLD): seq.append(float(len(comps)-1))
    print(f"frames={len(seq)} ({len(seq)/FPS:.1f}s)")

    if args.sample:
        idx = np.linspace(0, len(seq)-1, args.sample).astype(int)
        seq = [seq[i] for i in idx]; outdir = ROOT/"output"/"preview"; outdir.mkdir(exist_ok=True)
    else:
        outdir = FR
    for n, pos in enumerate(seq):
        i0 = int(np.floor(pos)); t = pos-i0; i1 = min(i0+1, len(comps)-1)
        fld = (1-t)*comps[i0] + t*comps[i1]
        im.set_data(sample_rgba(fld, ocean, row, col, valid))
        dtext.set_text(labels[i0] if t < 0.5 else labels[i1])
        fig.savefig(outdir/f"f{n:05d}.png", dpi=DPI)
        if n % 50 == 0: print(f"  frame {n}/{len(seq)}  {dtext.get_text()}", flush=True)
    print("RENDER DONE", outdir)


if __name__ == "__main__":
    main()
