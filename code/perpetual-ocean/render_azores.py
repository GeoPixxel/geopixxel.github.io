"""Perpetual Ocean - Azores edition, NASA-SVS style.

Ocean surface-current streaks flowing over a dark Blue Marble globe, colored by
current SPEED (deep indigo -> cyan -> white), advected over a TIME-EVOLVING
NASA/JPL OSCAR field (Jun 1 - Oct 25 2023, interpolated between ~5-day granules
so eddies move).  The camera sweeps up the Gulf Stream and North Atlantic
Current and parks over the Azores plateau, where eddies wrap the islands.

Recreates NASA SVS "Perpetual Ocean 2: Western Boundary Currents" (svs 5425),
re-centered on the Azores.  Adapted from ../../11 marine_heatwave_viz.

Phases (always run with -I; reads downloaded data):
  python -I scripts/render_azores.py test       one frame -> frames/_test.png
  python -I scripts/render_azores.py simulate    integrate particles -> memmaps
  python -I scripts/render_azores.py render       all frames (parallel) -> PNGs
  python -I scripts/render_azores.py render A B    frames [A,B)
  python -I scripts/render_azores.py encode       PNGs -> output mp4
"""
import os, sys, glob, subprocess, datetime as dt
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import matplotlib.patheffects as pe
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.collections import LineCollection
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from scipy.interpolate import RegularGridInterpolator

HERE      = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OSCAR_DIR = os.path.join(HERE, "data", "oscar")
EARTH_PNG = os.path.join(HERE, "data", "basemap", "earth_hr.png")
CUR_NPZ   = os.path.join(HERE, "data", "currents_ts.npz")
FRAMES    = os.path.join(HERE, "frames", "seq")
SIM_DIR   = os.path.join(HERE, "frames", "sim")
OUT_MP4   = os.path.join(HERE, "output", "azores_perpetual_ocean_1080p.mp4")
FFMPEG    = os.path.expanduser("~/miniconda3/envs/melissa_viz/bin/ffmpeg")

PC = ccrs.PlateCarree()

# ------------------------------------------------------------------ config
FPS      = 30
NFRAMES  = 1050                      # ~35 s
REGION   = dict(W=-80, E=-5, S=20, N=55)   # Gulf Stream -> Azores corridor

# particles
NP_PART  = 16000
HIST     = 20                        # trail length (frames)
SPEED_K  = 0.14                      # deg per (m/s) per frame (visible streaking)
AGE_MIN, AGE_MAX = 50, 150

# speed color scale (m/s): Perpetual-Ocean indigo -> cyan -> white
SPD_VMIN, SPD_VMAX = 0.0, 1.1
_SPD_COLORS = ["#0a1636", "#143a84", "#1f74b4", "#49b8cf", "#bdeeff", "#ffffff"]
SPD_CMAP = LinearSegmentedColormap.from_list("ocean_speed", _SPD_COLORS, N=256)

WARP_RES = 1150                      # globe inverse-sample grid
EARTH_DARK = 0.37                    # darken Blue Marble
FG = "#eef2f6"

# Azores archipelago marker
AZ_LON, AZ_LAT = -28.0, 38.5

# camera keyframes: (frac, center_lon, center_lat, halfwidth_metres)
CAM = [
    (0.00, -58.0, 40.0, 7.6e6),      # Gulf Stream separation, western Atlantic
    (0.45, -44.0, 39.0, 6.4e6),      # over the North Atlantic Current
    (0.80, -33.0, 38.2, 4.9e6),      # approaching the Azores
    (1.00, -29.5, 37.8, 4.1e6),      # parked over the Azores
]


def _smooth(a, b, t):
    t = min(max(t, 0.0), 1.0); t = t * t * (3 - 2 * t)
    return a + (b - a) * t


def camera_at(frac):
    for i in range(len(CAM) - 1):
        f0 = CAM[i][0]; f1 = CAM[i + 1][0]
        if f0 <= frac <= f1:
            t = (frac - f0) / max(f1 - f0, 1e-9)
            _, lo0, la0, w0 = CAM[i]; _, lo1, la1, w1 = CAM[i + 1]
            return _smooth(lo0, lo1, t), _smooth(la0, la1, t), _smooth(w0, w1, t)
    return CAM[-1][1:]


# ------------------------------------------------------------------ currents
def build_current_timeseries():
    """Read all OSCAR granules, subset to REGION, stack into (T,lat,lon).
    Cached to data/currents_ts.npz.

    OSCAR stores coords 'lon'/'lat' on dims 'longitude'/'latitude', so we
    swap_dims to make lon/lat the indexing dimensions first."""
    import xarray as xr
    fs = sorted(glob.glob(os.path.join(OSCAR_DIR, "*.nc")))
    Us, Vs, dates = [], [], []
    lon = lat = None
    for p in fs:
        ds = xr.open_dataset(p)
        ds = ds.swap_dims({"longitude": "lon", "latitude": "lat"})
        d = ds.assign_coords(lon=(((ds["lon"] + 180) % 360) - 180)).sortby("lon")
        d = d.sel(lon=slice(REGION["W"], REGION["E"]),
                  lat=slice(REGION["S"], REGION["N"]))
        u = d["u"].squeeze().transpose("lat", "lon").values   # (lat,lon)
        v = d["v"].squeeze().transpose("lat", "lon").values
        Us.append(u.astype("f4")); Vs.append(v.astype("f4"))
        if lon is None:
            lon = d["lon"].values.astype("f4"); lat = d["lat"].values.astype("f4")
        datestr = os.path.basename(p).split("_")[-1].split(".")[0]
        dates.append(datestr)
        ds.close()
    U = np.stack(Us); V = np.stack(Vs)                      # (T,lat,lon)
    if lat[0] > lat[-1]:
        lat = lat[::-1]; U = U[:, ::-1]; V = V[:, ::-1]
    np.savez(CUR_NPZ, lon=lon, lat=lat, U=U, V=V, dates=np.array(dates))
    print("saved", CUR_NPZ, "U", U.shape, "lon", lon.min(), lon.max(),
          "lat", lat.min(), lat.max(), "T", len(dates))


def load_currents():
    if not os.path.exists(CUR_NPZ):
        build_current_timeseries()
    z = np.load(CUR_NPZ, allow_pickle=True)
    return z["lon"], z["lat"], z["U"], z["V"], [str(x) for x in z["dates"]]


def _time_index(frac, T):
    pos = frac * (T - 1)
    a = int(np.floor(pos)); b = min(a + 1, T - 1); w = pos - a
    return a, b, w


def field_at(frac, U, V):
    a, b, w = _time_index(frac, U.shape[0])
    Ut = U[a] if b == a else (1 - w) * U[a] + w * U[b]
    Vt = V[a] if b == a else (1 - w) * V[a] + w * V[b]
    return Ut, Vt


# ------------------------------------------------------------------ simulate
def simulate():
    os.makedirs(SIM_DIR, exist_ok=True)
    lon, lat, U, V, dates = load_currents()
    np.random.seed(42)

    def rand_pos(n):
        return (np.random.uniform(REGION["W"], REGION["E"], n),
                np.random.uniform(REGION["S"], REGION["N"], n))

    plon, plat = rand_pos(NP_PART)
    age = np.random.randint(0, AGE_MAX, NP_PART)
    maxage = np.random.randint(AGE_MIN, AGE_MAX, NP_PART)

    # warm up HIST extra steps so render-frame 0 already has full trails
    TOTAL = NFRAMES + HIST
    pos = np.lib.format.open_memmap(f"{SIM_DIR}/pos.npy", mode="w+",
                                    dtype="f4", shape=(TOTAL, NP_PART, 2))
    spd = np.lib.format.open_memmap(f"{SIM_DIR}/spd.npy", mode="w+",
                                    dtype="f4", shape=(TOTAL, NP_PART))
    ages = np.lib.format.open_memmap(f"{SIM_DIR}/age.npy", mode="w+",
                                     dtype="i2", shape=(TOTAL, NP_PART))
    for i in range(TOTAL):
        frac = max(0, i - HIST) / (NFRAMES - 1)   # warm-up steps use frac 0
        Ut, Vt = field_at(frac, U, V)
        Uf = np.nan_to_num(Ut, nan=0.0); Vf = np.nan_to_num(Vt, nan=0.0)
        fu = RegularGridInterpolator((lat, lon), Uf, bounds_error=False, fill_value=0.0)
        fv = RegularGridInterpolator((lat, lon), Vf, bounds_error=False, fill_value=0.0)
        pts = np.column_stack([plat, plon])
        u = fu(pts); v = fv(pts)
        s = np.hypot(u, v)
        coslat = np.cos(np.radians(plat))
        plon = plon + u * SPEED_K / np.clip(coslat, 0.3, 1.0)
        plat = plat + v * SPEED_K
        age = age + 1
        dead = ((age > maxage) | (s < 0.02) |
                (plon < REGION["W"]) | (plon > REGION["E"]) |
                (plat < REGION["S"]) | (plat > REGION["N"]))
        nd = int(dead.sum())
        if nd:
            nl, na = rand_pos(nd)
            plon[dead] = nl; plat[dead] = na
            age[dead] = 0; maxage[dead] = np.random.randint(AGE_MIN, AGE_MAX, nd)
        pos[i, :, 0] = plon; pos[i, :, 1] = plat
        spd[i] = s
        ages[i] = age
        if i % 150 == 0:
            print(f"sim {i}/{TOTAL}", flush=True)
    pos.flush(); spd.flush(); ages.flush()
    print("SIM DONE", flush=True)


# ------------------------------------------------------------------ render assets
_earth = None
_sim = None
_dates = None


def _assets():
    global _earth, _sim, _dates
    if _earth is None:
        img = mpimg.imread(EARTH_PNG)[..., :3]
        if img.max() > 1.5:
            img = img / 255.0
        _earth = (img * EARTH_DARK).astype("f4")
    if _sim is None:
        _sim = (np.load(f"{SIM_DIR}/pos.npy", mmap_mode="r"),
                np.load(f"{SIM_DIR}/spd.npy", mmap_mode="r"),
                np.load(f"{SIM_DIR}/age.npy", mmap_mode="r"))
    if _dates is None:
        _, _, _, _, _dates = load_currents()
    return _earth, _sim, _dates


def _make_ax(fig, clon, clat, halfwidth):
    proj = ccrs.Orthographic(clon, clat)
    ax = fig.add_axes([0, 0, 1, 1], projection=proj)
    hw = halfwidth; hh = hw * 9 / 16
    ax.set_xlim(-hw, hw); ax.set_ylim(-hh, hh)
    ax.set_facecolor("black")
    return ax


def _draw_globe(ax, earth):
    """Safe globe: inverse-sample the Blue Marble in projected coords (no
    PlateCarree img warp, which segfaults on this env's cartopy)."""
    proj = ax.projection
    x0, x1 = ax.get_xlim(); y0, y1 = ax.get_ylim()
    xs = np.linspace(x0, x1, WARP_RES); ys = np.linspace(y1, y0, WARP_RES)  # origin upper
    X, Y = np.meshgrid(xs, ys)
    ll = PC.transform_points(proj, X.ravel(), Y.ravel())
    lon = ll[:, 0].reshape(WARP_RES, WARP_RES)
    lat = ll[:, 1].reshape(WARP_RES, WARP_RES)
    disk = np.isfinite(lon) & np.isfinite(lat)
    loni = np.where(disk, lon, 0.0); lati = np.where(disk, lat, 0.0)

    H, W = earth.shape[:2]
    rx = ((loni + 180.0) / 360.0 * W).astype(int) % W
    ry = np.clip(((90.0 - lati) / 180.0 * H).astype(int), 0, H - 1)
    body = earth[ry, rx]                                   # (res,res,3)

    out = np.zeros((WARP_RES, WARP_RES, 4), "f4")
    out[..., :3] = body
    out[..., 3] = disk.astype("f4")
    ax.imshow(out, extent=[x0, x1, y0, y1], transform=proj, origin="upper",
              zorder=0, interpolation="bilinear")
    # faint ocean darkening + coastline (geometry transforms are safe)
    ax.add_feature(cfeature.OCEAN.with_scale("50m"), facecolor="#05101c",
                   alpha=0.45, zorder=1)
    ax.add_feature(cfeature.COASTLINE.with_scale("10m"),
                   edgecolor="#aeb6c0", linewidth=0.45, alpha=0.7, zorder=6)


def _trail_lc(ax, i):
    (pos, spd, age) = _assets()[1]
    s = i + HIST                                           # sim index (warm-up offset)
    proj = ax.projection
    k0 = max(0, s - HIST + 1)
    frames = list(range(k0, s + 1))
    ages_now = age[s]
    svals = np.asarray(spd[s])
    norm = Normalize(SPD_VMIN, SPD_VMAX)
    rgba_all = SPD_CMAP(norm(svals))                       # (Np,4)

    xy = {}
    for f in frames:
        ll = np.asarray(pos[f])
        p = proj.transform_points(PC, ll[:, 0], ll[:, 1])
        xy[f] = p[:, :2]

    segs, cols, lws = [], [], []
    for sk in range(1, len(frames)):
        f_prev, f_cur = frames[sk - 1], frames[sk]
        back = s - f_prev
        valid = ages_now >= back
        a_pts = xy[f_prev][valid]; b_pts = xy[f_cur][valid]
        if len(a_pts) == 0:
            continue
        seg = np.stack([a_pts, b_pts], axis=1)
        fade = max(1.0 - (back - 1) / HIST, 0.0)
        c = rgba_all[valid].copy()
        # faster currents glow; quiet water fades toward black (less stippling)
        sv = np.clip(svals[valid] / SPD_VMAX, 0.0, 1.0)
        c[:, 3] = (0.10 + 0.90 * fade) * (0.10 + 0.90 * sv ** 1.3)
        segs.append(seg); cols.append(c)
        lws.append(0.55 + 0.9 * fade)
    if not segs:
        return None
    S = np.concatenate(segs, axis=0); C = np.concatenate(cols, axis=0)
    LW = np.concatenate([np.full(len(s), w) for s, w in zip(segs, lws)])
    return LineCollection(S, colors=C, linewidths=LW, zorder=7, capstyle="round")


def _frac_date(frac, dates):
    a, b, w = _time_index(frac, len(dates))
    ds = dates[a] if w < 0.5 else dates[b]
    return dt.datetime.strptime(ds, "%Y%m%d")


def render_one(i, test=False):
    earth, _, dates = _assets()
    out = f"{FRAMES}/_test.png" if test else f"{FRAMES}/f{i:05d}.png"
    if not test and os.path.exists(out):
        return out

    frac = i / (NFRAMES - 1)
    clon, clat, hw = camera_at(frac)

    fig = plt.figure(figsize=(19.2, 10.8), dpi=100)
    fig.patch.set_facecolor("black")
    ax = _make_ax(fig, clon, clat, hw)
    _draw_globe(ax, earth)

    lc = _trail_lc(ax, i)
    if lc is not None:
        ax.add_collection(lc)

    # Azores marker + label
    ax.plot(AZ_LON, AZ_LAT, marker="o", markersize=4, markerfacecolor="none",
            markeredgecolor=FG, markeredgewidth=1.1, transform=PC, zorder=9)
    ax.text(AZ_LON + 1.2, AZ_LAT + 0.8, "Azores", color=FG, fontsize=13,
            weight="bold", transform=PC, zorder=9,
            path_effects=[pe.withStroke(linewidth=2.5, foreground="black")])

    # ---- titles / credits / date / colorbar
    fig.text(0.02, 0.945, "Perpetual Ocean: Currents of the Azores",
             color=FG, fontsize=30, weight="bold",
             path_effects=[pe.withStroke(linewidth=3, foreground="black")])
    fig.text(0.02, 0.905,
             "Ocean surface currents of the North Atlantic, flowing from the "
             "Gulf Stream to the Azores, colored by speed",
             color=FG, fontsize=15,
             path_effects=[pe.withStroke(linewidth=2.5, foreground="black")])
    d = _frac_date(frac, dates)
    fig.text(0.02, 0.06, d.strftime("%d %B %Y"), color=FG, fontsize=24,
             weight="bold", family="DejaVu Sans Mono",
             path_effects=[pe.withStroke(linewidth=3, foreground="black")])
    fig.text(0.02, 0.03,
             "Surface currents: NASA / Jet Propulsion Laboratory "
             "Ocean Surface Current Analyses Real-time (OSCAR)   |   "
             "Blue Marble: NASA Earth Observatory",
             color=FG, fontsize=10, alpha=0.82,
             path_effects=[pe.withStroke(linewidth=2, foreground="black")])

    # legend panel + speed colorbar
    panel = fig.add_axes([0.725, 0.085, 0.255, 0.085]); panel.axis("off")
    panel.add_patch(plt.Rectangle((0, 0), 1, 1, transform=panel.transAxes,
                    facecolor="#060a10", alpha=0.55, edgecolor="none"))
    cax = fig.add_axes([0.745, 0.115, 0.205, 0.02])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=Normalize(SPD_VMIN, SPD_VMAX),
                      cmap=SPD_CMAP), cax=cax, orientation="horizontal",
                      ticks=[0, 0.5, 1.0])
    cb.set_label("Surface current speed (metres per second)",
                 color=FG, fontsize=10.5)
    cb.ax.xaxis.set_tick_params(color=FG, labelcolor=FG, labelsize=9)
    cb.outline.set_edgecolor("#8a929b")

    fig.savefig(out, facecolor="black")
    plt.close(fig)
    return out


def render_range(a, b):
    os.makedirs(FRAMES, exist_ok=True)
    for i in range(a, b):
        render_one(i)
        if i % 50 == 0:
            print(f"render {i}", flush=True)


def render_parallel(nprocs=None):
    from multiprocessing import Pool
    os.makedirs(FRAMES, exist_ok=True)
    nprocs = nprocs or max(1, (os.cpu_count() or 4) - 2)
    print(f"rendering {NFRAMES} frames on {nprocs} procs ...", flush=True)
    with Pool(nprocs) as p:
        for k, _ in enumerate(p.imap_unordered(render_one, range(NFRAMES),
                                               chunksize=4)):
            if k % 50 == 0:
                print(f"  done {k}/{NFRAMES}", flush=True)
    print("RENDER DONE", flush=True)


def encode():
    os.makedirs(os.path.dirname(OUT_MP4), exist_ok=True)
    cmd = [FFMPEG, "-y", "-framerate", str(FPS),
           "-i", f"{FRAMES}/f%05d.png",
           "-c:v", "h264_videotoolbox", "-b:v", "14M", "-pix_fmt", "yuv420p",
           "-vf", "scale=1920:1080", OUT_MP4]
    subprocess.run(cmd, check=True)
    print("DONE ->", OUT_MP4)


if __name__ == "__main__":
    import warnings; warnings.filterwarnings("ignore")
    cmd = sys.argv[1] if len(sys.argv) > 1 else "test"
    if cmd == "build":
        build_current_timeseries()
    elif cmd == "simulate":
        simulate()
    elif cmd == "test":
        _assets()
        n = int(sys.argv[2]) if len(sys.argv) > 2 else int(NFRAMES * 0.88)
        print("wrote", render_one(n, test=True))
    elif cmd == "render":
        if len(sys.argv) >= 4:
            render_range(int(sys.argv[2]), int(sys.argv[3]))
        else:
            render_parallel()
    elif cmd == "encode":
        encode()
