"""The Ocean's Hidden Weather: Eddies Around the Azores, NASA-SVS style.

Sea surface height reveals the ocean's mesoscale eddies -- swirling vortices
100-300 km across that stir the Atlantic around the Azores.  This shows the
daily sea-level-anomaly field (red = high / warm anticyclonic eddies, blue =
low / cool cyclonic eddies) for Jun-Oct 2023, with pale streaks of the
geostrophic current tracing the flow spiralling around each eddy, zoomed over
the Azores plateau.

Recreates NASA-SVS SWOT sea-surface-height pieces (svs 5538 / 31265), re-centered
on the Azores -- and resolves the mesoscale eddies that the coarse OSCAR field
in the Perpetual Ocean piece could only hint at.  Adapted from
../../40 azores_perpetual_ocean.

Data: sea level anomaly + geostrophic currents (DUACS / Copernicus multimission
altimetry) via NOAA CoastWatch ERDDAP; the class of measurement SWOT now sharpens.

Phases (run with -I):
  python -I scripts/render_eddies.py simulate     integrate particles -> memmaps
  python -I scripts/render_eddies.py test [n]      one frame -> frames/seq/_test.png
  python -I scripts/render_eddies.py render         all frames (parallel) -> PNGs
  python -I scripts/render_eddies.py encode         PNGs -> output mp4
"""
import os, sys, subprocess, datetime as dt
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.collections import LineCollection
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import map_coordinates, gaussian_filter

HERE    = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SSH_NC  = os.path.join(HERE, "data", "ssh_azores_2023.nc")
FRAMES  = os.path.join(HERE, "frames", "seq")
SIM_DIR = os.path.join(HERE, "frames", "sim")
OUT_MP4 = os.path.join(HERE, "output", "azores_swot_eddies_1080p.mp4")
FFMPEG  = os.path.expanduser("~/miniconda3/envs/melissa_viz/bin/ffmpeg")

PC = ccrs.PlateCarree()

# ------------------------------------------------------------------ config
FPS      = 30
NFRAMES  = 1050                      # ~35 s
REGION   = dict(W=-41.9, E=-11.9, S=28.1, N=47.1)   # the downloaded Azores box

NP_PART  = 15000
HIST     = 20
SPEED_K  = 0.16                      # deg per (m/s) per frame
AGE_MIN, AGE_MAX = 50, 150

# sea-level-anomaly diverging colormap: cyclonic (low, blue) -> 0 -> anticyclonic (high, red)
SLA_VMIN, SLA_VMAX = -0.26, 0.26     # metres
_SLA_COLORS = ["#1b2f7a", "#3f6fc0", "#9cc3e6", "#eef2f4",
               "#f4c173", "#e2743a", "#9e1f1f"]
SLA_CMAP = LinearSegmentedColormap.from_list("sla", _SLA_COLORS, N=256)
SLA_ALPHA = 0.90
FEATHER_DEG = 3.0                    # fade the SLA field near the data-box edge

WARP_RES = 1100
FG = "#eef2f6"
OCEAN_DARK = "#05101c"

AZ_LON, AZ_LAT = -28.0, 38.5

# camera keyframes: (frac, center_lon, center_lat, halfwidth_metres)
# gentle push-in over the Azores plateau; box ~1.3e6 m half-width
CAM = [
    (0.00, -28.0, 38.5, 1.18e6),     # Azores region, eddies in context
    (1.00, -28.3, 38.6, 0.98e6),     # closer on the islands and their eddies
]


def _smooth(a, b, t):
    t = min(max(t, 0.0), 1.0); t = t * t * (3 - 2 * t)
    return a + (b - a) * t

def camera_at(frac):
    f0, f1 = CAM[0][0], CAM[1][0]
    t = (frac - f0) / max(f1 - f0, 1e-9)
    _, lo0, la0, w0 = CAM[0]; _, lo1, la1, w1 = CAM[1]
    return _smooth(lo0, lo1, t), _smooth(la0, la1, t), _smooth(w0, w1, t)


# ------------------------------------------------------------------ data
_DATA = {}
def load_data():
    if _DATA:
        return _DATA
    import xarray as xr
    ds = xr.open_dataset(SSH_NC)
    lon = ds["longitude"].values.astype("f4")
    lat = ds["latitude"].values.astype("f4")
    U = ds["ugos"].values.astype("f4")      # (T,lat,lon)
    V = ds["vgos"].values.astype("f4")
    SLA = ds["sla"].values.astype("f4")
    dates = [dt.datetime.utcfromtimestamp(int(t) / 1e9)
             for t in ds["time"].values.astype("datetime64[ns]").astype("int64")]
    ds.close()
    if lat[0] > lat[-1]:
        lat = lat[::-1]; U = U[:, ::-1]; V = V[:, ::-1]; SLA = SLA[:, ::-1]
    _DATA.update(lon=lon, lat=lat, U=U, V=V, SLA=SLA, dates=dates)
    return _DATA


def _time_index(frac, T):
    pos = frac * (T - 1)
    a = int(np.floor(pos)); b = min(a + 1, T - 1); w = pos - a
    return a, b, w

def field_at(frac, U, V):
    a, b, w = _time_index(frac, U.shape[0])
    Ut = U[a] if b == a else (1 - w) * U[a] + w * U[b]
    Vt = V[a] if b == a else (1 - w) * V[a] + w * V[b]
    return Ut, Vt

def sla_at(frac, SLA):
    a, b, w = _time_index(frac, SLA.shape[0])
    return SLA[a] if b == a else (1 - w) * SLA[a] + w * SLA[b]


# ------------------------------------------------------------------ simulate
def simulate():
    os.makedirs(SIM_DIR, exist_ok=True)
    d = load_data(); lon, lat, U, V = d["lon"], d["lat"], d["U"], d["V"]
    np.random.seed(42)

    def rand_pos(n):
        return (np.random.uniform(REGION["W"], REGION["E"], n),
                np.random.uniform(REGION["S"], REGION["N"], n))

    plon, plat = rand_pos(NP_PART)
    age = np.random.randint(0, AGE_MAX, NP_PART)
    maxage = np.random.randint(AGE_MIN, AGE_MAX, NP_PART)

    TOTAL = NFRAMES + HIST
    pos = np.lib.format.open_memmap(f"{SIM_DIR}/pos.npy", mode="w+",
                                    dtype="f4", shape=(TOTAL, NP_PART, 2))
    spd = np.lib.format.open_memmap(f"{SIM_DIR}/spd.npy", mode="w+",
                                    dtype="f4", shape=(TOTAL, NP_PART))
    ages = np.lib.format.open_memmap(f"{SIM_DIR}/age.npy", mode="w+",
                                     dtype="i2", shape=(TOTAL, NP_PART))
    for i in range(TOTAL):
        frac = max(0, i - HIST) / (NFRAMES - 1)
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
        dead = ((age > maxage) | (s < 0.015) |
                (plon < REGION["W"]) | (plon > REGION["E"]) |
                (plat < REGION["S"]) | (plat > REGION["N"]))
        nd = int(dead.sum())
        if nd:
            nl, na = rand_pos(nd)
            plon[dead] = nl; plat[dead] = na
            age[dead] = 0; maxage[dead] = np.random.randint(AGE_MIN, AGE_MAX, nd)
        pos[i, :, 0] = plon; pos[i, :, 1] = plat
        spd[i] = s; ages[i] = age
        if i % 150 == 0:
            print(f"sim {i}/{TOTAL}", flush=True)
    pos.flush(); spd.flush(); ages.flush()
    print("SIM DONE", flush=True)


# ------------------------------------------------------------------ render
_sim = None
def _sim_assets():
    global _sim
    if _sim is None:
        _sim = (np.load(f"{SIM_DIR}/pos.npy", mmap_mode="r"),
                np.load(f"{SIM_DIR}/spd.npy", mmap_mode="r"),
                np.load(f"{SIM_DIR}/age.npy", mmap_mode="r"))
    return _sim


def _make_ax(fig, clon, clat, halfwidth):
    proj = ccrs.Orthographic(clon, clat)
    ax = fig.add_axes([0, 0, 1, 1], projection=proj)
    hw = halfwidth; hh = hw * 9 / 16
    ax.set_xlim(-hw, hw); ax.set_ylim(-hh, hh)
    ax.set_facecolor("black")
    return ax


def _draw_sla(ax, SLAt, lon, lat):
    """Inverse-sample the SLA field in projected coords (segfault-safe), draw as
    a diverging red/blue eddy field over the dark ocean."""
    ax.add_feature(cfeature.OCEAN.with_scale("50m"), facecolor=OCEAN_DARK, zorder=0)
    proj = ax.projection
    x0, x1 = ax.get_xlim(); y0, y1 = ax.get_ylim()
    xs = np.linspace(x0, x1, WARP_RES); ys = np.linspace(y1, y0, WARP_RES)
    X, Y = np.meshgrid(xs, ys)
    ll = PC.transform_points(proj, X.ravel(), Y.ravel())
    LO = ll[:, 0].reshape(WARP_RES, WARP_RES)
    LA = ll[:, 1].reshape(WARP_RES, WARP_RES)
    disk = np.isfinite(LO) & np.isfinite(LA)
    # bilinear sample into a lightly-smoothed SLA grid (smooth, not blocky)
    nlat, nlon = SLAt.shape
    field = gaussian_filter(SLAt, sigma=0.7)
    rowf = (LA - lat[0]) / (lat[-1] - lat[0]) * (nlat - 1)
    colf = (LO - lon[0]) / (lon[-1] - lon[0]) * (nlon - 1)
    vals = map_coordinates(field, [rowf.ravel(), colf.ravel()], order=1,
                           mode="nearest").reshape(LO.shape)
    inbox = disk & (LO >= lon[0]) & (LO <= lon[-1]) & (LA >= lat[0]) & (LA <= lat[-1])
    # feather alpha toward the box edges so the field fades, not cuts
    dlon = np.minimum(LO - lon[0], lon[-1] - LO)
    dlat = np.minimum(LA - lat[0], lat[-1] - LA)
    taper = np.clip(np.minimum(dlon, dlat) / FEATHER_DEG, 0, 1)
    norm = Normalize(SLA_VMIN, SLA_VMAX, clip=True)
    rgba = SLA_CMAP(norm(vals)).astype("f4")
    rgba[..., 3] = np.where(inbox & np.isfinite(vals), SLA_ALPHA * taper, 0.0)
    ax.imshow(rgba, extent=[x0, x1, y0, y1], transform=proj, origin="upper",
              zorder=1, interpolation="bilinear")
    ax.add_feature(cfeature.LAND.with_scale("10m"), facecolor="#1c1a17", zorder=5)
    ax.add_feature(cfeature.COASTLINE.with_scale("10m"),
                   edgecolor="#b9bfc7", linewidth=0.5, alpha=0.8, zorder=6)


def _trail_lc(ax, i):
    (pos, spd, age) = _sim_assets()
    s = i + HIST
    proj = ax.projection
    k0 = max(0, s - HIST + 1)
    frames = list(range(k0, s + 1))
    ages_now = age[s]
    svals = np.asarray(spd[s])
    SPD_VMAX = 0.6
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
        sv = np.clip(svals[valid] / SPD_VMAX, 0.0, 1.0)
        c = np.empty((len(a_pts), 4), "f4")
        c[:, :3] = 0.96                       # near-white streaks
        c[:, 3] = (0.10 + 0.90 * fade) * (0.12 + 0.88 * sv ** 1.1) * 0.9
        segs.append(seg); cols.append(c)
        lws.append(0.45 + 0.8 * fade)
    if not segs:
        return None
    S = np.concatenate(segs, axis=0); C = np.concatenate(cols, axis=0)
    LW = np.concatenate([np.full(len(s_), w) for s_, w in zip(segs, lws)])
    return LineCollection(S, colors=C, linewidths=LW, zorder=7, capstyle="round")


def render_one(i, test=False):
    d = load_data()
    lon, lat, SLA, dates = d["lon"], d["lat"], d["SLA"], d["dates"]
    out = f"{FRAMES}/_test.png" if test else f"{FRAMES}/f{i:05d}.png"
    if not test and os.path.exists(out):
        return out
    frac = i / (NFRAMES - 1)
    clon, clat, hw = camera_at(frac)
    SLAt = sla_at(frac, SLA)

    fig = plt.figure(figsize=(19.2, 10.8), dpi=100)
    fig.patch.set_facecolor("black")
    ax = _make_ax(fig, clon, clat, hw)
    _draw_sla(ax, SLAt, lon, lat)

    lc = _trail_lc(ax, i)
    if lc is not None:
        ax.add_collection(lc)

    ax.plot(AZ_LON, AZ_LAT, marker="o", markersize=4, markerfacecolor="none",
            markeredgecolor=FG, markeredgewidth=1.1, transform=PC, zorder=9)
    ax.text(AZ_LON + 0.6, AZ_LAT + 0.4, "Azores", color=FG, fontsize=13,
            weight="bold", transform=PC, zorder=9,
            path_effects=[pe.withStroke(linewidth=2.5, foreground="black")])

    fig.text(0.02, 0.945, "The Ocean's Hidden Weather: Eddies of the Azores",
             color=FG, fontsize=29, weight="bold",
             path_effects=[pe.withStroke(linewidth=3, foreground="black")])
    fig.text(0.02, 0.905,
             "Sea surface height reveals swirling ocean eddies; pale streaks "
             "trace the current spiralling around them",
             color=FG, fontsize=15,
             path_effects=[pe.withStroke(linewidth=2.5, foreground="black")])
    a, b, w = _time_index(frac, len(dates))
    dd = dates[a] if w < 0.5 else dates[b]
    fig.text(0.02, 0.06, dd.strftime("%d %B %Y"), color=FG, fontsize=24,
             weight="bold", family="DejaVu Sans Mono",
             path_effects=[pe.withStroke(linewidth=3, foreground="black")])
    fig.text(0.02, 0.03,
             "Sea surface height + geostrophic currents: DUACS / Copernicus "
             "multimission altimetry via NOAA CoastWatch   |   the measurement "
             "NASA's SWOT now sharpens",
             color=FG, fontsize=10, alpha=0.82,
             path_effects=[pe.withStroke(linewidth=2, foreground="black")])

    panel = fig.add_axes([0.715, 0.085, 0.27, 0.095]); panel.axis("off")
    panel.add_patch(plt.Rectangle((0, 0), 1, 1, transform=panel.transAxes,
                    facecolor="#060a10", alpha=0.55, edgecolor="none"))
    cax = fig.add_axes([0.735, 0.12, 0.225, 0.02])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=Normalize(SLA_VMIN * 100, SLA_VMAX * 100),
                      cmap=SLA_CMAP), cax=cax, orientation="horizontal",
                      ticks=[-25, 0, 25])
    cb.set_label("Sea surface height anomaly (cm)   ← cyclonic   anticyclonic →",
                 color=FG, fontsize=10)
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
    nprocs = nprocs or max(1, (os.cpu_count() or 4) - 3)
    print(f"rendering {NFRAMES} frames on {nprocs} procs ...", flush=True)
    with Pool(nprocs) as p:
        for k, _ in enumerate(p.imap_unordered(render_one, range(NFRAMES), chunksize=4)):
            if k % 50 == 0:
                print(f"  done {k}/{NFRAMES}", flush=True)
    print("RENDER DONE", flush=True)


def encode():
    os.makedirs(os.path.dirname(OUT_MP4), exist_ok=True)
    cmd = [FFMPEG, "-y", "-framerate", str(FPS), "-i", f"{FRAMES}/f%05d.png",
           "-c:v", "h264_videotoolbox", "-b:v", "14M", "-pix_fmt", "yuv420p",
           "-vf", "scale=1920:1080", OUT_MP4]
    subprocess.run(cmd, check=True)
    print("RENDER DONE ->", OUT_MP4)


if __name__ == "__main__":
    import warnings; warnings.filterwarnings("ignore")
    cmd = sys.argv[1] if len(sys.argv) > 1 else "test"
    if cmd == "simulate":
        simulate()
    elif cmd == "test":
        os.makedirs(FRAMES, exist_ok=True)
        n = int(sys.argv[2]) if len(sys.argv) > 2 else int(NFRAMES * 0.5)
        print("wrote", render_one(n, test=True))
    elif cmd == "render":
        if len(sys.argv) >= 4:
            render_range(int(sys.argv[2]), int(sys.argv[3]))
        else:
            render_parallel()
    elif cmd == "encode":
        encode()
