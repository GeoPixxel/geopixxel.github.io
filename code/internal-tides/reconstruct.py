"""
Reconstruct hourly internal-tide sea-surface height (SSH) from the HRET v8.1
harmonic constants (Zaron 2019; Ray & Zaron 2016), following Zaron's documented
convention:   h(t) = f * [ re*cos(theta) + im*sin(theta) ]
with theta = V (equilibrium argument) + u (nodal angle), f = nodal factor.

Used to recreate NASA SVS #4879 "Internal Tides: Global Views" with newer data.
"""
import numpy as np
import xarray as xr
import datetime

HRET_PATH = "/Users/priyankashukla/Documents/miscellaneous/internal_tides_2026/data/HRET8.1_compressed.nc"

# Dominant internal-tide constituents carried by HRET (semidiurnal + diurnal).
# MA2/MB2 are small seasonal modulations of M2 -> negligible over a 24h loop.
CONSTITUENTS = ["m2", "s2", "k1", "o1"]
HRET_KEYS    = {"m2": "M2", "s2": "S2", "k1": "K1", "o1": "O1"}


def _mjd(dt):
    """Modified Julian Date from a datetime (UTC)."""
    a = (14 - dt.month) // 12
    y = dt.year + 4800 - a
    m = dt.month + 12 * a - 3
    jdn = (dt.day + (153 * m + 2) // 5 + 365 * y + y // 4 - y // 100
           + y // 400 - 32045)
    frac = (dt.hour + dt.minute / 60 + dt.second / 3600) / 24.0
    return jdn + frac - 0.5 - 2400000.5


def load_constants(stride=1):
    """Load HRET real/imag constants on a (lat, lon) grid, optionally strided."""
    ds = xr.open_dataset(HRET_PATH)
    lat = ds["latitude"].values[::stride]
    lon = ds["longitude"].values[::stride]
    re, im = {}, {}
    for c in CONSTITUENTS:
        k = HRET_KEYS[c]
        re[c] = ds[f"{k}re"].values[::stride, ::stride].astype(np.float64)
        im[c] = ds[f"{k}im"].values[::stride, ::stride].astype(np.float64)
    ds.close()
    # HRET uses NaN/zeros off-grid; make missing -> 0 so they drop out of the sum
    for c in CONSTITUENTS:
        re[c] = np.nan_to_num(re[c])
        im[c] = np.nan_to_num(im[c])
    return lat, lon, re, im


def _args(mjd):
    """theta (rad) and nodal factor f for each constituent at a given MJD."""
    import pyTMD.constituents as C
    pu, pf, G = C.arguments(np.array([mjd]), CONSTITUENTS, corrections="GOT")
    theta = np.deg2rad(G[0]) + pu[0]          # V + u  (radians)
    f = pf[0]                                  # nodal modulation factor
    return {c: (theta[i], f[i]) for i, c in enumerate(CONSTITUENTS)}


def tide_hour(re, im, mjd):
    """SSH field (metres) at one instant from preloaded constants."""
    a = _args(mjd)
    h = np.zeros_like(re[CONSTITUENTS[0]])
    for c in CONSTITUENTS:
        th, f = a[c]
        h += f * (re[c] * np.cos(th) + im[c] * np.sin(th))
    return h


def hourly_stack(stride=1, start="2026-09-22", n_hours=24):
    """Return (lat, lon, stack[n_hours, nlat, nlon]) of SSH in cm."""
    lat, lon, re, im = load_constants(stride=stride)
    y, m, d = map(int, start.split("-"))
    base = datetime.datetime(y, m, d)
    stack = np.empty((n_hours, lat.size, lon.size), np.float32)
    for h in range(n_hours):
        mjd = _mjd(base + datetime.timedelta(hours=h))
        stack[h] = (tide_hour(re, im, mjd) * 100.0).astype(np.float32)  # m -> cm
    return lat, lon, stack


if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    OUT = "/Users/priyankashukla/Documents/miscellaneous/internal_tides_2026/frames"

    lat, lon, stack = hourly_stack(stride=4, n_hours=24)   # ~0.2 deg for a quick check
    print("grid:", lat.size, "x", lon.size, " stack:", stack.shape)
    print("SSH cm  min/max:", np.nanmin(stack), np.nanmax(stack),
          " 99.5pct abs:", np.nanpercentile(np.abs(stack), 99.5))

    snap = stack[0]
    # SVS-style dark-blue -> white sequential map with transparency near zero
    base = LinearSegmentedColormap.from_list(
        "itide", ["#06183a", "#0a3a7a", "#2f7fc0", "#8fc4e8", "#ffffff"])
    VLIM = 0.75  # cm, matches SVS transparency/colour window [-0.75, 0.75]
    norm = (np.clip(snap, -VLIM, VLIM) + VLIM) / (2 * VLIM)
    rgba = base(norm)
    alpha = np.clip(np.abs(snap) / VLIM, 0, 1) ** 0.8   # fade out weak signal
    rgba[..., 3] = alpha

    fig, ax = plt.subplots(figsize=(14, 7), dpi=110)
    ax.set_facecolor("#dfeefc")  # sky blue backdrop for the check
    ax.imshow(rgba, extent=[lon.min(), lon.max(), lat.min(), lat.max()],
              origin="lower", interpolation="bilinear")
    ax.set_title("HRET v8.1 internal-tide SSH (hour 0) — validation")
    ax.set_xlim(lon.min(), lon.max()); ax.set_ylim(-66, 66)
    fig.savefig(f"{OUT}/validate_snapshot.png", bbox_inches="tight")
    print("wrote", f"{OUT}/validate_snapshot.png")
