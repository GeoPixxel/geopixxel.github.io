#!/usr/bin/env python
"""Advect particles through MERRA-2 monthly-mean 50 m winds -> memmaps.

Using 12 monthly means (2023) interpolated across the year, so the streaks
trace the PREVAILING circulation (westerlies, trades) rather than instantaneous
gusts.  Camera-independent lon/lat advection; trails warmed up HIST steps.
Keep the WIN/REGION constants identical to 02_render.py.
"""
import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
import glob, datetime as dt
from pathlib import Path
import numpy as np
import xarray as xr
from scipy.interpolate import RegularGridInterpolator

DATA = Path(__file__).resolve().parent.parent / "data"
SIM  = DATA.parent / "frames" / "sim"; SIM.mkdir(parents=True, exist_ok=True)

WIN_START = dt.datetime(2023, 1, 16)
WIN_END   = dt.datetime(2023, 12, 16)
N_FRAMES  = 1050
REGION = (-62.0, 6.0, 14.0, 60.0)
NP_PART = 24000
HIST = 22
SPEED_K = 0.016
AGE_MIN, AGE_MAX = 55, 160


def _load_winds():
    fs = sorted(glob.glob(str(DATA / "*.nc4")))
    U = []; V = []; T = []
    lat = lon = None
    w, e, s, n = REGION
    for f in fs:
        ds = xr.open_dataset(f)
        la = ds["lat"].values; lo = ds["lon"].values
        yi = np.where((la >= s - 1) & (la <= n + 1))[0]
        xi = np.where((lo >= w - 1) & (lo <= e + 1))[0]
        u = ds["U50M"].values[0, yi][:, xi].astype("f4")
        v = ds["V50M"].values[0, yi][:, xi].astype("f4")
        U.append(u); V.append(v)
        T.append(dt.datetime.utcfromtimestamp(
            ds["time"].values[0].astype("datetime64[s]").astype(int)))
        if lat is None:
            lat = la[yi]; lon = lo[xi]
        ds.close()
    return lon, lat, np.stack(U), np.stack(V), T


def main():
    lon, lat, U, V, T = _load_winds()
    ts = np.array([(t - WIN_START).total_seconds() for t in T])
    span = (WIN_END - WIN_START).total_seconds()
    print(f"winds {U.shape} over {T[0]:%b}..{T[-1]:%b}", flush=True)
    np.random.seed(7)

    def rand(n):
        return (np.random.uniform(REGION[0], REGION[1], n),
                np.random.uniform(REGION[2], REGION[3], n))

    plon, plat = rand(NP_PART)
    age = np.random.randint(0, AGE_MAX, NP_PART)
    maxage = np.random.randint(AGE_MIN, AGE_MAX, NP_PART)

    TOTAL = N_FRAMES + HIST
    pos = np.lib.format.open_memmap(SIM / "pos.npy", mode="w+", dtype="f4", shape=(TOTAL, NP_PART, 2))
    spd = np.lib.format.open_memmap(SIM / "spd.npy", mode="w+", dtype="f4", shape=(TOTAL, NP_PART))
    ages = np.lib.format.open_memmap(SIM / "age.npy", mode="w+", dtype="i2", shape=(TOTAL, NP_PART))
    for i in range(TOTAL):
        frac = max(0, i - HIST) / (N_FRAMES - 1)
        tnow = frac * span
        k = np.clip(np.searchsorted(ts, tnow) - 1, 0, len(ts) - 2)
        wgt = np.clip((tnow - ts[k]) / max(ts[k + 1] - ts[k], 1), 0, 1)
        Ut = (1 - wgt) * U[k] + wgt * U[k + 1]
        Vt = (1 - wgt) * V[k] + wgt * V[k + 1]
        fu = RegularGridInterpolator((lat, lon), Ut, bounds_error=False, fill_value=0.0)
        fv = RegularGridInterpolator((lat, lon), Vt, bounds_error=False, fill_value=0.0)
        pts = np.column_stack([plat, plon])
        u = fu(pts); v = fv(pts); sp = np.hypot(u, v)
        coslat = np.clip(np.cos(np.radians(plat)), 0.3, 1.0)
        plon = plon + u * SPEED_K / coslat
        plat = plat + v * SPEED_K
        age = age + 1
        dead = ((age > maxage) | (sp < 0.3) |
                (plon < REGION[0]) | (plon > REGION[1]) |
                (plat < REGION[2]) | (plat > REGION[3]))
        nd = int(dead.sum())
        if nd:
            nl, na = rand(nd); plon[dead] = nl; plat[dead] = na
            age[dead] = 0; maxage[dead] = np.random.randint(AGE_MIN, AGE_MAX, nd)
        pos[i, :, 0] = plon; pos[i, :, 1] = plat
        spd[i] = sp; ages[i] = age
        if i % 200 == 0:
            print(f"sim {i}/{TOTAL}", flush=True)
    pos.flush(); spd.flush(); ages.flush()
    print("SIM DONE", flush=True)


if __name__ == "__main__":
    main()
