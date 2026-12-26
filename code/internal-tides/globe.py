"""
Globe renderer for the internal-tides recreation (NASA SVS #4879 style),
with a sky-blue background around the Earth.

Approach: a smooth, coarse ETOPO-displaced sphere carries a HIGH-RESOLUTION
equirectangular texture (grey relief land + light-blue shelves + uniform deep
ocean + HRET v8.1 tide beams + engraved coastlines/borders). Texture mipmap
filtering anti-aliases the fine 50-100 km beams -> clean, crisp, no moire.

Colours are matched to the original SVS colorbar; only the background is sky-blue.

Run modes:
  python globe.py hero            -> single hero frame (frames/hero.png)
  python globe.py animate [secs]  -> full rotating 24h loop (frames + mp4)
"""
import sys, os
import numpy as np
import xarray as xr
from matplotlib.colors import LinearSegmentedColormap

sys.path.insert(0, os.path.dirname(__file__))
import reconstruct as R

ROOT  = "/Users/priyankashukla/Documents/miscellaneous/internal_tides_2026"
ETOPO = f"{ROOT}/topo/ETOPO_2022_60s_bed.nc"

# -------- configuration --------
TEX_DEG  = 1.0 / 12.0    # texture/tide resolution 0.0833 deg (exact /5 of ETOPO)
GEO_DEG  = 0.5           # geometry (sphere mesh) resolution -> smooth
EXAG     = 12.0          # vertical exaggeration of the relief (SVS cites 15x)
R_EARTH  = 6371000.0
CLIM     = 5.0           # cm, tide COLOUR range (legend -5..+5)
ALIM     = 0.75          # cm, tide TRANSPARENCY window (SVS filters small values)
SKY      = "#9ecbe8"     # sky-blue background around the globe (the only change)
IMG_SIZE = (1280, 720)
SS       = 2             # supersampling factor for the final frame

NLON = int(round(360 / TEX_DEG));  NLAT = int(round(180 / TEX_DEG))    # texture
GNLON = int(round(360 / GEO_DEG)); GNLAT = int(round(180 / GEO_DEG))   # geometry

# tide colormap sampled from the original SVS #4879 colorbar:
# dark navy (-5 cm) -> mid blue (0) -> white (+5 cm), sequential.
_ANCHORS = [
    (0.0, (0, 1, 2)), (0.1, (0, 5, 11)), (0.2, (0, 25, 48)),
    (0.3, (0, 54, 92)), (0.4, (0, 84, 137)), (0.5, (12, 114, 167)),
    (0.6, (19, 143, 196)), (0.7, (77, 174, 215)), (0.8, (145, 207, 232)),
    (0.9, (211, 236, 246)), (1.0, (255, 255, 255)),
]
TIDE_CMAP = LinearSegmentedColormap.from_list(
    "itide_svs", [(p, tuple(c / 255 for c in rgb)) for p, rgb in _ANCHORS])

_LINEMASK = None    # engraved coastline/border mask at texture res (set in prep)


# -------- grids & relief --------
def _tex_grid():
    lon = (np.arange(NLON) + 0.5) * TEX_DEG
    lat = -90 + (np.arange(NLAT) + 0.5) * TEX_DEG
    return lon, lat


def _coarsen(a, ny, nx):
    H, W = a.shape
    a = a[:H - H % ny, :W - W % nx]
    H, W = a.shape
    return a.reshape(ny, H // ny, nx, W // nx).mean(axis=(1, 3))


def load_relief(nlat, nlon, smooth=0.8):
    """ETOPO elevation (m) block-averaged onto an (nlat, nlon) grid, lon 0..360."""
    ds = xr.open_dataset(ETOPO)
    zname = [v for v in ds.data_vars if ds[v].ndim == 2][0]
    latn = "lat" if "lat" in ds.coords else [c for c in ds.coords if "lat" in c.lower()][0]
    lonn = "lon" if "lon" in ds.coords else [c for c in ds.coords if "lon" in c.lower()][0]
    zv = ds[zname].values.astype(np.float32)
    if ds[latn].values[0] > ds[latn].values[-1]:
        zv = zv[::-1, :]
    if ds[lonn].values.min() < 0:                 # -180..180 -> 0..360
        zv = np.roll(zv, zv.shape[1] // 2, axis=1)
    ds.close()
    relief = _coarsen(zv, nlat, nlon).astype(np.float32)
    if smooth:
        from scipy.ndimage import gaussian_filter
        relief = gaussian_filter(relief, sigma=smooth, mode="wrap")
    return relief


def hillshade(z, dx_deg, az=315, alt=45):
    az, alt = np.deg2rad(360 - az + 90), np.deg2rad(alt)
    gy, gx = np.gradient(z * 4.5e-4, dx_deg)
    slope = np.pi / 2 - np.arctan(np.hypot(gx, gy))
    aspect = np.arctan2(-gx, gy)
    hs = np.sin(alt) * np.sin(slope) + np.cos(alt) * np.cos(slope) * np.cos(az - aspect)
    return np.clip(hs, 0, 1)


def base_colors(relief):
    """Static RGB base at texture res: grey relief land, clean blue ocean."""
    land = relief >= 0
    hs = hillshade(relief, TEX_DEG)

    lz = np.clip(relief / 3800.0, 0, 1)                  # light grey land
    grey = 0.56 + 0.40 * lz
    land_rgb = np.stack([grey, grey, grey], -1) * (0.88 + 0.20 * hs)[..., None]

    depth = -relief                                      # clean ocean
    shelf = np.clip((depth - 100.0) / 400.0, 0, 1)
    shallow = np.array([0.60, 0.76, 0.88])
    deep    = np.array([0.13, 0.28, 0.47])
    ocean_rgb = shallow * (1 - shelf)[..., None] + deep * shelf[..., None]

    rgb = np.where(land[..., None], land_rgb, ocean_rgb)
    return np.clip(rgb, 0, 1).astype(np.float32), land


def engrave_mask():
    """Rasterise coastlines + country borders onto the texture grid (0..1)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import cartopy.crs as ccrs
    import cartopy.feature as cf
    dpi = 100
    fig = plt.figure(figsize=(NLON / dpi, NLAT / dpi), dpi=dpi)
    ax = fig.add_axes([0, 0, 1, 1], projection=ccrs.PlateCarree())
    ax.set_global(); ax.set_extent([-180, 180, -90, 90], crs=ccrs.PlateCarree())
    ax.add_feature(cf.COASTLINE, linewidth=0.5, edgecolor="black")
    ax.add_feature(cf.BORDERS, linewidth=0.3, edgecolor="black")
    ax.patch.set_facecolor("white"); ax.axis("off")
    fig.canvas.draw()
    buf = np.asarray(fig.canvas.buffer_rgba())[..., :3]
    plt.close(fig)
    mask = np.clip(1.0 - buf.mean(2) / 255.0, 0, 1)
    mask = mask[::-1, :]                                  # -> lat ascending
    mask = np.roll(mask, -(mask.shape[1] // 2), axis=1)  # -180..180 -> 0..360
    if mask.shape != (NLAT, NLON):
        from scipy.ndimage import zoom
        mask = zoom(mask, (NLAT / mask.shape[0], NLON / mask.shape[1]), order=1)
    return mask.astype(np.float32)


# -------- tide --------
def tide_rgba(ssh_cm):
    norm = (np.clip(ssh_cm, -CLIM, CLIM) + CLIM) / (2 * CLIM)
    rgba = TIDE_CMAP(norm)
    rgba[..., 3] = np.clip(np.abs(ssh_cm) / ALIM, 0, 1)
    return rgba


def composite(base_rgb, land, ssh_cm):
    """Texture image (NLAT,NLON,3 uint8): base + tide over ocean + engraved map."""
    out = base_rgb.copy()
    t = tide_rgba(ssh_cm)
    a = np.where(land[..., None], 0.0, t[..., 3][..., None])
    out = out * (1 - a) + t[..., :3] * a
    if _LINEMASK is not None:
        la = (_LINEMASK * 0.80)[..., None]
        out = out * (1 - la) + np.array([0.04, 0.08, 0.13]) * la
    return (np.clip(out, 0, 1) * 255).astype(np.uint8)


# -------- geometry & texture --------
def _close2d(a):
    a = np.concatenate([a, a[:, :1]], axis=1)
    south = np.full((1, a.shape[1]), a[0].mean(), a.dtype)
    north = np.full((1, a.shape[1]), a[-1].mean(), a.dtype)
    return np.concatenate([south, a, north], axis=0)


def build_sphere():
    """Smooth coarse ETOPO-displaced sphere with equirectangular texture coords."""
    import pyvista as pv
    glon = (np.arange(GNLON) + 0.5) * GEO_DEG
    glat = -90 + (np.arange(GNLAT) + 0.5) * GEO_DEG
    relief = _close2d(load_relief(GNLAT, GNLON, smooth=1.0))
    lon_c = np.append(glon, glon[0] + 360.0)
    lat_p = np.concatenate([[-90.0], glat, [90.0]])
    LON, LAT = np.meshgrid(np.deg2rad(lon_c), np.deg2rad(lat_p))
    r = 1.0 + (relief * EXAG) / R_EARTH
    x = r * np.cos(LAT) * np.cos(LON)
    y = r * np.cos(LAT) * np.sin(LON)
    z = r * np.sin(LAT)
    grid = pv.StructuredGrid(x, y, z)
    # derive texture coords from the actual point positions (order-independent)
    pts = grid.points
    px, py, pz = pts[:, 0], pts[:, 1], pts[:, 2]
    rr = np.sqrt(px * px + py * py + pz * pz)
    lon = np.mod(np.degrees(np.arctan2(py, px)), 360.0)
    latd = np.degrees(np.arcsin(np.clip(pz / rr, -1, 1)))
    u = lon / 360.0
    v = (latd + 90.0) / 180.0
    grid.active_texture_coordinates = np.c_[u, v].astype(np.float32)
    return grid


def make_texture(img):
    """pv.Texture from an (NLAT,NLON,3) uint8 image (row0=south), mipmapped."""
    import pyvista as pv
    tex = pv.Texture(np.ascontiguousarray(img[::-1]))   # flip: texture v up
    try:
        tex.interpolate = True
        tex.mipmap = True
    except Exception:
        pass
    return tex


# -------- rendering --------
def _plotter():
    import pyvista as pv
    pv.OFF_SCREEN = True
    p = pv.Plotter(off_screen=True,
                   window_size=[IMG_SIZE[0] * SS, IMG_SIZE[1] * SS])
    p.set_background(SKY)
    try:
        p.enable_anti_aliasing("ssaa")
    except Exception:
        pass
    return p


def _set_cam(p, az):
    p.camera_position = "yz"
    p.camera.elevation = 10
    p.camera.zoom(1.4)
    p.camera.azimuth = az


def _frame(p, t_hours):
    from PIL import Image
    import overlay as OV
    arr = p.screenshot(return_img=True)
    if SS != 1:
        arr = np.asarray(Image.fromarray(arr).resize(IMG_SIZE, Image.LANCZOS))
    return OV.draw_overlay(arr, t_hours)


def prep():
    global _LINEMASK
    lon, lat = _tex_grid()
    relief = load_relief(NLAT, NLON, smooth=0.6)
    base_rgb, land = base_colors(relief)
    _LINEMASK = engrave_mask()
    tlat, tlon, tre, tim = R.load_constants(stride=1)
    yi = np.clip(np.searchsorted(tlat, lat), 0, tlat.size - 1)
    xi = np.clip(np.searchsorted(tlon, lon), 0, tlon.size - 1)
    re = {c: tre[c][np.ix_(yi, xi)] for c in R.CONSTITUENTS}
    im = {c: tim[c][np.ix_(yi, xi)] for c in R.CONSTITUENTS}
    return base_rgb, land, re, im


def ssh_at(re, im, mjd):
    return R.tide_hour(re, im, mjd) * 100.0


if __name__ == "__main__":
    import datetime, subprocess
    from PIL import Image
    mode = sys.argv[1] if len(sys.argv) > 1 else "hero"
    base_rgb, land, re, im = prep()
    grid = build_sphere()
    BASE_AZ = 200.0

    if mode == "hero":
        mjd = R._mjd(datetime.datetime(2026, 9, 22, 6))
        tex = make_texture(composite(base_rgb, land, ssh_at(re, im, mjd)))
        p = _plotter()
        p.add_mesh(grid, texture=tex, lighting=False,
                   ambient=1.0, diffuse=0.0, specular=0.0)
        _set_cam(p, BASE_AZ)
        Image.fromarray(_frame(p, 6.0)).save(f"{ROOT}/frames/hero.png")
        print("wrote", f"{ROOT}/frames/hero.png")
        p.close()

    elif mode == "animate":
        FPS = 30
        SECONDS = float(sys.argv[2]) if len(sys.argv) > 2 else 30.0
        N = int(FPS * SECONDS)
        SPINS = 1.0
        FRM = f"{ROOT}/frames/anim"
        os.makedirs(FRM, exist_ok=True)

        base = datetime.datetime(2026, 9, 22)
        hourly = np.stack([ssh_at(re, im, R._mjd(base + datetime.timedelta(hours=h)))
                           for h in range(24)]).astype(np.float32)
        print("precomputed hourly tide fields", hourly.shape)

        p = _plotter()
        tex = make_texture(composite(base_rgb, land, hourly[0]))
        actor = p.add_mesh(grid, texture=tex, lighting=False,
                           ambient=1.0, diffuse=0.0, specular=0.0)
        for i in range(N):
            frac = i / N
            tf = frac * 24.0
            h0 = int(np.floor(tf)) % 24
            h1 = (h0 + 1) % 24
            w = tf - np.floor(tf)
            ssh = (1 - w) * hourly[h0] + w * hourly[h1]
            actor.texture = make_texture(composite(base_rgb, land, ssh))
            _set_cam(p, BASE_AZ + 360.0 * SPINS * frac)
            p.render()
            Image.fromarray(_frame(p, tf)).save(f"{FRM}/f{i:05d}.png")
            if i % 30 == 0:
                print(f"frame {i}/{N}", flush=True)
        p.close()

        out = f"{ROOT}/output/internal_tides_2026_{IMG_SIZE[0]}x{IMG_SIZE[1]}.mp4"
        subprocess.run([
            "ffmpeg", "-y", "-framerate", str(FPS), "-i", f"{FRM}/f%05d.png",
            "-c:v", "h264_videotoolbox", "-b:v", "12M", "-pix_fmt", "yuv420p", out
        ], check=True)
        print("wrote", out)
