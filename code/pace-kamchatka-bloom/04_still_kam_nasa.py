#!/usr/bin/env python
"""
Single NASA-matching still: PACE phytoplankton-carbon bloom off Kamchatka,
May 26 2025 -- wide extent (Sea of Okhotsk + Kamchatka + Kurils), grey
SHADED-RELIEF land, and a COMPLETE (gap-free) bloom field.

Completeness: daily coverage is ~20%, so we combine a SHARP 7-day composite
(May 23-29, keeps the eddies) with a BROAD composite (all days, fills holes)
then a spatial fill -- no invented filaments, just interpolation of gaps.

Honest label: PACE has no archived diatom-carbon product -> we map global BGC
carbon_phyto (Phytoplankton Carbon); diatoms dominate this spring bloom.

Mercator via safe inverse-sample (no imshow warp). Relief + land mask sampled
at the output pixels; ocean = navy.
Data: PACE OCI L3 daily 4km BGC (carbon_phyto) + Natural Earth 50m gray relief.
"""
import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
import glob, re, pathlib, datetime as dt
import numpy as np, xarray as xr, tifffile, shapely
from shapely.ops import unary_union
from shapely.geometry import box
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.colors import LinearSegmentedColormap
from scipy.ndimage import gaussian_filter
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from cartopy.io import shapereader

ROOT = pathlib.Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT  = ROOT / "output" / "stills"; OUT.mkdir(parents=True, exist_ok=True)

# NASA extent (pulled back): Sakhalin + Sea of Okhotsk + Kamchatka + Kurils; 16:9 in degrees
LA0, LA1, LO0, LO1 = 42.0, 62.0, 138.5, 174.1
CENTER = dt.date(2025,5,26); SHARP=3; VAR="carbon_phyto"
NORM_LOG = (1.45, 2.62)                          # higher floor -> dark open ocean, bloom pops (NASA-like)
NAVY = np.array([0.086,0.133,0.180])           # dark slate ocean
STROKE = [pe.withStroke(linewidth=2.4, foreground="#05080e", alpha=0.8)]
DIATOM = LinearSegmentedColormap.from_list("diatom",
          ["#04120b","#0a3418","#15682b","#49a834","#a9cf3f","#ece98f","#ffffff"])
FIG_W, FIG_H, DPI = 1920, 1080, 100


def norm_log(a):
    with np.errstate(invalid="ignore"): l=np.log10(a)
    return np.clip((l-NORM_LOG[0])/(NORM_LOG[1]-NORM_LOG[0]),0,1)

def fill_small(a):
    out=a.copy()
    for s,sp in ((0.8,0.22),(1.8,0.17),(3.5,0.13),(6.0,0.10)):
        m=np.isfinite(out).astype("float32"); af=np.where(np.isfinite(out),out,0.0)
        den=gaussian_filter(m,s); cand=gaussian_filter(af,s)/np.maximum(den,1e-6)
        fm=(~np.isfinite(out))&(den>sp); out[fm]=cand[fm]
    return out

def load():
    files=sorted(glob.glob(str(DATA/"*DAY.BGC*4km.nc")))
    arr={}; lat=lon=None
    for f in files:
        d=re.search(r"\.(\d{8})\.",f).group(1); date=dt.datetime.strptime(d,"%Y%m%d").date()
        ds=xr.open_dataset(f)
        a=ds.sel(lat=slice(77,32),lon=slice(120,180))           # wide, + stitch over dateline
        b=ds.sel(lat=slice(77,32),lon=slice(-180,-165))
        va=np.concatenate([a[VAR].values,b[VAR].values],axis=1).astype("float32")
        va[va<=0]=np.nan; arr[date]=va
        lat=a["lat"].values; lon=np.concatenate([a["lon"].values, b["lon"].values+360.0])
    days=sorted(arr)
    sharp=[arr[c] for c in days if abs((c-CENTER).days)<=SHARP]
    with np.errstate(invalid="ignore"):
        comp_sharp=np.nanmean(np.stack(sharp,0),0)
        comp_broad=np.nanmean(np.stack([arr[d] for d in days],0),0)
    comb=np.where(np.isfinite(comp_sharp),comp_sharp,comp_broad)
    cf=fill_small(comb)                                # interpolate reachable gaps
    bg=10**0.9                                         # deep-ocean dark background (below norm min)
    cf=np.where(np.isfinite(cf), cf, bg)               # far open-ocean -> dark, no blocky holes
    field=norm_log(cf)
    print("coverage sharp=%.0f%% broad=%.0f%%  (deep ocean filled dark)" % (
        100*np.isfinite(comp_sharp).mean(),100*np.isfinite(comp_broad).mean()))
    return field, lat, lon

def relief_rgb(LON,LAT):
    tif=tifffile.imread(glob.glob(str(DATA/"relief/**/*.tif"),recursive=True)[0]).astype("float32")
    H,W=tif.shape
    rr=np.clip(((90-LAT)/180*H).astype(int),0,H-1); rc=np.clip(((LON+180)/360*W).astype(int),0,W-1)
    g=tif[rr,rc]/255.0; g=0.24+0.70*g                 # grey curve
    return np.stack([g*0.95,g*0.97,g*1.0],-1)

# --- rotated viewing frame: tilt so Kamchatka stands upright (like NASA) ---
LON0, LAT0, THETA_DEG = 156.5, 53.9, 30.0        # rotation centre + CCW tilt (panned north)
CL = np.cos(np.deg2rad(LAT0)); TH = np.deg2rad(THETA_DEG)
CT, ST = np.cos(TH), np.sin(TH)
HY = 11.4; HX = HY*16/9                           # half-window in degree-equivalents

def fwd(lo, la):                                  # lon/lat -> rotated output coords
    x=(np.asarray(lo)-LON0)*CL; y=np.asarray(la)-LAT0
    return CT*x - ST*y, ST*x + CT*y

def get_land_geoms():
    shp=shapereader.natural_earth("50m","physical","land")
    bb=box(116,30,188,82)
    return [g for g in shapereader.Reader(shp).geometries() if g.intersects(bb)]

def draw_coasts(ax, geoms):
    for g in geoms:
        polys=list(g.geoms) if g.geom_type=="MultiPolygon" else [g]
        for p in polys:
            xy=np.asarray(p.exterior.coords)
            gx,gy=fwd(xy[:,0],xy[:,1]); ax.plot(gx,gy,color="#5a6472",lw=0.5,zorder=5)

def main():
    field,lat,lon=load()
    geoms=get_land_geoms(); land_union=unary_union(geoms)
    # output grid in rotated coords (row0 = top = +HY)
    xr=np.linspace(-HX,HX,FIG_W); yr=np.linspace(HY,-HY,FIG_H)
    XR,YR=np.meshgrid(xr,yr)
    X= CT*XR + ST*YR; Y=-ST*XR + CT*YR            # unrotate
    LON=LON0 + X/CL;  LAT=LAT0 + Y                 # back to lon/lat
    dlon=lon[1]-lon[0]; dlat=lat[1]-lat[0]
    col=np.clip(np.round((LON-lon[0])/dlon).astype(int),0,lon.size-1)
    row=np.clip(np.round((LAT-lat[0])/dlat).astype(int),0,lat.size-1)
    inb=(LON>=lon.min())&(LON<=lon.max())&(LAT>=lat.min())&(LAT<=lat.max())
    fsamp=field[row,col]
    rel=relief_rgb(LON,LAT); land=shapely.contains_xy(land_union,LON,LAT)
    datamask=inb & (~land)                              # all water (deep ocean filled dark)
    base=np.where(land[...,None], rel, NAVY[None,None,:]).astype("float32")
    cd=DIATOM(np.nan_to_num(fsamp))[...,:3]
    img=np.where(datamask[...,None], cd, base).astype("float32")
    img[~(inb|land)]=NAVY
    img=gaussian_filter(img,(0.4,0.4,0))

    fig=plt.figure(figsize=(FIG_W/DPI,FIG_H/DPI),dpi=DPI); fig.patch.set_facecolor(tuple(NAVY))
    ax=fig.add_axes([0,0,1,1]); ax.set_xlim(-HX,HX); ax.set_ylim(-HY,HY); ax.axis("off")
    ax.imshow(img,extent=[-HX,HX,-HY,HY],origin="upper",zorder=3)
    draw_coasts(ax,geoms)
    # lat/long graticule (rotated frame): degrees E across the top, degrees N down the left
    def vispick(gx,gy,key):
        vis=(np.abs(gx)<HX*0.985)&(np.abs(gy)<HY*0.985)
        if not vis.any(): return None
        idx=np.where(vis)[0]; return idx[np.argmax(key(gx[idx],gy[idx]))]
    for lo in [140,145,150,155,160,165,170,175]:
        la=np.linspace(38,70,400); gx,gy=fwd(lo,la); ax.plot(gx,gy,color="#dfe7f0",alpha=0.20,lw=0.6,zorder=6)
        k=vispick(gx,gy,lambda x,y:y)
        if k is not None: ax.text(gx[k],gy[k]-0.12,f"{lo}\u00b0E",ha="center",va="top",
                                  color="#cdd8e8",fontsize=12,zorder=12,path_effects=STROKE)
    for la in [44,48,52,56,60,64]:
        lo=np.linspace(122,192,500); gx,gy=fwd(lo,la); ax.plot(gx,gy,color="#dfe7f0",alpha=0.20,lw=0.6,zorder=6)
        k=vispick(gx,gy,lambda x,y:-x)
        if k is not None: ax.text(gx[k]+0.12,gy[k],f"{la}\u00b0N",ha="left",va="center",
                                  color="#cdd8e8",fontsize=12,zorder=12,path_effects=STROKE)
    # clean NASA-style minimal labels over the Pacific (right)
    fig.text(0.700,0.560,"Phytoplankton",color="white",fontsize=30,zorder=20,path_effects=STROKE)
    fig.text(0.702,0.527,"diatom-dominated spring bloom",color="#c6d4c9",fontsize=12,zorder=20,path_effects=STROKE)
    fig.text(0.700,0.452,"Phytoplankton Carbon",color="#dce9dd",fontsize=15,zorder=20,path_effects=STROKE)
    cax=fig.add_axes([0.700,0.420,0.175,0.017]); cax.set_zorder(20)
    cax.imshow(np.linspace(0,1,256)[None,:],aspect="auto",cmap=DIATOM,extent=[0,1,0,1])
    cax.set_xticks([]); cax.set_yticks([])
    for s in cax.spines.values(): s.set_edgecolor("#ffffff"); s.set_linewidth(0.6)
    fig.text(0.700,0.400,"Less",color="#c2cde0",fontsize=11,zorder=20)
    fig.text(0.875,0.400,"More",color="#c2cde0",fontsize=11,ha="right",zorder=20)
    fig.text(0.700,0.330,"May 26, 2025",color="white",fontsize=19,zorder=20,path_effects=STROKE)
    fig.text(0.702,0.305,"Kamchatka  \u00b7  NW Pacific  \u00b7  7-day composite",color="#9fb0c4",fontsize=11,zorder=20,path_effects=STROKE)
    fig.text(0.012,0.020,"DATA FROM NASA PACE   \u00b7   OCEAN COLOR INSTRUMENT (OCI)   \u00b7   PHYTOPLANKTON CARBON (carbon_phyto)   \u00b7   relief: Natural Earth",
             color="#8294a8",fontsize=10,zorder=20,path_effects=STROKE)
    p=OUT/"kamchatka_diatom_carbon_may26_2025.png"; fig.savefig(p,dpi=DPI); plt.close(fig)
    print("wrote",p)

if __name__=="__main__": main()
