"""Config for the Western Europe (Germany / Belgium) July-2021 flood visualization.

A recreation of NASA SVS #3850 ("Extreme Russian Fires and Pakistan Floods Linked
Meteorologically"), re-centered on the Rhineland / Ardennes. Same look: MERRA-2 2-meter
temperature as a filled SVS-rainbow colour field + 10-meter winds as flowing white
particle streaks on an orthographic globe, with GPM IMERG rainfall painted directly
on the globe AND a rainfall "gauge" callout over the flood zone.

The event: on 12-15 July 2021 a slow-moving low ("Bernd") was cut off from the
jet stream and stalled over western Germany, Belgium, Luxembourg and the eastern
Netherlands, wringing out deep moisture over the hills of the Eifel and the
Ardennes. On the night of 14-15 July the Ahr -- a small river in Rhineland-
Palatinate -- and the Vesdre in eastern Belgium rose many metres in hours, erasing
villages (Schuld, Altenahr, Bad Neuenahr-Ahrweiler) and flooding Erftstadt and
Verviers. More than 220 people died, the deadliest flood in Germany and Belgium
in generations. Not a hot event -- a cool, rain-soaked northwest Europe: here the
rain, not the temperature, is the whole story.
"""
import datetime as dt

PROJ = "/Users/priyankashukla/Documents/miscellaneous/germany_floods_2021"
DATA = PROJ + "/data"
MERRA_DIR = DATA + "/merra2"
IMERG_DIR = DATA + "/imerg"
FRAMES_DIR = PROJ + "/frames/seq"
SIM_DIR = PROJ + "/frames/sim"
OUTPUT_DIR = PROJ + "/output"

BASEMAP_TIF = "/Users/priyankashukla/Documents/miscellaneous/13 brown_ocean_helene/data/basemap/GRAY_HR_SR_OB_DR.tif"
SOI_SHP = "/Users/priyankashukla/Documents/miscellaneous/India/91/STATE_BOUNDARY.shp"
DRAW_SOI = False      # not India: use Natural Earth country borders only (draw_borders)
BORDER_SCALE = "50m"  # finer coastline/borders for this tight W-Europe view

# ---------------- data products ----------------
MERRA_SHORT = "M2T1NXSLV"       # MERRA-2 hourly single-level (T2M, U10M, V10M)
MERRA_VER = "5.12.4"
IMERG_SHORT = "GPM_3IMERGDF"    # IMERG Final Run, daily
IMERG_VER = "07"
TEMPORAL = ("2021-07-10", "2021-07-17")

# ---------------- render quality ----------------
DPI = 140             # 16x9 -> 2240x1260 (HD; speed)
BITRATE = "16M"

# ---------------- time / frames ----------------
T0 = dt.datetime(2021, 7, 10, 0, 0)    # UTC
T1 = dt.datetime(2021, 7, 17, 0, 0)    # UTC  (7 days: flood peaks ~57% through)
FPS = 30
NFRAMES = 1920                         # 64 s

# ---------------- camera (zoomed-globe push-in on the Ahr/Eifel) ----------------
# A moderate satellite height keeps the curved limb + black space (the india/UAE
# globe look), while a shrinking lat/lon EXTENT box does the real zoom (set_global
# barely zooms with height alone). Projection centre held fixed -> pure push-in,
# no rotation. extent = [lon_W, lon_E, lat_S, lat_N].
SAT_HEIGHT = 2.2e6
CAM0 = dict(lon=6.9, lat=50.5, extent=[-13.0, 27.0, 37.0, 63.0])   # wide: Europe on the globe
CAM1 = dict(lon=6.9, lat=50.5, extent=[-1.0, 15.5, 44.8, 56.2])    # zoomed: W Germany + Belgium

# ---------------- temperature field ----------------
TEMP_MIN = 6.0        # degrees C (deep blue: cool, rain-soaked air over the hills)
TEMP_MAX = 34.0       # degrees C (deep red: warm continental Europe to the south)
TEMP_ALPHA = 0.86

# ---------------- wind particles ----------------
# Regional spawn (we are zoomed on Europe, not the whole globe): concentrate the
# streaks over the visible area so they stay dense through the push-in.
PART_DOMAIN = dict(W=-25.0, E=40.0, S=33.0, N=68.0)
N_PART = 60000
HIST = 14             # trail length (frames)
SPEED_K = 0.010       # deg per (m/s) per frame
AGE_MIN, AGE_MAX = 40, 110

# ---------------- rainfall gauge (3850-style callout) ----------------
# box-mean daily rainfall over the Ahr / Eifel / Vesdre flood zone.
GAUGE_BOX = dict(W=5.5, E=7.6, S=49.9, N=51.0)
GAUGE_MARK = dict(lon=6.9, lat=50.5)    # where the callout box sits (the Ahr Valley)
RAIN_VMAX = 70.0      # millimeters per day (gauge top); box-mean peaks 60.8 on 14 Jul
RAIN_TICK = 10.0      # tick spacing

# ---------------- rainfall overlay painted on the globe ----------------
RAIN_FIELD_MIN = 3.0      # millimeters per day: below this the overlay is clear
RAIN_FIELD_VMAX = 90.0    # millimeters per day: overlay saturates (Ahr core ~96) -> full magenta
RAIN_ALPHA = 0.90         # peak overlay opacity over heavy rain

# full names spelled out (viz label rule); dx,dy are label offsets in degrees
CITIES = {
    "Cologne":     dict(lon=6.96, lat=50.94, dx=0.15, dy=0.18),
    "Bonn":        dict(lon=7.10, lat=50.73, dx=0.18, dy=-0.05),
    "Koblenz":     dict(lon=7.60, lat=50.36, dx=0.18, dy=-0.05),
    "Aachen":      dict(lon=6.08, lat=50.78, dx=-1.35, dy=0.05),
    "Liege":       dict(lon=5.57, lat=50.63, dx=-1.25, dy=0.05),
    "Luxembourg":  dict(lon=6.13, lat=49.61, dx=-1.75, dy=-0.10),
    "Trier":       dict(lon=6.64, lat=49.76, dx=0.18, dy=-0.10),
}

TITLE = "Western Europe's July 2021 Floods"
SUBTITLE = "14-15 July 2021  \u00b7  A stalled low drowns the Ahr Valley \u2014 Germany and Belgium's deadliest flood in generations"
CREDIT = "2-meter air temperature and 10-meter winds from NASA MERRA-2 reanalysis; rainfall from NASA GPM IMERG"
