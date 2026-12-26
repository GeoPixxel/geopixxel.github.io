"""Download MERRA-2 (T2M, U10M, V10M) + GPM IMERG Final daily rain for the window.

Needs a working Earthdata Login in ~/.netrc (machine urs.earthdata.nasa.gov).
Resilient to transient GES DISC 4xx/5xx errors: downloads granule-by-granule with
retries, and skips files already present (so re-running resumes where it left off).
"""
import os, sys, time, glob, earthaccess
import config as C

earthaccess.login(strategy="netrc")


def _have(dest, gran):
    """True if this granule's file already exists locally with non-trivial size."""
    try:
        links = gran.data_links()
        name = os.path.basename(links[0].split("?")[0])
    except Exception:
        return False
    p = os.path.join(dest, name)
    return os.path.exists(p) and os.path.getsize(p) > 1_000_000


def grab(short, ver, dest, tries=5):
    os.makedirs(dest, exist_ok=True)
    res = earthaccess.search_data(short_name=short, version=ver, temporal=C.TEMPORAL)
    print(f"[{short}] {len(res)} granules -> {dest}", flush=True)
    pending = list(res)
    for attempt in range(1, tries + 1):
        todo = [g for g in pending if not _have(dest, g)]
        if not todo:
            print(f"[{short}] all present ({len(res)} files)", flush=True)
            return
        print(f"[{short}] attempt {attempt}: {len(todo)} remaining", flush=True)
        for g in todo:
            try:
                earthaccess.download([g], dest)
            except Exception as e:
                print(f"  ! {type(e).__name__}: {str(e)[:120]}", flush=True)
                time.sleep(3)
        if attempt < tries:
            time.sleep(5)
    left = [g for g in pending if not _have(dest, g)]
    if left:
        raise SystemExit(f"[{short}] FAILED: {len(left)} granules still missing after {tries} attempts")


grab(C.MERRA_SHORT, C.MERRA_VER, C.MERRA_DIR)
grab(C.IMERG_SHORT, C.IMERG_VER, C.IMERG_DIR)
print("DOWNLOAD COMPLETE", flush=True)
