import earthaccess, os, glob, re
earthaccess.login(strategy="netrc")
OUT = "/Users/priyankashukla/Documents/miscellaneous/48 pace_diatom_carbon_kamchatka/data"
os.makedirs(OUT, exist_ok=True)

r = earthaccess.search_data(short_name="PACE_OCI_L3M_BGC", temporal=("2025-05-11","2025-05-31"), count=400)
day4 = {}
for g in r:
    nm = g.data_links()[0].split("/")[-1]
    if ".DAY.BGC.V3_2.4km.nc" in nm:
        day4[nm] = g
grabs = [g for nm,g in day4.items() if not os.path.exists(os.path.join(OUT,nm))]
print(f"{len(day4)} daily 4km BGC granules; downloading {len(grabs)} missing")
if grabs:
    earthaccess.download(grabs, OUT)
have = sorted(glob.glob(OUT+"/*DAY.BGC*4km.nc"))
print(f"have {len(have)} files, %.0f MB total" % (sum(os.path.getsize(f) for f in have)/1e6))
for f in have: print("  ", os.path.basename(f))
