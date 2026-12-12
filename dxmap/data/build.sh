#!/bin/sh
# Rebuilds the map layers in this folder from their sources.
#   NMI=path/to/nmitools/dxcc-gis-layers HB9HIL=path/to/hb9hil/hamradio-zones-geojson sh build.sh
# Needs mapshaper (npm i mapshaper) and python3.
set -e
cd "$(dirname "$0")"
T=$(mktemp -d)
G=$NMI/geojson
mapshaper $G/map_dxcc.geojson -filter-fields DXCC,prefix,name,cont,cq,itu \
	-simplify 4% keep-shapes planar -o $T/dxcc.json format=geojson precision=0.01
mapshaper $T/dxcc1.json -each 'a=Math.round(this.area/1e6)' -points inner \
	-o $T/labels.json format=geojson precision=0.01
mapshaper $G/map_dxcc.geojson -filter-fields DXCC -points inner -o $T/labels_full.json format=geojson precision=0.01
mapshaper $HB9HIL/cqzones.geojson -simplify 15% planar -o cq.json format=geojson precision=0.01
mapshaper $HB9HIL/ituzones.geojson -simplify 15% planar -o itu.json format=geojson precision=0.01
mapshaper $G/map_iaru.geojson -simplify 3% keep-shapes planar -o $T/iaru.json format=geojson precision=0.01
python3 - "$T" "$G" <<'PY'
import json, sys, os
t, g = sys.argv[1], sys.argv[2]
load = lambda p: json.load(open(p))["features"]
polys = load(t + "/dxcc1.json")
labels = {f["properties"]["DXCC"]: f for f in load(t + "/labels.json")}
full = {f["properties"]["DXCC"]: f for f in load(t + "/labels_full1.json")}
out = []
for f in polys:
	p = f["properties"]
	l = labels[p["DXCC"]]
	pt = (l["geometry"] or full[p["DXCC"]]["geometry"])["coordinates"]
	p["lab"] = pt
	p["a"] = l["properties"]["a"]
	out.append(f)
# Entities too small for a polygon at this scale are points.
for f in load(g + "/map_dxcc_points.geojson"):
	p = {k: f["properties"][k] for k in ("DXCC", "prefix", "name", "cont", "cq", "itu")}
	p["a"] = 0
	p["lab"] = [round(c, 2) for c in f["geometry"]["coordinates"]]
	out.append({"type": "Feature", "properties": p, "geometry": None})
json.dump({"type": "FeatureCollection", "features": out}, open("dxcc.json", "w"), separators=(",", ":"))
iaru = [f for f in load(t + "/iaru1.json")]
json.dump({"type": "FeatureCollection", "features": iaru}, open("iaru.json", "w"), separators=(",", ":"))
PY
rm -rf "$T"
