#!/bin/bash
# DESI's public list of observed tiles and its tables of galaxy density against redshift: 11 small files, 0.9 MB
set -e
cd "$(dirname "$0")"; W=${VOIDS_ROUND3:-$PWD/../../data/round3}; mkdir -p "$W/desi"; cd "$W/desi"
D=https://data.desi.lbl.gov/public/dr1
curl -sSfL -o tiles.csv $D/spectro/redux/iron/tiles-iron.csv
for s in BGS_BRIGHT BGS_BRIGHT-21.5 LRG ELG_LOPnotqso QSO; do for c in NGC SGC; do
  curl -sSfL -O $D/survey/catalogs/dr1/LSS/iron/LSScats/v1.5/${s}_${c}_nz.txt
done; done
