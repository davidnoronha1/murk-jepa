#!/usr/bin/env bash
# Download SEALOC (CC BY 4.0, DOI 10.11582/2026.QRO1LF3Z) metadata + grayworld zips, resumable, md5-verified.
# Usage: scripts/download_sealoc.sh <data_root> [site_prefix_first]
set -euo pipefail
ROOT=${1:?data root}; FIRST=${2:-qdch0ftq}
BASE=https://data.archive.sigma2.no/dataset/24978c88-334f-4024-b726-fe64e8704046/download
mkdir -p "$ROOT/zips" "$ROOT/meta" "$ROOT/images"
curl -sSL --fail -o "$ROOT/meta/toc.csv" "$BASE/table_of_contents_10.11582_2026.qro1lf3z.csv"
# rows: http_url|s3_url|filename|format|size|date|md5  -> "name md5"
awk -F'|' 'NR>1 && $3 ~ /\// {gsub(/ /,"",$3); gsub(/ /,"",$7); n=split($3,a,"/"); print a[n], $7}' "$ROOT/meta/toc.csv" > "$ROOT/meta/files.txt"
fetch() { # name md5 dest
  local name=$1 md5=$2 dest=$3
  if [[ -f "$dest/$name.ok" ]]; then return; fi
  curl -sSL --fail --retry 5 -C - -o "$dest/$name" "$BASE/$name"
  echo "$md5  $dest/$name" | md5sum -c --quiet && touch "$dest/$name.ok"
  echo "$(date +%T) done $name"
}
grep -v '\.zip ' "$ROOT/meta/files.txt" | while read n m; do fetch "$n" "$m" "$ROOT/meta"; done
get_zip() { # name md5
  local n=$1 m=$2
  fetch "$n" "$m" "$ROOT/zips"
  if [[ ! -f "$ROOT/images/${n%.zip}.extracted" ]]; then
    unzip -q -o "$ROOT/zips/$n" -d "$ROOT/images/${n%.zip}" && touch "$ROOT/images/${n%.zip}.extracted" && rm "$ROOT/zips/$n"
  fi
}
export -f fetch get_zip; export ROOT BASE
# first site first, then the rest; PAR parallel connections
{ grep "^${FIRST}_.*grayworld" "$ROOT/meta/files.txt"; grep 'grayworld' "$ROOT/meta/files.txt" | grep -v "^${FIRST}_"; } |
  xargs -P "${PAR:-4}" -L 1 bash -c 'get_zip "$0" "$1"'
echo ALL_DONE
