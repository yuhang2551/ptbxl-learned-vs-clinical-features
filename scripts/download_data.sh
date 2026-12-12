#!/usr/bin/env bash
# Download the PhysioNet archives (4.4 GB) into data/raw/ as parallel byte ranges, because a single connection
# can be slow (about 1 MB/s on the machine used for this project).
# Finished ranges are kept, so this can be restarted.
set -eu
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
DEST=${1:-$ROOT/data/raw}
BASE=https://physionet-open.s3.amazonaws.com
export CHUNK=${CHUNK:-$((64 * 1024 * 1024))}
# --retry-all-errors needs curl 7.71 or later; older curl only retries transient errors.
RETRY_ALL=""
if { curl --help all; curl --help; } 2>/dev/null | grep -q -- "--retry-all-errors"; then RETRY_ALL="--retry-all-errors"; fi
export RETRY_ALL
mkdir -p "$DEST"

fetch_part() {
  local i=$1 start end want file
  start=$((i * CHUNK))
  end=$((start + CHUNK - 1))
  if [ "$end" -ge "$SIZE" ]; then end=$((SIZE - 1)); fi
  want=$((end - start + 1))
  file=$(printf '%s/%05d' "$PARTS" "$i")
  if [ -f "$file" ] && [ "$(stat -c %s "$file")" = "$want" ]; then return 0; fi
  curl -s --retry 8 --retry-delay 2 $RETRY_ALL --max-time 900 -r "$start-$end" -o "$file.tmp" "$URL"
  [ "$(stat -c %s "$file.tmp")" = "$want" ]
  mv "$file.tmp" "$file"
}
export -f fetch_part

fetch() {
  local name
  name=$(basename "$1")
  if [ -f "$DEST/$name" ]; then
    echo "have $name"
    return
  fi
  export URL="$BASE/$1"
  export SIZE
  SIZE=$(curl -sI "$URL" | tr -d '\r' | awk 'tolower($1) == "content-length:" {print $2}')
  export PARTS="$DEST/$name.parts"
  mkdir -p "$PARTS"
  seq 0 $(((SIZE + CHUNK - 1) / CHUNK - 1)) | xargs -P 12 -I{} bash -c 'fetch_part {}'
  cat "$PARTS"/????? > "$DEST/$name.tmp"
  [ "$(stat -c %s "$DEST/$name.tmp")" = "$SIZE" ]
  mv "$DEST/$name.tmp" "$DEST/$name"
  rm -r "$PARTS"
  echo "finished $name ($SIZE bytes)"
}

fetch ptb-xl/ptb-xl-1.0.1.zip
fetch ptb-xl-plus/ptb-xl-plus-1.0.1.zip
fetch ptb-xl/ptb-xl-1.0.3.zip
