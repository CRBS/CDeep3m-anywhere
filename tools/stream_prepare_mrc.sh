#!/bin/bash
# Prepare slices of a large MRC volume one by one, straight from its URL (HTTP range requests) or a local file,
# without storing the volume: each slice is piped into mrc_slice_prepare.py inside the Docker image.
#
#   tools/stream_prepare_mrc.sh <URL or .mrc path> <first z> <last z> <output folder> [extra mrc_slice_prepare.py options]
#
#   IMAGE=cdeep3m-anywhere:gpu   Docker image with mrc_slice_prepare.py (default cdeep3m-anywhere:cpu)
#
# Writes <output folder>/slice.NNNN.tif (z with 4 digits) plus overview/slice.NNNN.png, and appends one line per
# slice to <output folder>/prepare.log. Slices already written are skipped, so the script can simply be started
# again after an interruption. Only MRC mode 1 (16-bit signed) without extended header is supported.
set -euo pipefail
[ $# -ge 4 ] || { sed -n '2,12p' "$0"; exit 1; }
src=$1; z0=$2; z1=$3; out=$(readlink -f "$4"); shift 4
IMAGE=${IMAGE:-cdeep3m-anywhere:cpu}
here=$(dirname "$(readlink -f "$0")")
mkdir -p "$out/overview"

if [[ $src == http* ]]; then
  read_bytes() { curl -sSf --retry 5 --retry-delay 10 -r "$1-$(( $1 + $2 - 1 ))" "$src"; }
else
  read_bytes() { tail -c +$(( $1 + 1 )) "$src" | head -c "$2"; }
fi
# header: nx ny nz mode (4 little-endian int32), extended header size at byte 92
hdr=$(read_bytes 0 1024 | od -An -t d4 -v -w4 | tr -s ' \n' ' ')
read -r nx ny nz mode _ <<< "$hdr"
next=$(echo "$hdr" | awk '{print $24}')
[ "$mode" = 1 ] || { echo "MRC mode $mode not supported (only 1 = 16-bit signed)" >&2; exit 1; }
[ "$next" = 0 ] || { echo "extended header ($next bytes) not supported" >&2; exit 1; }
(( z1 < nz )) || { echo "last z $z1 is beyond the volume ($nz slices)" >&2; exit 1; }
slice=$(( nx * ny * 2 ))
echo "volume ${nx} x ${ny} x ${nz}, slices $z0..$z1 -> $out" | tee -a "$out/prepare.log"

for z in $(seq "$z0" "$z1"); do
  name=$(printf 'slice.%04d' "$z")
  [ -s "$out/$name.tif" ] && continue
  # pipefail: a failed download or a failed prepare both end up here
  if ! read_bytes $(( 1024 + z * slice )) "$slice" | \
       docker run --rm -i --user "$(id -u):$(id -g)" -v "$out":/out \
         -v "$here/mrc_slice_prepare.py":/opt/mrc_slice_prepare.py:ro --entrypoint python3 "$IMAGE" -I \
         /opt/mrc_slice_prepare.py --nx "$nx" --ny "$ny" --out "/out/$name.tmp.tif" \
         --overview "/out/overview/$name.png" "$@" 2>&1 | { grep -v Warning || true; } | tee -a "$out/prepare.log" \
     || [ ! -s "$out/$name.tmp.tif" ]; then
    echo "slice $z failed" | tee -a "$out/prepare.log" >&2; rm -f "$out/$name.tmp.tif"; exit 1
  fi
  mv "$out/$name.tmp.tif" "$out/$name.tif"
done
