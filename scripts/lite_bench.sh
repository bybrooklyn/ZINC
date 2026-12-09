#!/bin/sh
# Peak RSS and tok/s at 8, 12 and 16 GB budgets (docs/36 "Lite mode"). Real model: the
# main session runs it. Each run is capped 2 GB over its budget so a leak fails, not swaps.
set -u
zn=${ZN:-./zig-out/bin/zn}
for n in ${BUDGETS:-8 12 16}; do
  echo "== --ram $n"
  systemd-run --user --scope -q -p MemoryMax=$((n + 2))G -p MemorySwapMax=0 choom -n 1000 -- \
    /usr/bin/time -f "peak RSS %M KB, major faults %F" \
    "$zn" bench model --ram "$n" --no-save "$@" 2>&1 | grep -iE "RAM budget|tok/s|decode|prefill|peak RSS|refused|error"
done
