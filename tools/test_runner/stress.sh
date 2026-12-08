#!/usr/bin/env bash
# Run the tests matching FILTER N times (default 20) beside one busy loop per core (nice 10,
# above the tests' nice 19): timing assumptions show up as failures. usage: stress.sh FILTER [N]
set -uo pipefail
f=$1
n=${2:-20}
tsv=.zig-cache/tmp/test-test-all.tsv
nice -n 19 zig build test-all -j2 --release=fast -Dtest-filter="$f" >/dev/null 2>&1 # build first
pids=()
for _ in $(seq "$(nproc)"); do nice -n 10 sh -c 'while :; do :; done' & pids+=($!); done
trap 'kill "${pids[@]}" 2>/dev/null' EXIT
fails=0 ran=0
for i in $(seq "$n"); do
	# ZINC_TEST_RUN only changes the cache key: the tests run again, nothing recompiles
	if ! ZINC_TEST_RUN=$i nice -n 19 zig build test-all -j2 --release=fast -Dtest-filter="$f" >.zig-cache/tmp/stress.log 2>&1; then
		fails=$((fails + 1))
		echo "run $i: $(grep -m2 "^error: '" .zig-cache/tmp/stress.log | cut -c1-200 | tr '\n' ' ')"
	fi
	ran=$((ran + $(grep -c "$f" "$tsv")))
done
echo "$f: $fails of $n runs failed under load ($ran test runs matched)"
