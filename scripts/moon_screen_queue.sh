#!/usr/bin/env bash
set -eo pipefail
out="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$out"
test ! -e queue.log
exec > >(tee -a "$out/queue.log") 2>&1
trap 'rc=$?; echo "$(date -Is) EXIT code=$rc"; echo "$rc" >"$out/exit_code.tmp"; mv "$out/exit_code.tmp" "$out/exit_code"' EXIT
echo "$(date -Is) START host=$(hostname) user=$(id -un) cwd=$out pid=$$ tmux=edgegeo103/screen300 fresh revision=$(cat "$out/revision.txt")"
sha256sum --quiet -c snapshot.sha256
source ./environment.sh
set -x
python -u scripts/moon_screen_queue.py
