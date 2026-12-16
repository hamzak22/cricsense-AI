#!/usr/bin/env bash
# Image-optimisation experiment (docs/roadmap/09-docker.md §2.7): naive vs optimised API image.
# Measures image size, cold build time (no cache) and rebuild time after a one-line code edit.
# Needs trained models in models/ (the optimised image copies them in).
#
#   bash scripts/docker_image_experiment.sh       -> reports/docker_image_comparison.csv
set -euo pipefail
cd "$(dirname "$0")/.."

OUT=reports/docker_image_comparison.csv
EDIT_FILE=api/__init__.py

seconds() { local t0; t0=$(date +%s.%N); "$@" > /dev/null; echo "$(date +%s.%N) - $t0" | bc; }
size_mb() { docker run --rm --entrypoint sh "$1" -c 'du -sm / 2>/dev/null | tail -1' | cut -f1; }

build() {   # build <dockerfile> <tag> [--no-cache]
  docker build -q -f "$1" -t "$2" "${@:3}" .
}

measure() {  # measure <name> <dockerfile> <tag>
  local name=$1 file=$2 tag=$3 cold rebuild size root health
  echo "== $name: cold build (no cache)" >&2
  cold=$(seconds build "$file" "$tag" --no-cache)
  echo "== $name: rebuild after editing one .py file" >&2
  cp "$EDIT_FILE" "$EDIT_FILE.bak"
  trap 'mv -f "$EDIT_FILE.bak" "$EDIT_FILE"' EXIT
  echo "# rebuild-timing $(date +%s)" >> "$EDIT_FILE"
  rebuild=$(seconds build "$file" "$tag")
  mv -f "$EDIT_FILE.bak" "$EDIT_FILE"; trap - EXIT
  build "$file" "$tag" > /dev/null          # leave the image matching the real code
  size=$(size_mb "$tag")
  [ "$(docker run --rm --entrypoint whoami "$tag")" = root ] && root=yes || root=no
  [ "$(docker image inspect "$tag" --format '{{if .Config.Healthcheck}}yes{{else}}no{{end}}')" = yes ] \
    && health=yes || health=no
  printf '%s,%s,%.0f,%.0f,%s,%s\n' "$name" "$size" "$cold" "$rebuild" "$root" "$health"
}

{
  echo "image,size_mb,cold_build_s,code_rebuild_s,runs_as_root,healthcheck"
  measure naive docker/Dockerfile.naive cricket-api:naive
  measure optimised docker/Dockerfile.api cricket-api:local
} > "$OUT"
column -s, -t "$OUT"
