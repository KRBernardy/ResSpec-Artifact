#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEST="${1:-$ROOT/dist/resspec-artifact.tar.gz}"
INCLUDE_CHECKPOINTS="${ARTIFACT_INCLUDE_CHECKPOINTS:-0}"
if [[ "$DEST" != /* ]]; then
  DEST="$PWD/$DEST"
fi

mkdir -p "$(dirname "$DEST")"
EXCLUDES=(
  --exclude='._*'
  --exclude='*/._*'
  --exclude='.DS_Store'
  --exclude='*/.DS_Store'
  --exclude='*/__pycache__'
  --exclude='*/.pytest_cache'
  --exclude='*.pyc'
  --exclude='*.egg-info'
  --exclude='artifact/appendix.tex'
)
if [[ "$INCLUDE_CHECKPOINTS" != "1" ]]; then
  EXCLUDES+=(--exclude='artifact/assets/checkpoints')
fi

INCLUDES=(
  artifact
  scripts/figures
  README.md
)

for PATH_IN_ARCHIVE in "${INCLUDES[@]}"; do
  if [[ ! -e "$ROOT/$PATH_IN_ARCHIVE" ]]; then
    echo "Missing package input: $ROOT/$PATH_IN_ARCHIVE" >&2
    exit 2
  fi
done

STAGING="$(mktemp -d "${TMPDIR:-/tmp}/resspec-artifact.XXXXXX")"
cleanup() {
  rm -rf "$STAGING"
}
trap cleanup EXIT

mkdir -p "$STAGING/scripts"
ln -s "$ROOT/artifact" "$STAGING/artifact"
cp -R "$ROOT/scripts/figures" "$STAGING/scripts/figures"
cp -p "$ROOT/README.md" "$STAGING/README.md"
while IFS= read -r -d '' TEXT_FILE; do
  sed -E \
    -e 's#/home/[^/]+/[^/]+/#historical/#g' \
    -e 's#/home/[^/]+/#historical/#g' \
    "$TEXT_FILE" > "$TEXT_FILE.sanitized"
  mv "$TEXT_FILE.sanitized" "$TEXT_FILE"
done < <(
  find "$STAGING/scripts/figures" -type f \
    \( -name '*.json' -o -name '*.csv' -o -name '*.md' -o -name '*.txt' \
       -o -name '*.py' -o -name '*.yaml' -o -name '*.yml' \) \
    -print0
)

COPYFILE_DISABLE=1 tar --no-xattrs -h -C "$STAGING" "${EXCLUDES[@]}" -czf "$DEST" "${INCLUDES[@]}"
echo "Wrote $DEST"
if [[ "$INCLUDE_CHECKPOINTS" != "1" ]]; then
  echo "Checkpoint payload excluded; set ARTIFACT_INCLUDE_CHECKPOINTS=1 to include it."
fi
