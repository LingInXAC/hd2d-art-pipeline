#!/usr/bin/env bash
set -euo pipefail

FORCE=0
TARGET_DIR=""

usage() {
  cat <<'EOF'
Usage: install_local.sh [--force] [TARGET_DIR]

Installs skills/hd2d-art-pipeline into TARGET_DIR (default: $HOME/.agents/skills/hd2d-art-pipeline).
Refuses to overwrite an existing directory unless --force is passed AND the target's
SKILL.md YAML frontmatter declares `name: hd2d-art-pipeline`.
EOF
}

is_hd2d_skill_frontmatter() {
  local md="$1"
  [ -f "$md" ] || return 1
  awk '
    NR == 1 {
      sub(/\r$/, "")
      if ($0 != "---") exit 1
      in_fm = 1
      next
    }
    in_fm {
      sub(/\r$/, "")
      if ($0 == "---") exit (found ? 0 : 1)
      if ($0 ~ /^name:[[:space:]]*hd2d-art-pipeline[[:space:]]*$/) found = 1
    }
    END { exit (found ? 0 : 1) }
  ' "$md"
}

while [ $# -gt 0 ]; do
  case "$1" in
    --force|-f)
      FORCE=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    --)
      shift
      break
      ;;
    -*)
      echo "ERROR: unknown option: $1" >&2
      usage >&2
      exit 2
      ;;
    *)
      if [ -n "$TARGET_DIR" ]; then
        echo "ERROR: unexpected extra argument: $1" >&2
        exit 2
      fi
      TARGET_DIR="$1"
      shift
      ;;
  esac
done

if [ -z "$TARGET_DIR" ]; then
  TARGET_DIR="$HOME/.agents/skills/hd2d-art-pipeline"
fi

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SOURCE_SKILL="$REPO_ROOT/skills/hd2d-art-pipeline"

if [ ! -f "$SOURCE_SKILL/SKILL.md" ] || [ ! -f "$SOURCE_SKILL/scripts/hd2d_art.py" ]; then
  echo "ERROR: source skill directory is incomplete or missing: $SOURCE_SKILL" >&2
  exit 1
fi

case "$TARGET_DIR" in
  ""|"/"|"."|".."|"$HOME"|"$HOME/")
    echo "ERROR: refusing unsafe target path: $TARGET_DIR" >&2
    exit 2
    ;;
esac

if [ -L "$TARGET_DIR" ]; then
  echo "ERROR: refusing to operate on symlink target: $TARGET_DIR" >&2
  exit 2
fi

PARENT_DIR="$(dirname "$TARGET_DIR")"
TARGET_NAME="$(basename "$TARGET_DIR")"
mkdir -p "$PARENT_DIR"

EXISTING=0
if [ -e "$TARGET_DIR" ]; then
  if [ "$FORCE" -ne 1 ]; then
    echo "ERROR: target already exists: $TARGET_DIR (re-run with --force to replace an existing hd2d-art-pipeline install)." >&2
    exit 1
  fi
  if [ ! -d "$TARGET_DIR" ]; then
    echo "ERROR: refusing to overwrite non-directory target: $TARGET_DIR" >&2
    exit 2
  fi
  if ! is_hd2d_skill_frontmatter "$TARGET_DIR/SKILL.md"; then
    echo "ERROR: refusing --force overwrite because target SKILL.md YAML frontmatter does not declare 'name: hd2d-art-pipeline'." >&2
    exit 2
  fi
  EXISTING=1
fi

STAGING_DIR="$PARENT_DIR/.${TARGET_NAME}.staging.$$"
BACKUP_DIR="$PARENT_DIR/.${TARGET_NAME}.bak.$$"

cleanup_staging() {
  rm -rf "$STAGING_DIR"
}
trap cleanup_staging EXIT

rm -rf "$STAGING_DIR"
cp -R "$SOURCE_SKILL" "$STAGING_DIR"

if [ ! -f "$STAGING_DIR/SKILL.md" ] || [ ! -f "$STAGING_DIR/scripts/hd2d_art.py" ]; then
  echo "ERROR: staged copy verification failed; aborting without modifying target." >&2
  exit 1
fi

if [ "$EXISTING" -eq 1 ]; then
  rm -rf "$BACKUP_DIR"
  mv "$TARGET_DIR" "$BACKUP_DIR"
  if ! mv "$STAGING_DIR" "$TARGET_DIR"; then
    if [ -d "$BACKUP_DIR" ] && [ ! -e "$TARGET_DIR" ]; then
      if mv "$BACKUP_DIR" "$TARGET_DIR" && is_hd2d_skill_frontmatter "$TARGET_DIR/SKILL.md"; then
        echo "ERROR: failed to swap staged install into place; restored previous installation." >&2
        exit 1
      fi
    fi
    echo "CRITICAL: failed to swap staged install AND failed to restore backup at $BACKUP_DIR" >&2
    exit 1
  fi
  rm -rf "$BACKUP_DIR"
else
  mv "$STAGING_DIR" "$TARGET_DIR"
fi

echo "Installed hd2d-art-pipeline skill to: $TARGET_DIR"
echo "Verify dependencies with: python3 -B \"$TARGET_DIR/scripts/hd2d_art.py\" doctor"
