#!/usr/bin/env bash
# Automated workspace setup for RepeatMem:
#   1. Create/sync the Python environment via uv (pyproject.toml + uv.lock)
#   2. Extract seed-datasets.tar.gz (LongMemEval, BEAM-100K, MemBench, MemoryData-patches)
#   3. Clone OpenDataBox/MemoryData at commit bdbe698
#   4. Apply MemoryData patches from AgentMemoryBench/MemoryData-patches/
#
# Usage:
#   bash init.bash
#
# Optional environment variables:
#   SEED_ARCHIVE=/path/to/seed-datasets.tar.gz   (default: ./seed-datasets.tar.gz)
#   SEED_URL=https://.../seed-datasets.tar.gz    (default: GitHub Release Dataset)
#   SEED_SHA256=<sha256>                         (set empty to skip checksum check)
#   FORCE_EXTRACT=1                              (re-extract seed-datasets.tar.gz)
#   SKIP_UV=1                                    (skip `uv sync`)

set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
SEED_ARCHIVE="${SEED_ARCHIVE:-$ROOT/seed-datasets.tar.gz}"
SEED_URL="${SEED_URL:-https://github.com/asmath472/RepeatMem/releases/download/Dataset/seed-datasets.tar.gz}"
SEED_SHA256="${SEED_SHA256-fa93693391b0db1e2acb3af6fcd3d54dfbd648f2e8f73be07482ebe90446a9b6}"
FORCE_EXTRACT="${FORCE_EXTRACT:-0}"
SKIP_UV="${SKIP_UV:-0}"
MEMORYDATA_REPO="${MEMORYDATA_REPO:-https://github.com/OpenDataBox/MemoryData.git}"
MEMORYDATA_COMMIT="bdbe698"

cd "$ROOT"

# ── 1. Python environment ─────────────────────────────────────────────
if [[ "$SKIP_UV" != "1" ]]; then
  command -v uv >/dev/null 2>&1 || {
    echo "uv is not installed. Install uv (https://docs.astral.sh/uv/) or set SKIP_UV=1." >&2
    exit 1
  }
  printf '[1/4] Syncing Python environment with uv...\n'
  uv sync
else
  printf '[1/4] Skipping uv sync (SKIP_UV=1)\n'
fi

# ── 2. Seed datasets & MemoryData patches ─────────────────────────────
printf '[2/4] Preparing seed datasets and MemoryData patches...\n'
need_extract="$FORCE_EXTRACT"
for required in \
  "$ROOT/AgentMemoryBench/LongMemEval/data/longmemeval_s_cleaned.json" \
  "$ROOT/AgentMemoryBench/BEAM/chats/100K" \
  "$ROOT/AgentMemoryBench/Membench/MemData/FirstAgent/aggregative.json" \
  "$ROOT/AgentMemoryBench/MemoryData-patches/config" \
  "$ROOT/AgentMemoryBench/MemoryData-patches/longmemeval/loader.py" \
  "$ROOT/AgentMemoryBench/MemoryData-patches/loader.py" \
  "$ROOT/AgentMemoryBench/MemoryData-patches/memory_layer.py"; do
  if [[ ! -e "$required" ]]; then
    need_extract=1
    break
  fi
done

if [[ "$need_extract" == "1" ]]; then
  if [[ ! -f "$SEED_ARCHIVE" ]]; then
    if [[ -n "$SEED_URL" ]]; then
      command -v curl >/dev/null 2>&1 || { echo "curl is required to download SEED_URL." >&2; exit 1; }
      printf 'Downloading %s -> %s\n' "$SEED_URL" "$SEED_ARCHIVE"
      curl -fL "$SEED_URL" -o "$SEED_ARCHIVE"
    else
      echo "Seed archive not found: $SEED_ARCHIVE" >&2
      echo "Place seed-datasets.tar.gz in the repository root, or set SEED_ARCHIVE / SEED_URL." >&2
      exit 1
    fi
  fi
  if [[ -n "$SEED_SHA256" ]]; then
    printf 'Verifying SHA-256 checksum of %s...\n' "$SEED_ARCHIVE"
    if command -v sha256sum >/dev/null 2>&1; then
      actual_sha256="$(sha256sum "$SEED_ARCHIVE" | awk '{print $1}')"
    elif command -v shasum >/dev/null 2>&1; then
      actual_sha256="$(shasum -a 256 "$SEED_ARCHIVE" | awk '{print $1}')"
    else
      echo "Neither sha256sum nor shasum is available; cannot verify checksum." >&2
      exit 1
    fi
    if [[ "$actual_sha256" != "$SEED_SHA256" ]]; then
      echo "SHA-256 mismatch for $SEED_ARCHIVE:" >&2
      echo "  expected: $SEED_SHA256" >&2
      echo "  actual:   $actual_sha256" >&2
      exit 1
    fi
  fi
  printf 'Extracting %s...\n' "$SEED_ARCHIVE"
  tar -xzf "$SEED_ARCHIVE" -C "$ROOT"
else
  printf 'Seed datasets and patches already present under AgentMemoryBench/.\n'
fi

# ── 3. Clone MemoryData at pinned commit ──────────────────────────────
printf '[3/4] Setting up MemoryData (%s)...\n' "$MEMORYDATA_COMMIT"
if [[ ! -d "$ROOT/MemoryData/.git" ]]; then
  if [[ -d "$ROOT/MemoryData" ]]; then
    if [[ -z "$(ls -A "$ROOT/MemoryData")" ]]; then
      rmdir "$ROOT/MemoryData"
    else
      echo "MemoryData/ exists and is not empty (and not a git checkout). Remove or rename it first." >&2
      exit 1
    fi
  fi
  git clone "$MEMORYDATA_REPO" "$ROOT/MemoryData"
fi
git -C "$ROOT/MemoryData" checkout "$MEMORYDATA_COMMIT"

# ── 4. Apply MemoryData patches ───────────────────────────────────────
printf '[4/4] Applying MemoryData patches...\n'
PATCH_ROOT="$ROOT/AgentMemoryBench/MemoryData-patches"

rm -rf "$ROOT/MemoryData/config"
cp -r "$PATCH_ROOT/config" "$ROOT/MemoryData/config"

rm -rf "$ROOT/MemoryData/benchmark/longmemeval"
cp -r "$PATCH_ROOT/longmemeval" "$ROOT/MemoryData/benchmark/longmemeval"

cp "$PATCH_ROOT/loader.py" "$ROOT/MemoryData/benchmark/memoryagentbench/loader.py"
cp "$PATCH_ROOT/memory_layer.py" "$ROOT/MemoryData/methods/a_mem/source/a_mem/memory_layer.py"

# ── Verification ──────────────────────────────────────────────────────
for check in \
  "$ROOT/AgentMemoryBench/LongMemEval/data/longmemeval_s_cleaned.json" \
  "$ROOT/AgentMemoryBench/BEAM/chats/100K" \
  "$ROOT/AgentMemoryBench/Membench/MemData/FirstAgent/aggregative.json" \
  "$ROOT/MemoryData/main.py" \
  "$ROOT/MemoryData/config/gpt5_nano/a_mem.yaml" \
  "$ROOT/MemoryData/benchmark/longmemeval/loader.py" \
  "$ROOT/MemoryData/benchmark/memoryagentbench/loader.py" \
  "$ROOT/MemoryData/methods/a_mem/source/a_mem/memory_layer.py"; do
  [[ -e "$check" ]] || { echo "Setup verification failed, missing: $check" >&2; exit 1; }
done

printf '\nRepeatMem initialization complete.\n'
printf 'Next steps:\n'
printf '  source .venv/bin/activate\n'
printf '  export OPENAI_API_KEY="your_api_key"\n'
