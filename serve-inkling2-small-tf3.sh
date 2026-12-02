#!/usr/bin/env bash
# Inkling 2 Small (Shikigami-594B-A17B TQ1-58GB / TQ1rtx) on DGX Spark GB10
# Engine: TensorFold v3 (sm_121a native Zig+CUDA, mixed k=1/k=2 Trellis TQ, FP8 KV, multi-user)
set -euo pipefail
BIN="$HOME/gb10lab/tf-ink2-small/out/native/bin/tensorfold-native"
LIBDIR="$HOME/gb10lab/tf-ink2-small/out/native/lib"
MODEL="${MODEL:-$HOME/models/tq1-58gb}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8155}"
PARALLEL="${PARALLEL:-4}"
CTX="${CTX:-16384}"
KV_DTYPE="${KV_DTYPE:-fp8}"
MEM_RESERVE="${MEM_RESERVE:-4}"

export TF_INKLING2_ATTN_FP8="${TF_INKLING2_ATTN_FP8:-1}"
export TF_INKLING2_ATTN_FP8_TC="${TF_INKLING2_ATTN_FP8_TC:-1}"
export TENSORFOLD_MEMORY_RESERVE_GIB="$MEM_RESERVE"
export LD_LIBRARY_PATH="$LIBDIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

exec "$BIN" serve "$MODEL" \
  --host "$HOST" --port "$PORT" \
  --parallel "$PARALLEL" --context "$CTX" \
  --kv-cache "$KV_DTYPE" --loop-guard --no-drafts "$@"
