#!/usr/bin/env bash
# RunPod multi-GPU batch runner for Contrastive Atlas-Guided TCR-pMHC co-folding screens.
# Designed for A40 / L40S pods with a persistent `/workspace` Network Volume.
#
# Usage:
#   ./scripts/runpod_batch.sh [--dry-run]
#
# Key environment overrides:
#   WORKSPACE_DIR, REPO_DIR, MANIFEST, CANDIDATES_CSV, OUT_DIR, MSA_DIR, TARGETS_DIR,
#   ENGINES, MAX_CANDIDATES_PER_TARGET, TEMPLATE_MATRIX, SUBMISSION_OUT, NUM_GPUS,
#   BOLTZ_CACHE, PROTENIX_ROOT_DIR

set -euo pipefail

DRY_RUN=0
for arg in "$@"; do
  case "$arg" in
    --dry-run)
      DRY_RUN=1
      ;;
    -h|--help)
      sed -n '2,12p' "$0"
      exit 0
      ;;
    *)
      echo "Unknown argument: $arg" >&2
      exit 2
      ;;
  esac
done

WORKSPACE_DIR="${WORKSPACE_DIR:-/workspace}"
REPO_DIR="${REPO_DIR:-$(pwd)}"
MANIFEST="${MANIFEST:-${REPO_DIR}/configs/tcr_design_manifest.json}"
CANDIDATES_CSV="${CANDIDATES_CSV:-${WORKSPACE_DIR}/tcr_design/designed_candidates.csv}"
OUT_DIR="${OUT_DIR:-${WORKSPACE_DIR}/tcr_design/cofold}"
MSA_DIR="${MSA_DIR:-${WORKSPACE_DIR}/tcr_design/msas}"
TARGETS_DIR="${TARGETS_DIR:-${WORKSPACE_DIR}/tcr_design/targets}"
ENGINES="${ENGINES:-boltz2_xray boltz2_md protenix}"
MAX_CANDIDATES_PER_TARGET="${MAX_CANDIDATES_PER_TARGET:-}"
TEMPLATE_MATRIX="${TEMPLATE_MATRIX:-0}"
TEMPLATE_TOP_K="${TEMPLATE_TOP_K:-20}"
SUBMISSION_OUT="${SUBMISSION_OUT:-${OUT_DIR}/pross-tfold.csv}"

export BOLTZ_CACHE="${BOLTZ_CACHE:-${WORKSPACE_DIR}/weights/boltz}"
export PROTENIX_ROOT_DIR="${PROTENIX_ROOT_DIR:-${WORKSPACE_DIR}/weights/protenix}"
export MATCHMAKERS_REF_DIR="${MATCHMAKERS_REF_DIR:-${REPO_DIR}/data/reference}"
export PYTHONUNBUFFERED=1

if [[ -z "${NUM_GPUS:-}" ]]; then
  if command -v nvidia-smi >/dev/null 2>&1; then
    NUM_GPUS="$(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l | tr -d ' ')"
  else
    NUM_GPUS=1
  fi
fi
if [[ "${NUM_GPUS}" -lt 1 ]]; then
  NUM_GPUS=1
fi

log() {
  echo "[runpod_batch $(date -u +%Y-%m-%dT%H:%M:%SZ)] $*"
}

run_cmd() {
  log "CMD: $*"
  if [[ "${DRY_RUN}" -eq 0 ]]; then
    "$@"
  fi
}

log "Starting TCR co-fold batch | GPUs=${NUM_GPUS} | engines=${ENGINES} | dry_run=${DRY_RUN}"

# 1. Bootstrap Python environment on persistent volume with verified RunPod Boltz-2 pins.
#    (PyTorch >=2.16 removes torch.jit.script, breaking cuequivariance_ops_torch;
#     torch==2.7.1 + boltz==2.2.1 + cuequivariance-*==0.8.1 is verified on RunPod CUDA 12.)
VENV_DIR="${WORKSPACE_DIR}/.venv"
if [[ "${DRY_RUN}" -eq 0 ]]; then
  mkdir -p "${OUT_DIR}" "${MSA_DIR}" "${TARGETS_DIR}" "${BOLTZ_CACHE}" "${PROTENIX_ROOT_DIR}"
  if [[ ! -d "${VENV_DIR}" ]]; then
    python3 -m venv "${VENV_DIR}"
  fi
  # shellcheck source=/dev/null
  source "${VENV_DIR}/bin/activate"
  python3 -m pip install --upgrade pip >/dev/null
  python3 -c "import torch, boltz, cuequivariance_ops_torch, gemmi, numpy, yaml; assert hasattr(torch.jit, 'script')" 2>/dev/null || {
    python3 -m pip uninstall -y torchvision torchaudio >/dev/null 2>&1 || true
    python3 -m pip install --no-cache-dir \
      "torch==2.7.1" \
      "boltz==2.2.1" \
      "cuequivariance-ops-cu12==0.8.1" \
      "cuequivariance-ops-torch-cu12==0.8.1" \
      "cuequivariance-torch==0.8.1" \
      "gemmi" "numpy" "pyyaml" >/dev/null
  }
  python3 -m pip install --no-deps -e "${REPO_DIR}" >/dev/null
fi

# 2. Verify/sync target conformers and precomputed MSAs (optional remote URL or Modal sync).
if [[ -n "${SYNC_TARGETS_CMD:-}" ]]; then
  log "Syncing target conformers via SYNC_TARGETS_CMD"
  if [[ "${DRY_RUN}" -eq 0 ]]; then
    bash -c "${SYNC_TARGETS_CMD}"
  fi
fi
if [[ -n "${SYNC_MSAS_CMD:-}" ]]; then
  log "Syncing MSAs via SYNC_MSAS_CMD"
  if [[ "${DRY_RUN}" -eq 0 ]]; then
    bash -c "${SYNC_MSAS_CMD}"
  fi
fi

# 3. Prepare paired (Target, WT, decoy, optional 7x template) co-fold inputs.
PREPARE_ARGS=(
  python3 "${REPO_DIR}/scripts/run_cofold_screen.py"
  --mode prepare
  --manifest "${MANIFEST}"
  --candidates-csv "${CANDIDATES_CSV}"
  --out-dir "${OUT_DIR}"
  --msa-dir "${MSA_DIR}"
  --targets-dir "${TARGETS_DIR}"
  --write-msa-plan
  --engines
)
# shellcheck disable=SC2206
ENGINE_ARR=(${ENGINES})
PREPARE_ARGS+=("${ENGINE_ARR[@]}")

if [[ -n "${MAX_CANDIDATES_PER_TARGET}" ]]; then
  PREPARE_ARGS+=(--max-candidates-per-target "${MAX_CANDIDATES_PER_TARGET}")
fi
if [[ "${TEMPLATE_MATRIX}" -eq 1 ]]; then
  PREPARE_ARGS+=(--template-matrix --template-top-k "${TEMPLATE_TOP_K}")
fi

run_cmd "${PREPARE_ARGS[@]}"

# 4. Run sharded inference across all visible GPUs with checkpointing/resume.
if [[ "${DRY_RUN}" -eq 1 ]]; then
  for ((g = 0; g < NUM_GPUS; g++)); do
    log "DRY-RUN shard ${g}/${NUM_GPUS}: CUDA_VISIBLE_DEVICES=${g} run_cofold_screen.py --mode run-local --shard-index ${g} --num-shards ${NUM_GPUS}"
  done
else
  PIDS=()
  for ((g = 0; g < NUM_GPUS; g++)); do
    SHARD_LOG="${OUT_DIR}/shard_${g}.log"
    log "Launching GPU shard ${g}/${NUM_GPUS} -> ${SHARD_LOG}"
    CUDA_VISIBLE_DEVICES="${g}" python3 "${REPO_DIR}/scripts/run_cofold_screen.py" \
      --mode run-local \
      --manifest "${MANIFEST}" \
      --candidates-csv "${CANDIDATES_CSV}" \
      --out-dir "${OUT_DIR}" \
      --msa-dir "${MSA_DIR}" \
      --targets-dir "${TARGETS_DIR}" \
      --boltz-cache "${BOLTZ_CACHE}" \
      --protenix-root "${PROTENIX_ROOT_DIR}" \
      --shard-index "${g}" \
      --num-shards "${NUM_GPUS}" \
      --engines "${ENGINE_ARR[@]}" \
      >"${SHARD_LOG}" 2>&1 &
    PIDS+=("$!")
  done

  FAILED=0
  for pid in "${PIDS[@]}"; do
    if ! wait "${pid}"; then
      FAILED=1
    fi
  done
  if [[ "${FAILED}" -ne 0 ]]; then
    log "One or more GPU shards failed; inspect ${OUT_DIR}/shard_*.log and re-run to resume."
    exit 1
  fi
fi

# 5. Score completed complexes, rank diversified 200-slot portfolio, and validate submission.
run_cmd python3 "${REPO_DIR}/scripts/run_cofold_screen.py" \
  --mode score \
  --manifest "${MANIFEST}" \
  --candidates-csv "${CANDIDATES_CSV}" \
  --out-dir "${OUT_DIR}" \
  --targets-dir "${TARGETS_DIR}"

run_cmd python3 "${REPO_DIR}/scripts/run_cofold_screen.py" \
  --mode rank-export \
  --manifest "${MANIFEST}" \
  --out-dir "${OUT_DIR}" \
  --submission-out "${SUBMISSION_OUT}"

# 6. Package final CSVs, job plan, and validation artifacts into a timestamped bundle.
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
BUNDLE_PATH="${OUT_DIR}/cofold_bundle_${STAMP}.tar.gz"
if [[ "${DRY_RUN}" -eq 0 ]]; then
  BUNDLE_ITEMS=()
  for f in \
    "${OUT_DIR}/evaluated_candidates.csv" \
    "${OUT_DIR}/all_conformer_scores.csv" \
    "${OUT_DIR}/cofold_jobs.json" \
    "${OUT_DIR}/v_gene_msa_cache_plan.json" \
    "${SUBMISSION_OUT}"; do
    if [[ -f "$f" ]]; then
      BUNDLE_ITEMS+=("$f")
    fi
  done
  if [[ "${#BUNDLE_ITEMS[@]}" -gt 0 ]]; then
    tar -czf "${BUNDLE_PATH}" "${BUNDLE_ITEMS[@]}"
    log "Packaged outputs -> ${BUNDLE_PATH}"
  fi
else
  log "DRY-RUN bundle target: ${BUNDLE_PATH}"
fi

log "Done."
