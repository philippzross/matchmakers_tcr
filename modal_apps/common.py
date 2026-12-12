"""Shared Modal volumes, GPU presets, and image helpers for MATCHMAKERS TCR workflows."""

from __future__ import annotations

from pathlib import Path

import modal

REPO_ROOT = Path(__file__).resolve().parents[1]
LOCAL_REFERENCE_DIR = REPO_ROOT / "data" / "reference"
REMOTE_REFERENCE_DIR = "/app/data/reference"

# Persistent Modal Volume names and mount paths
WEIGHTS_VOLUME_NAME = "matchmakers-weights"
RUNS_VOLUME_NAME = "matchmakers-runs"
WEIGHTS_MOUNT_PATH = "/weights"
RUNS_MOUNT_PATH = "/runs"

# Recommended GPU tiers by workload
GPU_FAST = "L4"  # Smoke tests, ESM-2 scoring, ProteinMPNN / LigandMPNN
GPU_FOLD = "L40S"  # 48 GB VRAM — cost-effective TCR-pMHC complex prediction (Boltz / Chai)
GPU_HEAVY = "A100-80GB"  # Large ensembles, backbone generation, heavy counter-screening
GPU_MAX = "H100"  # Peak throughput sweeps


def get_weights_volume() -> modal.Volume:
    """Return (creating if needed) the persistent volume caching model weights & databases."""
    return modal.Volume.from_name(WEIGHTS_VOLUME_NAME, create_if_missing=True)


def get_runs_volume() -> modal.Volume:
    """Return (creating if needed) the persistent volume storing structures and run outputs."""
    return modal.Volume.from_name(RUNS_VOLUME_NAME, create_if_missing=True)


def standard_volumes() -> dict[str, modal.Volume]:
    """Mount mapping for both shared MATCHMAKERS persistent volumes."""
    return {
        WEIGHTS_MOUNT_PATH: get_weights_volume(),
        RUNS_MOUNT_PATH: get_runs_volume(),
    }


def with_matchmakers_context(image: modal.Image) -> modal.Image:
    """Attach TCRAFT reference data and local Python packages onto a Modal image.

    Call this as the final step on any custom model image so `add_local_*` layers
    are mounted cleanly after build steps.
    """
    return (
        image.env({"MATCHMAKERS_REF_DIR": REMOTE_REFERENCE_DIR})
        .add_local_dir(str(LOCAL_REFERENCE_DIR), remote_path=REMOTE_REFERENCE_DIR)
        .add_local_python_source("matchmakers_tcr", "modal_apps")
    )


def base_python_image(python_version: str = "3.12") -> modal.Image:
    """Minimal Debian-slim Python image preloaded with matchmakers_tcr and TCRAFT reference data."""
    return with_matchmakers_context(modal.Image.debian_slim(python_version=python_version))
