#!/usr/bin/env python3
"""Stdlib-only RunPod GraphQL + SSH controller for MATCHMAKERS TCR workflows.

Provides Modal-like lifecycle automation (boot -> sync/exec -> pull -> auto-terminate)
and detached multi-pod / multi-GPU wave orchestration (`deploy-wave`, `poll-wave`,
`pull-wave`) using `RUNPOD_API_KEY` via `Authorization: Bearer` over
`https://api.runpod.io/graphql` and direct TCP SSH/tar streaming with `~/.ssh/id_runpod`.

Examples:
    python3 scripts/runpod_ctl.py status
    python3 scripts/runpod_ctl.py smoke-yls --out-dir experiments/runpod_smoke_yls
    python3 scripts/runpod_ctl.py deploy-wave --candidates-csv ... --out-dir ... --num-pods 4
    python3 scripts/runpod_ctl.py poll-wave --wave-state .../wave_state.json
    python3 scripts/runpod_ctl.py pull-wave --wave-state .../wave_state.json \\
        --score-on-pod --terminate
    python3 scripts/runpod_ctl.py terminate-all
"""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime
import io
import json
import os
import shlex
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from matchmakers_tcr.pipelines.cofold_screen import (  # noqa: E402
    SUPPORTED_ENGINES,
    prepare_cofold_jobs,
)
from matchmakers_tcr.pipelines.schemas import (  # noqa: E402
    DesignedCandidateRecord,
    load_design_manifest,
    read_records_csv,
)

RUNPOD_GRAPHQL_URL = "https://api.runpod.io/graphql"
DEFAULT_IMAGE = "runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04"
DEFAULT_SSH_KEY = Path.home() / ".ssh" / "id_runpod"
DEFAULT_GPU_FALLBACKS = (
    "NVIDIA GeForce RTX 4090",
    "NVIDIA A40",
    "NVIDIA RTX A6000",
    "NVIDIA L40S",
)
REPO_TAR_EXCLUDES = frozenset(
    {
        ".git",
        "experiments",
        "submissions",
        "results",
        ".venv",
        "__pycache__",
        ".pytest_cache",
        ".ruff_cache",
        ".mypy_cache",
        ".DS_Store",
    }
)
REMOTE_REPO_DIR = "/workspace/matchmakers_tcr"
REMOTE_RUN_DIR = "/workspace/run"
REMOTE_TARGETS_DIR = "/workspace/targets"
REMOTE_MSA_DIR = "/workspace/msas"
REMOTE_VENV_DIR = "/workspace/.venv"
REMOTE_BOLTZ_CACHE = "/workspace/weights/boltz"
REMOTE_PROTENIX_ROOT = "/workspace/weights/protenix"


def _get_api_key() -> str:
    key = os.environ.get("RUNPOD_API_KEY", "").strip()
    if not key:
        raise RuntimeError(
            "RUNPOD_API_KEY is not set in the environment. "
            "Provide a Restricted (GraphQL: Read/Write) RunPod API key."
        )
    return key


def graphql_request(
    query: str,
    variables: dict[str, Any] | None = None,
    *,
    timeout_s: float = 30.0,
) -> dict[str, Any]:
    """Execute a RunPod GraphQL query/mutation with Bearer authentication."""
    api_key = _get_api_key()
    payload: dict[str, Any] = {"query": query}
    if variables:
        payload["variables"] = variables
    req = urllib.request.Request(
        RUNPOD_GRAPHQL_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
            "User-Agent": "matchmakers-tcr/0.1",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            raw = resp.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        err_body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"RunPod GraphQL HTTP {exc.code}: {err_body[:600]}") from exc
    data = json.loads(raw)
    if data.get("errors"):
        raise RuntimeError(f"RunPod GraphQL errors: {json.dumps(data['errors'])}")
    if "data" not in data:
        raise RuntimeError(f"Unexpected RunPod response (missing 'data'): {raw[:400]}")
    return data["data"]


def ensure_ssh_key(key_path: Path = DEFAULT_SSH_KEY) -> tuple[Path, str]:
    """Ensure an Ed25519 SSH keypair exists locally and return (private_key, pub_text)."""
    key_path.parent.mkdir(parents=True, exist_ok=True)
    os.chmod(key_path.parent, 0o700)
    pub_path = Path(f"{key_path}.pub")
    if not key_path.is_file() or not pub_path.is_file():
        subprocess.run(
            [
                "ssh-keygen",
                "-t",
                "ed25519",
                "-N",
                "",
                "-f",
                str(key_path),
                "-C",
                "matchmakers-tcr-runpod",
            ],
            check=True,
            stdout=subprocess.DEVNULL,
        )
    os.chmod(key_path, 0o600)
    return key_path, pub_path.read_text(encoding="utf-8").strip()


def get_account_status() -> dict[str, Any]:
    """Return RunPod balance, active pods, and network volumes."""
    q = """
    {
      myself {
        id
        clientBalance
        spendLimit
        networkVolumes {
          id
          name
          size
          dataCenterId
        }
        pods {
          id
          name
          desiredStatus
          costPerHr
          runtime {
            uptimeInSeconds
            ports {
              ip
              isIpPublic
              privatePort
              publicPort
              type
            }
          }
        }
      }
    }
    """
    return graphql_request(q)["myself"]


def get_pod(pod_id: str) -> dict[str, Any] | None:
    """Query detailed runtime state and exposed ports for a single pod."""
    q = """
    query($id: String!) {
      pod(input: { podId: $id }) {
        id
        name
        desiredStatus
        costPerHr
        imageName
        machine {
          podHostId
        }
        runtime {
          uptimeInSeconds
          ports {
            ip
            isIpPublic
            privatePort
            publicPort
            type
          }
          gpus {
            id
            gpuUtilPercent
            memoryUtilPercent
          }
        }
      }
    }
    """
    return graphql_request(q, {"id": pod_id}).get("pod")


def deploy_pod(
    *,
    name: str,
    gpu_types: tuple[str, ...] = DEFAULT_GPU_FALLBACKS,
    gpu_count: int = 1,
    cloud_type: str = "AUTO",
    image_name: str = DEFAULT_IMAGE,
    container_disk_gb: int = 40,
    volume_gb: int = 25,
    min_vcpu: int = 4,
    min_mem_gb: int = 16,
    network_volume_id: str | None = None,
    ssh_pub_key: str,
) -> dict[str, Any]:
    """Deploy an on-demand GPU pod, trying cheapest available (cloud, GPU) pairs first."""
    if cloud_type == "AUTO":
        # Prefer Community ($0.33-$0.35/hr), then cheapest Secure ($0.59/hr A40 -> $0.69 -> $0.89)
        secure_order = sorted(
            gpu_types,
            key=lambda g: (
                0 if "A40" in g else (1 if "A6000" in g else (2 if "4090" in g else 3))
            ),
        )
        candidates: list[tuple[str, str]] = [
            ("COMMUNITY", g) for g in gpu_types
        ] + [("SECURE", g) for g in secure_order]
    else:
        candidates = [(cloud_type, g) for g in gpu_types]

    mutation = """
    mutation($input: PodFindAndDeployOnDemandInput!) {
      podFindAndDeployOnDemand(input: $input) {
        id
        name
        imageName
        costPerHr
        desiredStatus
        machineId
        machine {
          podHostId
        }
      }
    }
    """
    errors: list[str] = []
    for cloud, gpu_id in candidates:
        inp: dict[str, Any] = {
            "cloudType": cloud,
            "gpuCount": gpu_count,
            "volumeInGb": 0 if network_volume_id else volume_gb,
            "containerDiskInGb": container_disk_gb,
            "minVcpuCount": min_vcpu,
            "minMemoryInGb": min_mem_gb,
            "gpuTypeId": gpu_id,
            "name": name,
            "imageName": image_name,
            "dockerArgs": "",
            "ports": "22/tcp",
            "volumeMountPath": "/workspace",
            "supportPublicIp": True,
            "startSsh": True,
            "env": [{"key": "PUBLIC_KEY", "value": ssh_pub_key}],
        }
        if network_volume_id:
            inp["networkVolumeId"] = network_volume_id
        try:
            res = graphql_request(mutation, {"input": inp})
            pod = res.get("podFindAndDeployOnDemand")
            if pod and pod.get("id"):
                pod["_selected_gpu"] = gpu_id
                pod["_selected_cloud"] = cloud
                return pod
        except Exception as exc:
            errors.append(f"{cloud}/{gpu_id}: {exc}")
            print(f"[runpod_ctl] Candidate {cloud}/{gpu_id} unavailable: {exc}", flush=True)
    raise RuntimeError(
        "Failed to deploy any requested RunPod GPU:\n  " + "\n  ".join(errors)
    )


def terminate_pod(pod_id: str) -> None:
    """Permanently terminate a RunPod pod so GPU billing stops immediately."""
    mutation = """
    mutation($id: String!) {
      podTerminate(input: { podId: $id })
    }
    """
    graphql_request(mutation, {"id": pod_id})


def _extract_ssh_endpoint(pod: dict[str, Any]) -> tuple[str, int] | None:
    runtime = pod.get("runtime") or {}
    for p in runtime.get("ports") or []:
        if (
            p.get("privatePort") == 22
            and p.get("ip")
            and p.get("publicPort")
            and p.get("isIpPublic", True)
        ):
            return (str(p["ip"]), int(p["publicPort"]))
    return None


def _ssh_base_args(host: str, port: int, key_path: Path) -> list[str]:
    return [
        "ssh",
        "-i",
        str(key_path),
        "-p",
        str(port),
        "-o",
        "StrictHostKeyChecking=no",
        "-o",
        "UserKnownHostsFile=/dev/null",
        "-o",
        "LogLevel=ERROR",
        "-o",
        "ConnectTimeout=15",
        "-o",
        "ServerAliveInterval=30",
        "-o",
        "ServerAliveCountMax=6",
        f"root@{host}",
    ]


def wait_for_pod_ssh(
    pod_id: str,
    key_path: Path,
    *,
    timeout_s: float = 180.0,
    runtime_null_timeout_s: float = 120.0,
) -> tuple[str, int, dict[str, Any]]:
    """Poll until the pod exposes public TCP port 22 and accepts an SSH command."""
    t_start = time.monotonic()
    deadline = t_start + timeout_s
    last_endpoint: tuple[str, int] | None = None
    saw_runtime = False
    probe_cmd = (
        "echo READY && nvidia-smi --query-gpu=name,memory.total --format=csv,noheader"
    )
    while time.monotonic() < deadline:
        pod = get_pod(pod_id)
        if pod is None:
            raise RuntimeError(f"Pod {pod_id} disappeared while waiting for startup.")
        if pod.get("runtime") is not None:
            saw_runtime = True
        elif not saw_runtime and (time.monotonic() - t_start) >= runtime_null_timeout_s:
            raise TimeoutError(
                f"Pod {pod_id} stuck with runtime=null after "
                f"{time.monotonic() - t_start:.0f}s."
            )
        endpoint = _extract_ssh_endpoint(pod)
        if endpoint is not None:
            host, port = endpoint
            if endpoint != last_endpoint:
                print(
                    f"[runpod_ctl] Pod {pod_id} exposed TCP SSH at root@{host}:{port} "
                    f"(cost=${pod.get('costPerHr')}/hr); testing SSH...",
                    file=sys.stderr,
                    flush=True,
                )
                last_endpoint = endpoint
            try:
                probe = subprocess.run(
                    [*_ssh_base_args(host, port, key_path), probe_cmd],
                    capture_output=True,
                    text=True,
                    timeout=25,
                )
            except subprocess.TimeoutExpired:
                probe = None
            if probe is not None and probe.returncode == 0 and "READY" in probe.stdout:
                gpu_line = probe.stdout.strip().splitlines()[-1]
                print(
                    f"[runpod_ctl] SSH ready on {pod_id}! GPU: {gpu_line}",
                    file=sys.stderr,
                    flush=True,
                )
                return host, port, pod
        time.sleep(5.0)
    raise TimeoutError(f"Timed out after {timeout_s}s waiting for SSH on pod {pod_id}.")


def ssh_exec(
    host: str,
    port: int,
    key_path: Path,
    command: str,
    *,
    check: bool = True,
) -> subprocess.CompletedProcess[str]:
    """Execute a bash command remotely over SSH, streaming output live."""
    cmd = [*_ssh_base_args(host, port, key_path), f"bash -lc {shlex.quote(command)}"]
    return subprocess.run(cmd, check=check, text=True)


def ssh_push_text(
    host: str,
    port: int,
    key_path: Path,
    text: str,
    remote_path: str,
) -> None:
    """Write UTF-8 text content to a remote file over SSH."""
    remote_dir = str(Path(remote_path).parent)
    cmd = [
        *_ssh_base_args(host, port, key_path),
        f"mkdir -p {shlex.quote(remote_dir)} && cat > {shlex.quote(remote_path)}",
    ]
    subprocess.run(cmd, input=text, text=True, check=True)


def ssh_pull_dir(
    host: str,
    port: int,
    key_path: Path,
    remote_dir: str,
    local_dir: Path,
) -> None:
    """Stream a remote directory to local_dir using tar-over-SSH."""
    local_dir.mkdir(parents=True, exist_ok=True)
    tar_path = local_dir / "_pull_bundle.tar.gz"
    cmd = [
        *_ssh_base_args(host, port, key_path),
        f"tar -czf - -C {shlex.quote(remote_dir)} .",
    ]
    with tar_path.open("wb") as fh:
        proc = subprocess.run(cmd, stdout=fh, stderr=subprocess.PIPE)
    if proc.returncode != 0:
        tar_path.unlink(missing_ok=True)
        raise RuntimeError(
            f"Failed pulling {remote_dir}: {proc.stderr.decode('utf-8', errors='replace')}"
        )
    with tarfile.open(tar_path, "r:gz") as tf:
        tf.extractall(local_dir, filter="data")
    tar_path.unlink(missing_ok=True)


def build_yls_pmhc_boltz2_yaml() -> str:
    """Build Boltz-2 3-chain YAML for our YLS (YLSGLNYLV) HLA-A*02:01 pMHC complex."""
    manifest = load_design_manifest()
    yls_pep = manifest.targets["YLS"].peptide
    return (
        "version: 1\n"
        "sequences:\n"
        "  - protein:\n"
        "      id: A\n"
        f"      sequence: {manifest.hla_a0201_heavy_seq}\n"
        "  - protein:\n"
        "      id: B\n"
        f"      sequence: {manifest.human_b2m_seq}\n"
        "  - protein:\n"
        "      id: C\n"
        f"      sequence: {yls_pep}\n"
        "      msa: empty\n"
    )


def run_smoke_yls(args: argparse.Namespace) -> int:
    """End-to-end RunPod smoke test: boot -> predict 10 YLS pMHC structures -> pull -> terminate."""
    t_total = time.perf_counter()
    key_path, pub_key = ensure_ssh_key(Path(args.ssh_key))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    acct_before = get_account_status()
    bal_before = float(acct_before.get("clientBalance") or 0.0)
    print(f"[runpod_ctl] Balance before: ${bal_before:.4f}", flush=True)

    gpu_tuple = tuple(g.strip() for g in args.gpu.split(",") if g.strip())
    pod = deploy_pod(
        name=args.name,
        gpu_types=gpu_tuple,
        gpu_count=1,
        cloud_type=args.cloud,
        image_name=args.image,
        container_disk_gb=40,
        volume_gb=25,
        network_volume_id=args.volume_id or None,
        ssh_pub_key=pub_key,
    )
    pod_id = str(pod["id"])
    cost_per_hr = float(pod.get("costPerHr") or 0.0)
    print(
        f"[runpod_ctl] Deployed pod {pod_id} ({pod.get('_selected_cloud')} / "
        f"{pod.get('_selected_gpu')}, ${cost_per_hr:.2f}/hr)",
        flush=True,
    )

    t_boot_done = 0.0
    t_setup_done = 0.0
    t_pred_done = 0.0
    try:
        host, port, _ = wait_for_pod_ssh(pod_id, key_path, timeout_s=300.0)
        t_boot_done = round(time.perf_counter() - t_total, 2)

        yaml_text = build_yls_pmhc_boltz2_yaml()
        ssh_push_text(host, port, key_path, yaml_text, "/workspace/smoke_yls/yls_pmhc.yaml")

        setup_cmd = (
            "set -euo pipefail; "
            "mkdir -p /workspace/weights/boltz /workspace/smoke_yls/out; "
            "python3 --version; "
            "if ! boltz predict --help 2>/dev/null | grep -q -- '--model'; then "
            "  pip uninstall -y torchvision torchaudio >/dev/null 2>&1 || true; "
            "  pip install -q --no-cache-dir 'torch==2.7.1' 'boltz==2.2.1' "
            "    'cuequivariance-ops-cu12==0.8.1' 'cuequivariance-ops-torch-cu12==0.8.1' "
            "    'cuequivariance-torch==0.8.1'; "
            "fi; "
            "python3 -c \"import torch, cuequivariance_ops_torch; "
            "print('[remote] torch', torch.__version__, 'cuda', torch.cuda.is_available(), "
            "'jit.script', hasattr(torch.jit, 'script'))\"; "
            "boltz predict --help | grep -q -- '--model' && echo '[remote] boltz 2.2.1 ready'"
        )
        print("[runpod_ctl] Installing Boltz-2 on pod...", flush=True)
        t_s0 = time.perf_counter()
        ssh_exec(host, port, key_path, setup_cmd)
        t_setup_done = round(time.perf_counter() - t_s0, 2)
        print(f"[runpod_ctl] Boltz-2 setup finished in {t_setup_done:.1f}s", flush=True)

        pred_cmd = (
            "set -euo pipefail; "
            "export BOLTZ_CACHE=/workspace/weights/boltz; "
            "export PYTHONUNBUFFERED=1; "
            f"boltz predict /workspace/smoke_yls/yls_pmhc.yaml "
            f"--out_dir /workspace/smoke_yls/out "
            f"--cache /workspace/weights/boltz "
            f"--model boltz2 "
            f"--method 'x-ray diffraction' "
            f"--diffusion_samples {int(args.num_samples)} "
            f"--max_parallel_samples {min(5, int(args.num_samples))} "
            f"--recycling_steps 3 "
            f"--sampling_steps 200 "
            f"--seed 101 "
            f"--use_msa_server "
            f"--write_full_pae "
            f"--output_format mmcif "
            f"--num_workers 2 "
            f"--override; "
            "ls -lh /workspace/smoke_yls/out/boltz_results_yls_pmhc/predictions/yls_pmhc"
        )
        print(
            f"[runpod_ctl] Predicting {args.num_samples} YLS pMHC structures with Boltz-2...",
            flush=True,
        )
        t_p0 = time.perf_counter()
        ssh_exec(host, port, key_path, pred_cmd)
        t_pred_done = round(time.perf_counter() - t_p0, 2)
        print(f"[runpod_ctl] Prediction finished in {t_pred_done:.1f}s", flush=True)

        print(f"[runpod_ctl] Pulling predictions + MSAs -> {out_dir}...", flush=True)
        ssh_pull_dir(
            host,
            port,
            key_path,
            "/workspace/smoke_yls/out/boltz_results_yls_pmhc/predictions/yls_pmhc",
            out_dir / "predictions",
        )
        ssh_pull_dir(
            host,
            port,
            key_path,
            "/workspace/smoke_yls/out/boltz_results_yls_pmhc/msa",
            out_dir / "msa",
        )
    finally:
        print(f"[runpod_ctl] Terminating pod {pod_id}...", flush=True)
        try:
            terminate_pod(pod_id)
            print(f"[runpod_ctl] Pod {pod_id} terminated cleanly.", flush=True)
        except Exception as term_exc:
            print(f"[runpod_ctl] WARNING: terminate_pod({pod_id}) error: {term_exc}", flush=True)

    time.sleep(3.0)
    acct_after = get_account_status()
    bal_after = float(acct_after.get("clientBalance") or 0.0)
    total_sec = round(time.perf_counter() - t_total, 2)
    est_cost = round(total_sec / 3600.0 * cost_per_hr, 4)

    pred_dir = out_dir / "predictions"
    cifs = sorted(pred_dir.glob("*.cif"))
    confs = sorted(pred_dir.glob("confidence_*.json"))
    paes = sorted(pred_dir.glob("pae_*.npz"))
    scores = []
    for cf in confs:
        d = json.loads(cf.read_text(encoding="utf-8"))
        scores.append(
            {
                "file": cf.name,
                "confidence_score": d.get("confidence_score"),
                "ptm": d.get("ptm"),
                "iptm": d.get("iptm"),
                "complex_plddt": d.get("complex_plddt"),
            }
        )

    summary = {
        "pod_id": pod_id,
        "gpu": pod.get("_selected_gpu"),
        "cloud": pod.get("_selected_cloud"),
        "cost_per_hr_usd": cost_per_hr,
        "boot_sec": t_boot_done,
        "setup_sec": t_setup_done,
        "predict_sec": t_pred_done,
        "total_wall_sec": total_sec,
        "estimated_cost_usd": est_cost,
        "balance_before_usd": bal_before,
        "balance_after_usd": bal_after,
        "active_pods_after": len(acct_after.get("pods") or []),
        "n_cifs": len(cifs),
        "n_confidence_jsons": len(confs),
        "n_pae_npzs": len(paes),
        "n_msa_files": len(list((out_dir / "msa").glob("*"))) if (out_dir / "msa").is_dir() else 0,
        "out_dir": str(out_dir),
        "model_scores": scores,
    }
    summary_path = out_dir / "runpod_smoke_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    return 0 if len(cifs) == int(args.num_samples) else 1


def _utc_now_iso() -> str:
    return datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def ssh_exec_capture(
    host: str,
    port: int,
    key_path: Path,
    command: str,
    *,
    timeout_s: float = 30.0,
    check: bool = True,
) -> subprocess.CompletedProcess[str]:
    """Execute a remote bash command over SSH and capture stdout/stderr."""
    cmd = [*_ssh_base_args(host, port, key_path), f"bash -lc {shlex.quote(command)}"]
    return subprocess.run(cmd, check=check, capture_output=True, text=True, timeout=timeout_s)


def ssh_push_tar_file(
    host: str,
    port: int,
    key_path: Path,
    tar_path: Path,
    remote_dir: str,
    *,
    skip_old_files: bool = False,
    timeout_s: float = 300.0,
) -> None:
    """Stream a local .tar.gz archive into a remote directory over SSH."""
    extra = " --skip-old-files" if skip_old_files else ""
    q_dir = shlex.quote(remote_dir)
    remote_cmd = (
        f"mkdir -p {q_dir} && "
        f"tar --no-same-owner --no-same-permissions -xzf -{extra} -C {q_dir}"
    )
    cmd = [*_ssh_base_args(host, port, key_path), remote_cmd]
    with tar_path.open("rb") as fh:
        proc = subprocess.run(cmd, stdin=fh, capture_output=True, timeout=timeout_s)
    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", errors="replace")[-1000:]
        raise RuntimeError(f"Failed pushing {tar_path.name} -> {remote_dir}: {err}")


def _build_repo_tarball(dest_tar: Path) -> Path:
    """Archive REPO_ROOT excluding `.git`, `experiments`, `submissions`, `results`, and caches."""
    with tarfile.open(dest_tar, "w:gz") as tf:
        for root, dirs, files in os.walk(REPO_ROOT):
            rel_root = Path(root).relative_to(REPO_ROOT)
            dirs[:] = sorted(
                d for d in dirs if d not in REPO_TAR_EXCLUDES and not d.endswith(".egg-info")
            )
            for fname in sorted(files):
                if fname in REPO_TAR_EXCLUDES or fname.endswith(".pyc"):
                    continue
                full = Path(root) / fname
                arc = str(rel_root / fname) if str(rel_root) != "." else fname
                tf.add(full, arcname=arc, recursive=False)
    return dest_tar


def _build_dir_tarball(src_dir: Path, dest_tar: Path) -> Path:
    """Archive all files inside `src_dir` with paths relative to `src_dir`."""
    with tarfile.open(dest_tar, "w:gz") as tf:
        for root, dirs, files in os.walk(src_dir):
            dirs.sort()
            rel_root = Path(root).relative_to(src_dir)
            for fname in sorted(files):
                if fname.startswith("."):
                    continue
                full = Path(root) / fname
                arc = str(rel_root / fname) if str(rel_root) != "." else fname
                tf.add(full, arcname=arc, recursive=False)
    return dest_tar


def _add_bytes_to_tar(tf: tarfile.TarFile, arcname: str, data: bytes) -> None:
    info = tarfile.TarInfo(name=arcname)
    info.size = len(data)
    info.mtime = int(time.time())
    info.mode = 0o644
    tf.addfile(info, io.BytesIO(data))


def _build_run_inputs_tarball(
    *,
    manifest_path: Path,
    candidates_csv: Path,
    prepared_dir: Path,
    dest_tar: Path,
    local_msa_dir: Path | None = None,
    local_targets_dir: Path | None = None,
) -> Path:
    """Archive manifest, candidates CSV, `cofold_jobs.json`, `inputs/`, and `checkpoints/`."""
    replacements: list[tuple[str, str]] = []
    if local_msa_dir is not None:
        for variant in (str(local_msa_dir.resolve()), str(local_msa_dir)):
            if variant and (variant, REMOTE_MSA_DIR) not in replacements:
                replacements.append((variant, REMOTE_MSA_DIR))
    if local_targets_dir is not None:
        for variant in (str(local_targets_dir.resolve()), str(local_targets_dir)):
            if variant and (variant, REMOTE_TARGETS_DIR) not in replacements:
                replacements.append((variant, REMOTE_TARGETS_DIR))

    with tarfile.open(dest_tar, "w:gz") as tf:
        tf.add(manifest_path, arcname="tcr_design_manifest.json", recursive=False)
        tf.add(candidates_csv, arcname="designed_candidates.csv", recursive=False)
        plan_path = prepared_dir / "cofold_jobs.json"
        if plan_path.is_file():
            tf.add(plan_path, arcname="cofold_jobs.json", recursive=False)

        inputs_dir = prepared_dir / "inputs"
        if inputs_dir.is_dir():
            for root, dirs, files in os.walk(inputs_dir):
                dirs.sort()
                rel_root = Path(root).relative_to(prepared_dir)
                for fname in sorted(files):
                    full = Path(root) / fname
                    arc = str(rel_root / fname)
                    if replacements and full.suffix in (".yaml", ".yml", ".json"):
                        text = full.read_text(encoding="utf-8")
                        for old, new in replacements:
                            text = text.replace(old, new)
                        _add_bytes_to_tar(tf, arc, text.encode("utf-8"))
                    else:
                        tf.add(full, arcname=arc, recursive=False)

        ckpt_dir = prepared_dir / "checkpoints"
        if ckpt_dir.is_dir():
            for root, dirs, files in os.walk(ckpt_dir):
                dirs.sort()
                rel_root = Path(root).relative_to(prepared_dir)
                for fname in sorted(files):
                    if not fname.endswith(".done.json"):
                        continue
                    full = Path(root) / fname
                    tf.add(full, arcname=str(rel_root / fname), recursive=False)
    return dest_tar


def _is_scoring_artifact(fname: str) -> bool:
    return (
        ("_model_" in fname and fname.endswith(".cif"))
        or fname.endswith("sample_0.cif")
        or (fname.startswith("confidence_") and fname.endswith(".json"))
        or ("summary_confidence_" in fname and fname.endswith(".json"))
        or (fname.startswith("pae_") and fname.endswith(".npz"))
        or ("pae" in fname and fname.endswith(".json"))
    )


def _build_scoring_results_tarball(
    results_dir: Path,
    dest_tar: Path,
    *,
    exclude_job_relpaths: set[str] | None = None,
) -> tuple[Path, int]:
    """Archive minimal scoring artifacts (`cif`, `confidence`, `pae`) from local `results/`."""
    excluded = exclude_job_relpaths or set()
    n_files = 0
    with tarfile.open(dest_tar, "w:gz") as tf:
        if results_dir.is_dir():
            for engine_dir in sorted(p for p in results_dir.iterdir() if p.is_dir()):
                for job_dir in sorted(p for p in engine_dir.iterdir() if p.is_dir()):
                    rel_job = f"{engine_dir.name}/{job_dir.name}"
                    if rel_job in excluded:
                        continue
                    for art in sorted(job_dir.iterdir()):
                        if art.is_file() and _is_scoring_artifact(art.name):
                            tf.add(art, arcname=f"{rel_job}/{art.name}", recursive=False)
                            n_files += 1
    return dest_tar, n_files


def _build_pod_bootstrap_cmd() -> str:
    """Return shell command that installs our verified Boltz-2 stack via uv (with pip fallback)."""
    pkgs = (
        "'torch==2.7.1' 'boltz==2.2.1' "
        "'cuequivariance-ops-cu12==0.8.1' "
        "'cuequivariance-ops-torch-cu12==0.8.1' "
        "'cuequivariance-torch==0.8.1' "
        "'gemmi' 'numpy' 'pyyaml'"
    )
    venv_py = f"{REMOTE_VENV_DIR}/bin/python"
    return (
        "set -euo pipefail; "
        f"mkdir -p {REMOTE_BOLTZ_CACHE} {REMOTE_PROTENIX_ROOT} "
        f"{REMOTE_RUN_DIR}/results {REMOTE_RUN_DIR}/checkpoints; "
        f"if [ ! -d {REMOTE_VENV_DIR} ]; then python3 -m venv {REMOTE_VENV_DIR}; fi; "
        f"source {REMOTE_VENV_DIR}/bin/activate; "
        "if ! python3 -c \"import torch, boltz, cuequivariance_ops_torch, gemmi, numpy, yaml; "
        "assert hasattr(torch.jit, 'script')\" 2>/dev/null; then "
        "  if ! command -v uv >/dev/null 2>&1; then "
        "    python3 -m pip install -q --no-cache-dir uv || true; "
        "  fi; "
        "  INSTALLED=0; "
        "  if command -v uv >/dev/null 2>&1; then "
        "    echo '[remote] Installing verified Boltz-2 stack via uv...'; "
        f"    uv pip uninstall --python {venv_py} torchvision torchaudio >/dev/null 2>&1 || true; "
        f"    if uv pip install --python {venv_py} --no-cache {pkgs}; then "
        "      INSTALLED=1; "
        "    else "
        "      echo '[remote] uv install failed; falling back to pip...'; "
        "    fi; "
        "  fi; "
        "  if [ \"$INSTALLED\" -eq 0 ]; then "
        "    python3 -m pip install -q --upgrade pip; "
        "    python3 -m pip uninstall -y torchvision torchaudio >/dev/null 2>&1 || true; "
        f"    python3 -m pip install -q --no-cache-dir {pkgs}; "
        "  fi; "
        "fi; "
        f"python3 -m pip install -q --no-deps -e {REMOTE_REPO_DIR}; "
        "python3 -c \"import torch, boltz, cuequivariance_ops_torch, gemmi, numpy, yaml; "
        "assert torch.cuda.is_available(), 'CUDA unavailable'; "
        "print('[remote] stack OK torch=' + torch.__version__ + "
        "' cuda=' + str(torch.cuda.is_available()) + "
        "' gpus=' + str(torch.cuda.device_count()) + "
        "' gemmi=' + gemmi.__version__)\""
    )


def _build_pod_launcher_script(
    *,
    pod_index: int,
    shard_indices: list[int],
    total_shards: int,
    engines: list[str],
    boltz_chunk_size: int,
    seed: int,
    diffusion_samples: int,
    recycling_steps: int,
    sampling_steps: int,
    no_decoys: bool,
    use_msa_server: bool,
    groove_only: bool,
    has_msa_dir: bool,
    targets: list[str] | None,
    bootstrap_cmd: str | None = None,
) -> str:
    """Build `/workspace/run/launch_pod.sh` to execute all local GPU shards detached via nohup."""
    extra_flags: list[str] = []
    if no_decoys:
        extra_flags.append("--no-decoys")
    if use_msa_server:
        extra_flags.append("--use-msa-server")
    if groove_only:
        extra_flags.append("--groove-only")
    if has_msa_dir:
        extra_flags.extend(["--msa-dir", REMOTE_MSA_DIR])
    if targets:
        extra_flags.append("--targets")
        extra_flags.extend(targets)

    eng_str = " ".join(shlex.quote(e) for e in engines)
    extra_str = " ".join(shlex.quote(f) for f in extra_flags)
    shards_bash = " ".join(str(s) for s in shard_indices)

    lines = [
        "#!/usr/bin/env bash",
        "set -uo pipefail",
    ]
    if bootstrap_cmd:
        lines.extend(
            [
                "echo \"[launch_pod] pod="
                + str(pod_index)
                + " running detached bootstrap at $(date -u +%Y-%m-%dT%H:%M:%SZ)\"",
                f"if ! bash -lc {shlex.quote(bootstrap_cmd)}; then",
                "  FINISHED_UTC=\"$(date -u +%Y-%m-%dT%H:%M:%SZ)\"",
                f"  cat > {REMOTE_RUN_DIR}/pod_done.json.tmp <<EOF",
                "  {",
                f"    \"pod_index\": {pod_index},",
                f"    \"shard_indices\": {json.dumps(shard_indices)},",
                "    \"returncode\": 1,",
                "    \"error\": \"detached_bootstrap_failed\",",
                "    \"finished_at_utc\": \"${FINISHED_UTC}\"",
                "  }",
                "EOF",
                f"  mv {REMOTE_RUN_DIR}/pod_done.json.tmp {REMOTE_RUN_DIR}/pod_done.json",
                "  exit 1",
                "fi",
            ]
        )
    lines.extend(
        [
            f"source {REMOTE_VENV_DIR}/bin/activate",
            f"export BOLTZ_CACHE={REMOTE_BOLTZ_CACHE}",
            f"export PROTENIX_ROOT_DIR={REMOTE_PROTENIX_ROOT}",
            f"export MATCHMAKERS_REF_DIR={REMOTE_REPO_DIR}/data/reference",
            "export PYTHONUNBUFFERED=1",
            f"SHARDS=({shards_bash})",
            "PIDS=()",
            "echo \"[launch_pod] pod="
            + str(pod_index)
            + " started at $(date -u +%Y-%m-%dT%H:%M:%SZ) shards=${SHARDS[*]}\"",
            "for local_gpu in \"${!SHARDS[@]}\"; do",
            "  s_idx=\"${SHARDS[$local_gpu]}\"",
            f"  s_log=\"{REMOTE_RUN_DIR}/shard_${{s_idx}}.log\"",
            "  echo \"[launch_pod] launching GPU=${local_gpu} shard=${s_idx}/"
            + str(total_shards)
            + " -> ${s_log}\"",
            "  CUDA_VISIBLE_DEVICES=\"${local_gpu}\" python3 "
            f"{REMOTE_REPO_DIR}/scripts/run_cofold_screen.py "
            "--mode run-local "
            f"--manifest {REMOTE_RUN_DIR}/tcr_design_manifest.json "
            f"--candidates-csv {REMOTE_RUN_DIR}/designed_candidates.csv "
            f"--out-dir {REMOTE_RUN_DIR} "
            f"--targets-dir {REMOTE_TARGETS_DIR} "
            f"--boltz-cache {REMOTE_BOLTZ_CACHE} "
            f"--protenix-root {REMOTE_PROTENIX_ROOT} "
            f"--boltz-chunk-size {boltz_chunk_size} "
            f"--seed {seed} "
            f"--diffusion-samples {diffusion_samples} "
            f"--recycling-steps {recycling_steps} "
            f"--sampling-steps {sampling_steps} "
            "--shard-index \"${s_idx}\" "
            f"--num-shards {total_shards} "
            f"--engines {eng_str} "
            f"{extra_str} "
            ">\"${s_log}\" 2>&1 &",
            "  PIDS+=(\"$!\")",
            "done",
            "RC=0",
            "for i in \"${!PIDS[@]}\"; do",
            "  if ! wait \"${PIDS[$i]}\"; then",
            "    echo \"[launch_pod] shard ${SHARDS[$i]} failed\"",
            "    RC=1",
            "  else",
            "    echo \"[launch_pod] shard ${SHARDS[$i]} completed cleanly\"",
            "  fi",
            "done",
            "FINISHED_UTC=\"$(date -u +%Y-%m-%dT%H:%M:%SZ)\"",
            f"cat > {REMOTE_RUN_DIR}/pod_done.json.tmp <<EOF",
            "{",
            f"  \"pod_index\": {pod_index},",
            f"  \"shard_indices\": {json.dumps(shard_indices)},",
            "  \"returncode\": ${RC},",
            "  \"finished_at_utc\": \"${FINISHED_UTC}\"",
            "}",
            "EOF",
            f"mv {REMOTE_RUN_DIR}/pod_done.json.tmp {REMOTE_RUN_DIR}/pod_done.json",
            "echo \"[launch_pod] pod="
            + str(pod_index)
            + " finished rc=${RC} at ${FINISHED_UTC}\"",
            "exit ${RC}",
        ]
    )
    return "\n".join(lines) + "\n"


def _compute_wave_shard_plan(
    jobs_raw: list[dict[str, Any]],
    *,
    num_pods: int,
    gpu_count: int,
) -> list[dict[str, Any]]:
    """Assign global shards `[0 .. num_pods*gpu_count - 1]` across pods and count jobs."""
    total_shards = num_pods * gpu_count
    plan: list[dict[str, Any]] = []
    for pod_idx in range(num_pods):
        shard_indices = [pod_idx * gpu_count + g for g in range(gpu_count)]
        shard_set = set(shard_indices)
        shard_job_counts: dict[str, int] = {str(s): 0 for s in shard_indices}
        by_engine: dict[str, int] = {}
        total_for_pod = 0
        for idx, job in enumerate(jobs_raw):
            s = idx % total_shards
            if s in shard_set:
                shard_job_counts[str(s)] += 1
                eng = str(job["engine"])
                by_engine[eng] = by_engine.get(eng, 0) + 1
                total_for_pod += 1
        plan.append(
            {
                "pod_index": pod_idx,
                "shard_indices": shard_indices,
                "shard_job_counts": shard_job_counts,
                "shard_total_jobs": total_for_pod,
                "shard_jobs_by_engine": by_engine,
            }
        )
    return plan


def _cleanup_pods_best_effort(pod_ids: list[str], *, reason: str) -> None:
    if not pod_ids:
        return
    print(
        f"[runpod_ctl] Cleanup ({reason}): terminating {len(pod_ids)} pod(s): {pod_ids}",
        file=sys.stderr,
        flush=True,
    )
    for pid in pod_ids:
        try:
            terminate_pod(pid)
            print(f"[runpod_ctl] Terminated pod {pid}", file=sys.stderr, flush=True)
        except Exception as exc:
            print(
                f"[runpod_ctl] WARNING: failed terminating pod {pid}: {exc}",
                file=sys.stderr,
                flush=True,
            )


def _write_json_atomic(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def run_deploy_wave(args: argparse.Namespace) -> int:
    """Deploy N RunPod pods, sync repo/targets/inputs, bootstrap Boltz-2, and launch detached."""
    if args.num_pods < 1 or args.gpu_count < 1:
        raise ValueError("--num-pods and --gpu-count must both be >= 1.")
    if args.boltz_chunk_size < 1:
        raise ValueError("--boltz-chunk-size must be >= 1.")

    manifest_path = Path(args.manifest)
    candidates_csv = Path(args.candidates_csv)
    targets_dir = Path(args.targets_dir)
    out_dir = Path(args.out_dir)
    prepared_dir = Path(args.prepared_dir) if args.prepared_dir else out_dir
    msa_dir = Path(args.msa_dir) if args.msa_dir else None
    wave_state_path = Path(args.wave_state) if args.wave_state else out_dir / "wave_state.json"

    if not manifest_path.is_file():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")
    if not candidates_csv.is_file():
        raise FileNotFoundError(f"Candidates CSV not found: {candidates_csv}")
    if not targets_dir.is_dir():
        raise FileNotFoundError(f"Targets directory not found: {targets_dir}")
    if msa_dir is not None and not msa_dir.is_dir():
        raise FileNotFoundError(f"MSA directory not found: {msa_dir}")

    manifest = load_design_manifest(manifest_path)
    plan_path = prepared_dir / "cofold_jobs.json"
    if args.force_prepare or not plan_path.is_file():
        candidates = read_records_csv(candidates_csv, DesignedCandidateRecord)
        if args.targets:
            wanted = set(args.targets)
            candidates = [c for c in candidates if c.target_id in wanted]
        prepared_jobs = prepare_cofold_jobs(
            candidates,
            manifest,
            prepared_dir,
            engines=args.engines,
            include_decoys=not args.no_decoys,
            groove_only=args.groove_only,
            msa_dir=msa_dir,
            targets_dir=targets_dir,
            template_matrix=args.template_matrix,
            template_top_k=args.template_top_k,
            max_candidates_per_target=args.max_candidates_per_target,
            use_msa_server=args.use_msa_server,
        )
        jobs_raw = [j.to_dict() for j in prepared_jobs]
    else:
        wanted_engines = set(args.engines)
        jobs_raw = [
            j
            for j in json.loads(plan_path.read_text(encoding="utf-8"))
            if str(j.get("engine")) in wanted_engines
        ]

    if not jobs_raw:
        raise RuntimeError(f"No co-fold jobs matched engines={args.engines} in {plan_path}")

    total_jobs_by_engine: dict[str, int] = {}
    for j in jobs_raw:
        eng = str(j["engine"])
        total_jobs_by_engine[eng] = total_jobs_by_engine.get(eng, 0) + 1

    shard_plan = _compute_wave_shard_plan(
        jobs_raw, num_pods=args.num_pods, gpu_count=args.gpu_count
    )
    total_shards = args.num_pods * args.gpu_count
    stamp = datetime.datetime.now(datetime.UTC).strftime("%Y%m%d%H%M")
    wave_name = args.wave_name or f"tcr-wave-{stamp}"
    gpu_tuple = tuple(g.strip() for g in args.gpu.split(",") if g.strip())

    if args.dry_run:
        sample_launcher = _build_pod_launcher_script(
            pod_index=0,
            shard_indices=shard_plan[0]["shard_indices"],
            total_shards=total_shards,
            engines=list(args.engines),
            boltz_chunk_size=args.boltz_chunk_size,
            seed=args.seed,
            diffusion_samples=args.diffusion_samples,
            recycling_steps=args.recycling_steps,
            sampling_steps=args.sampling_steps,
            no_decoys=args.no_decoys,
            use_msa_server=args.use_msa_server,
            groove_only=args.groove_only,
            has_msa_dir=msa_dir is not None,
            targets=args.targets,
        )
        dry_summary = {
            "mode": "deploy-wave",
            "dry_run": True,
            "wave_name": wave_name,
            "wave_state_path": str(wave_state_path),
            "candidates_csv": str(candidates_csv),
            "prepared_dir": str(prepared_dir),
            "targets_dir": str(targets_dir),
            "msa_dir": str(msa_dir) if msa_dir else None,
            "engines": list(args.engines),
            "boltz_chunk_size": args.boltz_chunk_size,
            "no_decoys": args.no_decoys,
            "use_msa_server": args.use_msa_server,
            "num_pods": args.num_pods,
            "gpu_count_per_pod": args.gpu_count,
            "total_shards": total_shards,
            "gpu_candidates": list(gpu_tuple),
            "cloud": args.cloud,
            "image": args.image,
            "total_jobs": len(jobs_raw),
            "total_jobs_by_engine": total_jobs_by_engine,
            "pod_shards": shard_plan,
            "sample_pod0_launcher": sample_launcher,
        }
        print(json.dumps(dry_summary, indent=2))
        return 0

    key_path, pub_key = ensure_ssh_key(Path(args.ssh_key))
    acct_before = get_account_status()
    bal_before = float(acct_before.get("clientBalance") or 0.0)
    print(
        f"[runpod_ctl] deploy-wave '{wave_name}' | pods={args.num_pods}x{args.gpu_count}GPU | "
        f"jobs={len(jobs_raw)} | balance_before=${bal_before:.4f}",
        file=sys.stderr,
        flush=True,
    )

    deployed_pod_ids: list[str] = []
    deployed_pods: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory(prefix="runpod_wave_pack_") as tmp_pack_str:
        tmp_pack = Path(tmp_pack_str)
        print(
            "[runpod_ctl] Packing repo, targets, and prepared inputs tarballs...",
            file=sys.stderr,
            flush=True,
        )
        repo_tar = _build_repo_tarball(tmp_pack / "repo.tar.gz")
        targets_tar = _build_dir_tarball(targets_dir, tmp_pack / "targets.tar.gz")
        inputs_tar = _build_run_inputs_tarball(
            manifest_path=manifest_path,
            candidates_csv=candidates_csv,
            prepared_dir=prepared_dir,
            dest_tar=tmp_pack / "run_inputs.tar.gz",
            local_msa_dir=msa_dir,
            local_targets_dir=targets_dir,
        )
        msa_tar = _build_dir_tarball(msa_dir, tmp_pack / "msas.tar.gz") if msa_dir else None
        print(
            f"[runpod_ctl] Packed tarballs: repo={repo_tar.stat().st_size // 1024}KB "
            f"targets={targets_tar.stat().st_size // 1024}KB "
            f"inputs={inputs_tar.stat().st_size // 1024}KB",
            file=sys.stderr,
            flush=True,
        )

        try:
            # 1. Deploy all N pods and record IDs immediately so any error triggers full cleanup.
            for p_plan in shard_plan:
                pod_idx = int(p_plan["pod_index"])
                pod_name = f"{wave_name}-p{pod_idx}"
                pod = deploy_pod(
                    name=pod_name,
                    gpu_types=gpu_tuple,
                    gpu_count=args.gpu_count,
                    cloud_type=args.cloud,
                    image_name=args.image,
                    container_disk_gb=args.container_disk_gb,
                    volume_gb=args.volume_gb,
                    min_vcpu=args.min_vcpu,
                    min_mem_gb=args.min_mem_gb,
                    network_volume_id=args.volume_id or None,
                    ssh_pub_key=pub_key,
                )
                pid = str(pod["id"])
                deployed_pod_ids.append(pid)
                deployed_pods.append({"pod": pod, "plan": p_plan, "name": pod_name})
                sel_cloud = pod.get("_selected_cloud")
                sel_gpu = pod.get("_selected_gpu")
                print(
                    f"[runpod_ctl] Deployed pod {pod_idx}/{args.num_pods}: {pid} "
                    f"({sel_cloud} / {sel_gpu} x{args.gpu_count}, "
                    f"${float(pod.get('costPerHr') or 0.0):.2f}/hr)",
                    file=sys.stderr,
                    flush=True,
                )

            bootstrap_cmd = _build_pod_bootstrap_cmd()
            state_lock = threading.Lock()
            deploy_lock = threading.Lock()
            abort_event = threading.Event()
            max_attempts = 1 + max(0, int(args.pod_retries))
            detached_bootstrap = bool(args.detached_bootstrap)

            def _rotate_gpus(failed_gpu: str | None) -> tuple[str, ...]:
                if not failed_gpu or failed_gpu not in gpu_tuple or len(gpu_tuple) <= 1:
                    return gpu_tuple
                return tuple(g for g in gpu_tuple if g != failed_gpu) + (failed_gpu,)

            # 2. In parallel: wait SSH -> tar-push -> bootstrap -> detached nohup launch,
            #    retrying/replacing individual flaky pods without tearing down healthy peers.
            def _configure_and_launch(entry: dict[str, Any]) -> dict[str, Any]:
                pod = entry["pod"]
                p_plan = entry["plan"]
                pod_idx = int(p_plan["pod_index"])
                pod_name = str(entry["name"])

                last_exc: Exception | None = None
                for attempt in range(max_attempts):
                    pid = str(pod["id"])
                    try:
                        host, port, _ = wait_for_pod_ssh(
                            pid,
                            key_path,
                            timeout_s=args.ssh_timeout,
                            runtime_null_timeout_s=args.runtime_null_timeout,
                        )

                        print(
                            f"[runpod_ctl] Pod {pod_idx} ({pid}): pushing repo/targets/inputs...",
                            file=sys.stderr,
                            flush=True,
                        )
                        ssh_push_tar_file(host, port, key_path, repo_tar, REMOTE_REPO_DIR)
                        ssh_push_tar_file(host, port, key_path, targets_tar, REMOTE_TARGETS_DIR)
                        ssh_exec_capture(
                            host,
                            port,
                            key_path,
                            f"for f in {REMOTE_TARGETS_DIR}/*/*.cif; do "
                            f"[ -f \"$f\" ] && ln -sf \"$f\" "
                            f"{REMOTE_TARGETS_DIR}/\"$(basename \"$f\")\"; "
                            "done; true",
                            timeout_s=30.0,
                        )
                        ssh_push_tar_file(host, port, key_path, inputs_tar, REMOTE_RUN_DIR)
                        if msa_tar is not None:
                            ssh_push_tar_file(host, port, key_path, msa_tar, REMOTE_MSA_DIR)

                        if not args.skip_bootstrap and not detached_bootstrap:
                            print(
                                f"[runpod_ctl] Pod {pod_idx} ({pid}): "
                                "bootstrapping verified Boltz-2 stack (uv)...",
                                file=sys.stderr,
                                flush=True,
                            )
                            boot_res = ssh_exec_capture(
                                host,
                                port,
                                key_path,
                                bootstrap_cmd,
                                timeout_s=args.bootstrap_timeout,
                                check=False,
                            )
                            if boot_res.returncode != 0:
                                raise RuntimeError(
                                    f"Pod {pod_idx} ({pid}) bootstrap failed "
                                    f"(rc={boot_res.returncode}):\n"
                                    f"{boot_res.stdout[-800:]}\n{boot_res.stderr[-1200:]}"
                                )
                            for line in boot_res.stdout.strip().splitlines()[-3:]:
                                print(
                                    f"[runpod_ctl] Pod {pod_idx}: {line}",
                                    file=sys.stderr,
                                    flush=True,
                                )

                        launcher_script = _build_pod_launcher_script(
                            pod_index=pod_idx,
                            shard_indices=list(p_plan["shard_indices"]),
                            total_shards=total_shards,
                            engines=list(args.engines),
                            boltz_chunk_size=args.boltz_chunk_size,
                            seed=args.seed,
                            diffusion_samples=args.diffusion_samples,
                            recycling_steps=args.recycling_steps,
                            sampling_steps=args.sampling_steps,
                            no_decoys=args.no_decoys,
                            use_msa_server=args.use_msa_server,
                            groove_only=args.groove_only,
                            has_msa_dir=msa_dir is not None,
                            targets=args.targets,
                            bootstrap_cmd=(
                                bootstrap_cmd
                                if (detached_bootstrap and not args.skip_bootstrap)
                                else None
                            ),
                        )
                        launcher_remote = f"{REMOTE_RUN_DIR}/launch_pod.sh"
                        ssh_push_text(host, port, key_path, launcher_script, launcher_remote)

                        remote_log = f"{REMOTE_RUN_DIR}/wave_pod_{pod_idx}.log"
                        done_flag = f"{REMOTE_RUN_DIR}/pod_done.json"
                        launch_cmd = (
                            f"set -euo pipefail; "
                            f"chmod +x {launcher_remote}; "
                            f"rm -f {done_flag}; "
                            f"nohup bash {launcher_remote} > {remote_log} 2>&1 < /dev/null & "
                            f"LPID=$!; "
                            f"sleep 1; "
                            f"if ! kill -0 \"$LPID\" 2>/dev/null && [ ! -f {done_flag} ]; then "
                            f"  echo 'Detached launcher died immediately' >&2; "
                            f"  tail -n 30 {remote_log} >&2 || true; "
                            f"  exit 1; "
                            f"fi; "
                            f"echo \"LAUNCHED_PID=$LPID\""
                        )
                        l_res = ssh_exec_capture(
                            host, port, key_path, launch_cmd, timeout_s=30.0, check=False
                        )
                        if l_res.returncode != 0:
                            raise RuntimeError(
                                f"Pod {pod_idx} ({pid}) detached launch failed: "
                                f"{l_res.stderr[-1000:]}"
                            )
                        print(
                            f"[runpod_ctl] Pod {pod_idx} ({pid}) launched detached: "
                            f"{l_res.stdout.strip()}",
                            file=sys.stderr,
                            flush=True,
                        )
                        return {
                            "pod_index": pod_idx,
                            "pod_id": pid,
                            "name": pod_name,
                            "gpu": pod.get("_selected_gpu"),
                            "cloud": pod.get("_selected_cloud"),
                            "gpu_count": args.gpu_count,
                            "cost_per_hr_usd": float(pod.get("costPerHr") or 0.0),
                            "host": host,
                            "port": port,
                            "shard_indices": list(p_plan["shard_indices"]),
                            "shard_job_counts": dict(p_plan["shard_job_counts"]),
                            "shard_total_jobs": int(p_plan["shard_total_jobs"]),
                            "shard_jobs_by_engine": dict(p_plan["shard_jobs_by_engine"]),
                            "remote_log": remote_log,
                            "status": "running",
                            "launched_at_utc": _utc_now_iso(),
                        }
                    except Exception as exc:
                        last_exc = exc
                        print(
                            f"[runpod_ctl] Pod slot {pod_idx} ({pid}) attempt "
                            f"{attempt + 1}/{max_attempts} FAILED: {exc}",
                            file=sys.stderr,
                            flush=True,
                        )
                        try:
                            terminate_pod(pid)
                            print(
                                f"[runpod_ctl] Terminated failed pod {pid} (slot {pod_idx}).",
                                file=sys.stderr,
                                flush=True,
                            )
                        except Exception as term_exc:
                            print(
                                f"[runpod_ctl] WARNING: terminate_pod({pid}) failed: {term_exc}",
                                file=sys.stderr,
                                flush=True,
                            )
                        with state_lock:
                            if pid in deployed_pod_ids:
                                deployed_pod_ids.remove(pid)

                        if attempt + 1 >= max_attempts or abort_event.is_set():
                            abort_event.set()
                            raise

                        failed_cloud = str(pod.get("_selected_cloud") or "")
                        failed_gpu = str(pod.get("_selected_gpu") or "")
                        retry_cloud = (
                            "SECURE"
                            if (
                                args.cloud == "AUTO"
                                and (failed_cloud == "COMMUNITY" or attempt >= 1)
                            )
                            else args.cloud
                        )
                        retry_gpus = _rotate_gpus(failed_gpu)
                        pod_name = f"{wave_name}-p{pod_idx}-r{attempt + 1}"
                        print(
                            f"[runpod_ctl] Redeploying replacement for slot {pod_idx} "
                            f"(retry {attempt + 1}/{args.pod_retries}, cloud={retry_cloud})...",
                            file=sys.stderr,
                            flush=True,
                        )
                        with deploy_lock:
                            if abort_event.is_set():
                                raise
                            pod = deploy_pod(
                                name=pod_name,
                                gpu_types=retry_gpus,
                                gpu_count=args.gpu_count,
                                cloud_type=retry_cloud,
                                image_name=args.image,
                                container_disk_gb=args.container_disk_gb,
                                volume_gb=args.volume_gb,
                                min_vcpu=args.min_vcpu,
                                min_mem_gb=args.min_mem_gb,
                                network_volume_id=args.volume_id or None,
                                ssh_pub_key=pub_key,
                            )
                            new_pid = str(pod["id"])
                            with state_lock:
                                deployed_pod_ids.append(new_pid)
                        print(
                            f"[runpod_ctl] Replacement pod for slot {pod_idx}: {new_pid} "
                            f"({pod.get('_selected_cloud')} / {pod.get('_selected_gpu')}, "
                            f"${float(pod.get('costPerHr') or 0.0):.2f}/hr)",
                            file=sys.stderr,
                            flush=True,
                        )
                assert last_exc is not None
                raise last_exc

            pod_records: list[dict[str, Any]] = []
            slot_errors: list[str] = []
            with concurrent.futures.ThreadPoolExecutor(max_workers=args.num_pods) as pool:
                fut_to_idx = {
                    pool.submit(_configure_and_launch, entry): int(entry["plan"]["pod_index"])
                    for entry in deployed_pods
                }
                for fut in concurrent.futures.as_completed(fut_to_idx):
                    slot_idx = fut_to_idx[fut]
                    try:
                        pod_records.append(fut.result())
                    except Exception as exc:
                        msg = f"slot {slot_idx}: {exc}"
                        slot_errors.append(msg)
                        abort_event.set()
                        print(
                            f"[runpod_ctl] ERROR: {msg}",
                            file=sys.stderr,
                            flush=True,
                        )
            if slot_errors:
                raise RuntimeError(
                    "deploy-wave failed on one or more pod slots: " + " | ".join(slot_errors)
                )
            pod_records.sort(key=lambda r: int(r["pod_index"]))

            wave_state: dict[str, Any] = {
                "schema_version": "1.0.0",
                "wave_name": wave_name,
                "created_at_utc": _utc_now_iso(),
                "balance_before_usd": bal_before,
                "local_out_dir": str(out_dir),
                "prepared_dir": str(prepared_dir),
                "candidates_csv": str(candidates_csv),
                "manifest": str(manifest_path),
                "targets_dir": str(targets_dir),
                "msa_dir": str(msa_dir) if msa_dir else None,
                "engines": list(args.engines),
                "targets": list(args.targets) if args.targets else None,
                "no_decoys": bool(args.no_decoys),
                "use_msa_server": bool(args.use_msa_server),
                "groove_only": bool(args.groove_only),
                "boltz_chunk_size": int(args.boltz_chunk_size),
                "seed": int(args.seed),
                "diffusion_samples": int(args.diffusion_samples),
                "recycling_steps": int(args.recycling_steps),
                "sampling_steps": int(args.sampling_steps),
                "total_jobs": len(jobs_raw),
                "total_jobs_by_engine": total_jobs_by_engine,
                "num_pods": int(args.num_pods),
                "gpu_count_per_pod": int(args.gpu_count),
                "total_shards": total_shards,
                "remote_repo_dir": REMOTE_REPO_DIR,
                "remote_run_dir": REMOTE_RUN_DIR,
                "remote_targets_dir": REMOTE_TARGETS_DIR,
                "remote_venv_dir": REMOTE_VENV_DIR,
                "ssh_key": str(key_path),
                "pods": pod_records,
            }
            _write_json_atomic(wave_state_path, wave_state)
        except BaseException as exc:
            _cleanup_pods_best_effort(list(deployed_pod_ids), reason=f"deploy-wave error: {exc}")
            raise

    print(
        json.dumps(
            {
                "mode": "deploy-wave",
                "wave_name": wave_name,
                "wave_state": str(wave_state_path),
                "total_jobs": len(jobs_raw),
                "total_jobs_by_engine": total_jobs_by_engine,
                "total_shards": total_shards,
                "pods": [
                    {
                        "pod_index": p["pod_index"],
                        "pod_id": p["pod_id"],
                        "gpu": p["gpu"],
                        "cloud": p["cloud"],
                        "cost_per_hr_usd": p["cost_per_hr_usd"],
                        "host": p["host"],
                        "port": p["port"],
                        "shard_indices": p["shard_indices"],
                        "shard_total_jobs": p["shard_total_jobs"],
                    }
                    for p in wave_state["pods"]
                ],
            },
            indent=2,
        )
    )
    return 0


def _probe_pod_status(
    pod_rec: dict[str, Any],
    *,
    live_gql_pod: dict[str, Any] | None,
    engines: list[str],
    remote_run_dir: str,
    key_path: Path,
    tail_lines: int,
    ssh_timeout: float,
) -> dict[str, Any]:
    """Query GraphQL runtime info + SSH checkpoint counts, nvidia-smi, and log tails for 1 pod."""
    pod_id = str(pod_rec["pod_id"])
    host = str(pod_rec["host"])
    port = int(pod_rec["port"])
    gql_status = "TERMINATED_OR_MISSING"
    uptime_sec = 0
    cost_per_hr = float(pod_rec.get("cost_per_hr_usd") or 0.0)

    if live_gql_pod is not None:
        gql_status = str(live_gql_pod.get("desiredStatus") or "UNKNOWN")
        cost_per_hr = float(live_gql_pod.get("costPerHr") or cost_per_hr)
        runtime = live_gql_pod.get("runtime") or {}
        uptime_sec = int(runtime.get("uptimeInSeconds") or 0)
        ep = _extract_ssh_endpoint(live_gql_pod)
        if ep is not None:
            host, port = ep

    est_cost_usd = round((uptime_sec / 3600.0) * cost_per_hr, 4)
    result: dict[str, Any] = {
        "pod_index": pod_rec["pod_index"],
        "pod_id": pod_id,
        "gpu": pod_rec.get("gpu"),
        "graphql_status": gql_status,
        "uptime_sec": uptime_sec,
        "cost_per_hr_usd": cost_per_hr,
        "est_cost_usd": est_cost_usd,
        "shard_indices": pod_rec.get("shard_indices", []),
        "shard_total_jobs": int(pod_rec.get("shard_total_jobs") or 0),
        "completed_jobs": 0,
        "completed_by_engine": {eng: 0 for eng in engines},
        "active_worker_procs": 0,
        "pod_done": None,
        "nvidia_smi": [],
        "log_tail": [],
        "ssh_ok": False,
        "ssh_error": None,
    }
    if live_gql_pod is None:
        result["ssh_error"] = "pod not present in RunPod GraphQL account status"
        return result

    probe_py = "\n".join(
        [
            "import glob, json, os, shutil, subprocess",
            f"run_dir = {remote_run_dir!r}",
            f"engines = {engines!r}",
            f"tail_n = {int(tail_lines)}",
            "by_eng = {}",
            "for e in engines:",
            "    p = os.path.join(run_dir, 'checkpoints', e)",
            "    by_eng[e] = (",
            "        len([f for f in os.listdir(p) if f.endswith('.done.json')])",
            "        if os.path.isdir(p) else 0",
            "    )",
            "procs = 0",
            "if shutil.which('pgrep'):",
            "    pg = subprocess.run(",
            "        ['pgrep', '-fc', 'run_cofold_screen.py|launch_pod.sh'],",
            "        capture_output=True, text=True,",
            "    )",
            "    if pg.returncode == 0 and pg.stdout.strip().isdigit():",
            "        procs = int(pg.stdout.strip())",
            "done_p = os.path.join(run_dir, 'pod_done.json')",
            "pod_done = json.loads(open(done_p).read()) if os.path.isfile(done_p) else None",
            "nv_lines = []",
            "if shutil.which('nvidia-smi'):",
            "    nv_q = 'index,name,utilization.gpu,memory.used,memory.total'",
            "    nv = subprocess.run(",
            "        ['nvidia-smi', f'--query-gpu={nv_q}', '--format=csv,noheader'],",
            "        capture_output=True, text=True,",
            "    )",
            "    if nv.returncode == 0:",
            "        nv_lines = [l.strip() for l in nv.stdout.splitlines() if l.strip()]",
            "logs = sorted(glob.glob(os.path.join(run_dir, 'shard_*.log')))",
            "if not logs:",
            "    logs = sorted(glob.glob(os.path.join(run_dir, 'wave_pod_*.log')))",
            "tails = []",
            "for lf in logs:",
            "    with open(lf, errors='replace') as fh:",
            "        lines = [l.rstrip() for l in fh.readlines()[-tail_n:]]",
            "    tails.append({'file': os.path.basename(lf), 'lines': lines})",
            "print(json.dumps({",
            "    'by_eng': by_eng, 'procs': procs, 'pod_done': pod_done,",
            "    'nvidia_smi': nv_lines, 'tails': tails,",
            "}))",
        ]
    )
    try:
        proc = ssh_exec_capture(
            host,
            port,
            key_path,
            f"python3 -c {shlex.quote(probe_py)}",
            timeout_s=ssh_timeout,
            check=False,
        )
        if proc.returncode != 0:
            result["ssh_error"] = (proc.stderr or proc.stdout).strip()[-400:]
            return result
        parsed = json.loads(proc.stdout.strip().splitlines()[-1])
        by_eng = {str(k): int(v) for k, v in (parsed.get("by_eng") or {}).items()}
        result["completed_by_engine"] = by_eng
        result["completed_jobs"] = sum(by_eng.values())
        result["active_worker_procs"] = int(parsed.get("procs") or 0)
        result["pod_done"] = parsed.get("pod_done")
        result["nvidia_smi"] = list(parsed.get("nvidia_smi") or [])
        result["log_tail"] = list(parsed.get("tails") or [])
        result["ssh_ok"] = True
    except Exception as exc:
        result["ssh_error"] = str(exc)
    return result


def run_poll_wave(args: argparse.Namespace) -> int:
    """Poll GraphQL state, balance, checkpoint progress, nvidia-smi, and logs across wave pods."""
    state_path = Path(args.wave_state)
    state = json.loads(state_path.read_text(encoding="utf-8"))
    key_path = Path(args.ssh_key or state.get("ssh_key") or DEFAULT_SSH_KEY)
    engines = list(state.get("engines") or ["boltz2_xray", "boltz2_md"])
    remote_run_dir = str(state.get("remote_run_dir") or REMOTE_RUN_DIR)

    acct = get_account_status()
    live_pods_by_id = {str(p["id"]): p for p in (acct.get("pods") or [])}
    wave_pods = list(state.get("pods") or [])

    pod_reports: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, len(wave_pods))) as pool:
        futs = [
            pool.submit(
                _probe_pod_status,
                p,
                live_gql_pod=live_pods_by_id.get(str(p["pod_id"])),
                engines=engines,
                remote_run_dir=remote_run_dir,
                key_path=key_path,
                tail_lines=args.tail_lines,
                ssh_timeout=args.ssh_timeout,
            )
            for p in wave_pods
        ]
        for fut in futs:
            pod_reports.append(fut.result())
    pod_reports.sort(key=lambda r: int(r["pod_index"]))

    completed_by_engine: dict[str, int] = {eng: 0 for eng in engines}
    for pr in pod_reports:
        for eng, cnt in pr["completed_by_engine"].items():
            completed_by_engine[eng] = completed_by_engine.get(eng, 0) + int(cnt)
    total_completed = sum(completed_by_engine.values())
    total_jobs = int(state.get("total_jobs") or 0)
    pct_complete = round(100.0 * total_completed / total_jobs, 2) if total_jobs else 100.0

    all_finished = bool(pod_reports) and all(
        (
            isinstance(pr["pod_done"], dict)
            and pr["pod_done"].get("returncode") == 0
        )
        or (
            pr["ssh_ok"]
            and pr["active_worker_procs"] == 0
            and pr["shard_total_jobs"] > 0
            and pr["completed_jobs"] >= pr["shard_total_jobs"]
        )
        for pr in pod_reports
    )
    any_failed = any(
        (isinstance(pr["pod_done"], dict) and pr["pod_done"].get("returncode") != 0)
        or (
            pr["ssh_ok"]
            and pr["active_worker_procs"] == 0
            and pr["pod_done"] is None
            and pr["completed_jobs"] < pr["shard_total_jobs"]
        )
        for pr in pod_reports
    )

    summary = {
        "mode": "poll-wave",
        "wave_name": state.get("wave_name"),
        "polled_at_utc": _utc_now_iso(),
        "client_balance_usd": float(acct.get("clientBalance") or 0.0),
        "active_pods_total": len(live_pods_by_id),
        "completed_jobs": total_completed,
        "total_jobs": total_jobs,
        "pct_complete": pct_complete,
        "completed_by_engine": completed_by_engine,
        "total_jobs_by_engine": state.get("total_jobs_by_engine") or {},
        "all_pods_finished": all_finished,
        "any_pod_failed": any_failed,
        "est_wave_cost_usd": round(sum(float(pr["est_cost_usd"]) for pr in pod_reports), 4),
        "pods": pod_reports,
    }
    print(json.dumps(summary, indent=2))
    return 0


def _select_wave_pods(
    wave_pods: list[dict[str, Any]], pods_arg: str | None
) -> list[dict[str, Any]]:
    if not pods_arg:
        return list(wave_pods)
    tokens = {t.strip() for t in pods_arg.split(",") if t.strip()}
    selected = [
        p
        for p in wave_pods
        if str(p.get("pod_index")) in tokens or str(p.get("pod_id")) in tokens
    ]
    if not selected:
        raise ValueError(f"--pods {pods_arg!r} matched no pods in wave state.")
    return selected


def _pull_remote_subpath(
    host: str,
    port: int,
    key_path: Path,
    remote_base: str,
    tar_targets: list[str],
    local_dest: Path,
    *,
    timeout_s: float = 300.0,
) -> list[str]:
    """Pull one or more subpaths under `remote_base` via tar-over-SSH into `local_dest`."""
    local_dest.mkdir(parents=True, exist_ok=True)
    existing_checks = " ".join(
        f"[ -e {shlex.quote(t)} ] && ITEMS+=({shlex.quote(t)}) || true;" for t in tar_targets
    )
    remote_cmd = (
        f"cd {shlex.quote(remote_base)} && ITEMS=(); {existing_checks} "
        "if [ ${#ITEMS[@]} -eq 0 ]; then tar -czf - --files-from /dev/null; "
        "else tar -czf - \"${ITEMS[@]}\"; fi"
    )
    cmd = [*_ssh_base_args(host, port, key_path), f"bash -lc {shlex.quote(remote_cmd)}"]
    tar_path = local_dest / f"_wave_pull_{os.getpid()}_{time.time_ns()}.tar.gz"
    with tar_path.open("wb") as fh:
        proc = subprocess.run(cmd, stdout=fh, stderr=subprocess.PIPE, timeout=timeout_s)
    if proc.returncode != 0:
        tar_path.unlink(missing_ok=True)
        err = proc.stderr.decode("utf-8", errors="replace")[-1000:]
        raise RuntimeError(f"tar pull failed from {remote_base}: {err}")

    extracted: list[str] = []
    try:
        with tarfile.open(tar_path, "r:gz") as tf:
            extracted = tf.getnames()
            tf.extractall(local_dest, filter="data")
    finally:
        tar_path.unlink(missing_ok=True)
    return extracted


def run_pull_wave(args: argparse.Namespace) -> int:
    """Pull results/checkpoints/logs from wave pods, optionally score on pod 0, and terminate."""
    state_path = Path(args.wave_state)
    state = json.loads(state_path.read_text(encoding="utf-8"))
    out_dir = Path(args.out_dir) if args.out_dir else Path(state["local_out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    key_path = Path(args.ssh_key or state.get("ssh_key") or DEFAULT_SSH_KEY)
    remote_run_dir = str(state.get("remote_run_dir") or REMOTE_RUN_DIR)
    remote_repo_dir = str(state.get("remote_repo_dir") or REMOTE_REPO_DIR)
    remote_targets_dir = str(state.get("remote_targets_dir") or REMOTE_TARGETS_DIR)
    remote_venv_dir = str(state.get("remote_venv_dir") or REMOTE_VENV_DIR)
    engines = list(state.get("engines") or ["boltz2_xray", "boltz2_md"])
    targets = state.get("targets")

    selected_pods = _select_wave_pods(list(state.get("pods") or []), args.pods)
    acct_before = get_account_status()
    live_pods_by_id = {str(p["id"]): p for p in (acct_before.get("pods") or [])}

    def _endpoint_for(pod_rec: dict[str, Any]) -> tuple[str, int]:
        live = live_pods_by_id.get(str(pod_rec["pod_id"]))
        if live is not None:
            ep = _extract_ssh_endpoint(live)
            if ep is not None:
                return ep
        return str(pod_rec["host"]), int(pod_rec["port"])

    # Pick primary scoring pod (pod 0 if in selection and live, else first live selected pod).
    score_pod: dict[str, Any] | None = None
    if args.score_on_pod:
        for p in selected_pods:
            if str(p["pod_id"]) in live_pods_by_id:
                score_pod = p
                break
        if score_pod is None:
            raise RuntimeError(
                "--score-on-pod requested, but no selected wave pod is currently live."
            )

    pulled_pods: list[dict[str, Any]] = []
    failed_pulls: list[dict[str, Any]] = []
    terminated_pod_ids: list[str] = []
    score_pod_job_relpaths: set[str] = set()

    # 1. Pull results, checkpoints, and logs from every selected pod.
    for pod_rec in selected_pods:
        pod_idx = int(pod_rec["pod_index"])
        pid = str(pod_rec["pod_id"])
        host, port = _endpoint_for(pod_rec)
        if pid not in live_pods_by_id:
            failed_pulls.append(
                {"pod_index": pod_idx, "pod_id": pid, "error": "pod not live in GraphQL"}
            )
            continue

        try:
            if args.score_per_pod:
                eng_str = " ".join(shlex.quote(e) for e in engines)
                tgt_str = (
                    " --targets " + " ".join(shlex.quote(t) for t in targets) if targets else ""
                )
                per_pod_score_cmd = (
                    f"set -euo pipefail; source {remote_venv_dir}/bin/activate; "
                    f"python3 {remote_repo_dir}/scripts/run_cofold_screen.py "
                    f"--mode score "
                    f"--manifest {remote_run_dir}/tcr_design_manifest.json "
                    f"--candidates-csv {remote_run_dir}/designed_candidates.csv "
                    f"--out-dir {remote_run_dir} "
                    f"--targets-dir {remote_targets_dir} "
                    f"--evaluated-csv {remote_run_dir}/pod_{pod_idx}_evaluated_candidates.csv "
                    f"--all-conformer-csv {remote_run_dir}/pod_{pod_idx}_all_conformer_scores.csv "
                    f"--per-engine-json {remote_run_dir}/pod_{pod_idx}_per_engine_evaluated.json "
                    f"--engines {eng_str}{tgt_str}"
                )
                print(
                    f"[runpod_ctl] Running --score-per-pod on pod {pod_idx} ({pid})...",
                    file=sys.stderr,
                    flush=True,
                )
                ssh_exec_capture(host, port, key_path, per_pod_score_cmd, timeout_s=420.0)

            print(
                f"[runpod_ctl] Pulling results/checkpoints from pod {pod_idx} ({pid}) "
                f"-> {out_dir}...",
                file=sys.stderr,
                flush=True,
            )
            pull_items = ["results", "checkpoints"]
            if args.score_per_pod:
                pull_items.extend(
                    [
                        f"pod_{pod_idx}_evaluated_candidates.csv",
                        f"pod_{pod_idx}_all_conformer_scores.csv",
                        f"pod_{pod_idx}_per_engine_evaluated.json",
                    ]
                )
            extracted = _pull_remote_subpath(
                host,
                port,
                key_path,
                remote_run_dir,
                pull_items,
                out_dir,
                timeout_s=args.ssh_timeout,
            )
            if score_pod is not None and pid == str(score_pod["pod_id"]):
                for member in extracted:
                    parts = Path(member).parts
                    if len(parts) >= 3 and parts[0] == "results":
                        score_pod_job_relpaths.add(f"{parts[1]}/{parts[2]}")

            # Pull pod logs into isolated `logs/pod_<idx>/` directory.
            pod_log_dir = out_dir / "logs" / f"pod_{pod_idx}"
            log_targets = [f"wave_pod_{pod_idx}.log", "pod_done.json"] + [
                f"shard_{s}.log" for s in pod_rec.get("shard_indices", [])
            ]
            _pull_remote_subpath(
                host,
                port,
                key_path,
                remote_run_dir,
                log_targets,
                pod_log_dir,
                timeout_s=60.0,
            )
            pulled_pods.append(
                {
                    "pod_index": pod_idx,
                    "pod_id": pid,
                    "n_extracted_entries": len(extracted),
                }
            )
            pod_rec["status"] = "pulled"

            # Terminate non-scoring pods immediately once pulled so billing stops right away.
            is_scoring_pod = score_pod is not None and pid == str(score_pod["pod_id"])
            if args.terminate and not is_scoring_pod:
                terminate_pod(pid)
                terminated_pod_ids.append(pid)
                pod_rec["status"] = "terminated"
                print(
                    f"[runpod_ctl] Terminated pulled pod {pod_idx} ({pid}) immediately.",
                    file=sys.stderr,
                    flush=True,
                )
        except Exception as exc:
            failed_pulls.append({"pod_index": pod_idx, "pod_id": pid, "error": str(exc)})
            print(
                f"[runpod_ctl] ERROR pulling pod {pod_idx} ({pid}): {exc}",
                file=sys.stderr,
                flush=True,
            )

    # 2. Optionally run unified on-pod `--mode score` (and optional `--mode rank-export`) on pod 0.
    scoring_output: dict[str, Any] | None = None
    if args.score_on_pod and score_pod is not None:
        sp_idx = int(score_pod["pod_index"])
        sp_id = str(score_pod["pod_id"])
        sp_host, sp_port = _endpoint_for(score_pod)
        try:
            if len(selected_pods) > 1:
                with tempfile.TemporaryDirectory(prefix="runpod_score_gather_") as tmp_s:
                    gather_tar, n_gather_files = _build_scoring_results_tarball(
                        out_dir / "results",
                        Path(tmp_s) / "gathered_results.tar.gz",
                        exclude_job_relpaths=score_pod_job_relpaths,
                    )
                    if n_gather_files > 0:
                        print(
                            f"[runpod_ctl] Syncing {n_gather_files} gathered scoring files "
                            f"to pod {sp_idx} ({sp_id})...",
                            file=sys.stderr,
                            flush=True,
                        )
                        ssh_push_tar_file(
                            sp_host,
                            sp_port,
                            key_path,
                            gather_tar,
                            f"{remote_run_dir}/results",
                            skip_old_files=True,
                            timeout_s=args.ssh_timeout,
                        )

            eng_str = " ".join(shlex.quote(e) for e in engines)
            tgt_str = " --targets " + " ".join(shlex.quote(t) for t in targets) if targets else ""
            score_cmd = (
                f"set -euo pipefail; source {remote_venv_dir}/bin/activate; "
                f"python3 {remote_repo_dir}/scripts/run_cofold_screen.py "
                f"--mode score "
                f"--manifest {remote_run_dir}/tcr_design_manifest.json "
                f"--candidates-csv {remote_run_dir}/designed_candidates.csv "
                f"--out-dir {remote_run_dir} "
                f"--targets-dir {remote_targets_dir} "
                f"--engines {eng_str}{tgt_str}"
            )
            print(
                f"[runpod_ctl] Running unified --mode score inside .venv "
                f"on pod {sp_idx} ({sp_id})...",
                file=sys.stderr,
                flush=True,
            )
            score_proc = ssh_exec_capture(sp_host, sp_port, key_path, score_cmd, timeout_s=480.0)
            scoring_output = json.loads(score_proc.stdout.strip())

            pull_score_files = [
                "evaluated_candidates.csv",
                "all_conformer_scores.csv",
                "per_engine_evaluated.json",
            ]
            if args.rank_export_on_pod:
                rank_cmd = (
                    f"set -euo pipefail; source {remote_venv_dir}/bin/activate; "
                    f"python3 {remote_repo_dir}/scripts/run_cofold_screen.py "
                    f"--mode rank-export "
                    f"--manifest {remote_run_dir}/tcr_design_manifest.json "
                    f"--out-dir {remote_run_dir} "
                    f"--submission-out {remote_run_dir}/pross-tfold.csv{tgt_str}"
                )
                ssh_exec_capture(sp_host, sp_port, key_path, rank_cmd, timeout_s=180.0)
                pull_score_files.append("pross-tfold.csv")

            _pull_remote_subpath(
                sp_host,
                sp_port,
                key_path,
                remote_run_dir,
                pull_score_files,
                out_dir,
                timeout_s=120.0,
            )
            print(
                f"[runpod_ctl] Pulled scored artifacts -> {out_dir}",
                file=sys.stderr,
                flush=True,
            )
        finally:
            if args.terminate or args.force_terminate:
                try:
                    terminate_pod(sp_id)
                    if sp_id not in terminated_pod_ids:
                        terminated_pod_ids.append(sp_id)
                    score_pod["status"] = "terminated"
                    print(
                        f"[runpod_ctl] Terminated scoring pod {sp_idx} ({sp_id}).",
                        file=sys.stderr,
                        flush=True,
                    )
                except Exception as exc:
                    print(
                        f"[runpod_ctl] WARNING: failed terminating scoring pod {sp_id}: {exc}",
                        file=sys.stderr,
                        flush=True,
                    )

    # 3. Terminate any remaining pods if requested (--force-terminate even on failed pull).
    if args.terminate or args.force_terminate:
        failed_ids = {f["pod_id"] for f in failed_pulls}
        for pod_rec in selected_pods:
            pid = str(pod_rec["pod_id"])
            if pid in terminated_pod_ids:
                continue
            if pid in failed_ids and not args.force_terminate:
                continue
            if pid in live_pods_by_id:
                try:
                    terminate_pod(pid)
                    terminated_pod_ids.append(pid)
                    pod_rec["status"] = "terminated"
                except Exception as exc:
                    print(
                        f"[runpod_ctl] WARNING: failed terminating pod {pid}: {exc}",
                        file=sys.stderr,
                        flush=True,
                    )

    if terminated_pod_ids:
        time.sleep(3.0)
    acct_after = get_account_status()
    active_after = acct_after.get("pods") or []
    selected_ids = {str(p["pod_id"]) for p in selected_pods}
    remaining_wave_pods = [str(p["id"]) for p in active_after if str(p["id"]) in selected_ids]

    state["last_pulled_at_utc"] = _utc_now_iso()
    _write_json_atomic(state_path, state)

    local_ckpts = sum(
        len(list((out_dir / "checkpoints" / eng).glob("*.done.json")))
        for eng in engines
        if (out_dir / "checkpoints" / eng).is_dir()
    )
    summary = {
        "mode": "pull-wave",
        "wave_name": state.get("wave_name"),
        "local_out_dir": str(out_dir),
        "pulled_pods": pulled_pods,
        "failed_pulls": failed_pulls,
        "local_checkpoints_total": local_ckpts,
        "planned_jobs_total": int(state.get("total_jobs") or 0),
        "scoring_output": scoring_output,
        "terminated_pod_ids": terminated_pod_ids,
        "active_pods_after": len(active_after),
        "remaining_wave_pods": remaining_wave_pods,
        "verified_zero_active_pods": len(active_after) == 0,
        "balance_after_usd": float(acct_after.get("clientBalance") or 0.0),
    }
    print(json.dumps(summary, indent=2))
    if failed_pulls:
        return 1
    if (args.terminate or args.force_terminate) and remaining_wave_pods:
        return 1
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="RunPod GraphQL + SSH workflow controller.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("status", help="Show RunPod balance, active pods, and network volumes.")

    p_term = sub.add_parser("terminate", help="Terminate a specific pod by ID.")
    p_term.add_argument("--pod-id", required=True)

    sub.add_parser("terminate-all", help="Terminate all active pods on this RunPod account.")

    p_smoke = sub.add_parser(
        "smoke-yls",
        help="Boot a cheap GPU pod, predict N YLS pMHC structures via Boltz-2, pull & terminate.",
    )
    p_smoke.add_argument(
        "--gpu",
        default=",".join(DEFAULT_GPU_FALLBACKS),
        help="Comma-separated GPU preference order.",
    )
    p_smoke.add_argument("--cloud", default="AUTO", choices=("AUTO", "COMMUNITY", "SECURE"))
    p_smoke.add_argument("--name", default="matchmakers-yls-smoke")
    p_smoke.add_argument("--image", default=DEFAULT_IMAGE)
    p_smoke.add_argument("--volume-id", default="")
    p_smoke.add_argument("--num-samples", type=int, default=10)
    p_smoke.add_argument("--out-dir", default="experiments/runpod_smoke_yls")
    p_smoke.add_argument("--ssh-key", default=str(DEFAULT_SSH_KEY))

    p_dep = sub.add_parser(
        "deploy-wave",
        help=(
            "Deploy N pods, push repo/targets/inputs, bootstrap Boltz-2, and launch detached "
            "sharded co-folding via nohup (auto-cleans all pods on any setup error)."
        ),
    )
    p_dep.add_argument("--wave-name", default=None, help="Short identifier for this wave.")
    p_dep.add_argument(
        "--candidates-csv",
        required=True,
        help="Path to designed_candidates.csv.",
    )
    p_dep.add_argument(
        "--out-dir",
        required=True,
        help="Local run directory (stores wave_state.json, prepared inputs, and pulled results).",
    )
    p_dep.add_argument(
        "--wave-state",
        default=None,
        help="Optional override path for wave_state.json (defaults to <out-dir>/wave_state.json).",
    )
    p_dep.add_argument("--manifest", default="configs/tcr_design_manifest.json")
    p_dep.add_argument("--targets-dir", default="experiments/tcr_design/targets")
    p_dep.add_argument("--msa-dir", default=None, help="Optional local cached MSA directory.")
    p_dep.add_argument(
        "--prepared-dir",
        default=None,
        help=(
            "Optional directory already containing cofold_jobs.json and inputs/ "
            "(defaults to --out-dir)."
        ),
    )
    p_dep.add_argument(
        "--force-prepare",
        action="store_true",
        help="Re-run prepare_cofold_jobs even if cofold_jobs.json already exists.",
    )
    p_dep.add_argument(
        "--engines",
        nargs="+",
        choices=list(SUPPORTED_ENGINES),
        default=["boltz2_xray", "boltz2_md"],
        help="Co-folding engines to run in this wave.",
    )
    p_dep.add_argument("--targets", nargs="+", default=None, help="Optional target filter.")
    p_dep.add_argument("--max-candidates-per-target", type=int, default=None)
    p_dep.add_argument("--no-decoys", action="store_true")
    p_dep.add_argument("--groove-only", action="store_true")
    p_dep.add_argument("--use-msa-server", action="store_true")
    p_dep.add_argument("--template-matrix", action="store_true")
    p_dep.add_argument("--template-top-k", type=int, default=20)
    p_dep.add_argument(
        "--boltz-chunk-size",
        type=int,
        default=30,
        help="Pending Boltz-2 YAMLs per `boltz predict <chunk_dir>` call.",
    )
    p_dep.add_argument("--seed", type=int, default=101)
    p_dep.add_argument("--diffusion-samples", type=int, default=1)
    p_dep.add_argument("--recycling-steps", type=int, default=3)
    p_dep.add_argument("--sampling-steps", type=int, default=200)
    p_dep.add_argument("--num-pods", type=int, default=1, help="Number of pods to deploy.")
    p_dep.add_argument("--gpu-count", type=int, default=1, help="GPUs per pod.")
    p_dep.add_argument(
        "--gpu",
        default=",".join(DEFAULT_GPU_FALLBACKS),
        help="Comma-separated GPU preference order.",
    )
    p_dep.add_argument("--cloud", default="AUTO", choices=("AUTO", "COMMUNITY", "SECURE"))
    p_dep.add_argument("--image", default=DEFAULT_IMAGE)
    p_dep.add_argument("--container-disk-gb", type=int, default=50)
    p_dep.add_argument("--volume-gb", type=int, default=50)
    p_dep.add_argument("--min-vcpu", type=int, default=4)
    p_dep.add_argument("--min-mem-gb", type=int, default=16)
    p_dep.add_argument("--volume-id", default="")
    p_dep.add_argument("--ssh-key", default=str(DEFAULT_SSH_KEY))
    p_dep.add_argument(
        "--ssh-timeout",
        type=float,
        default=180.0,
        help="Seconds to wait for pod SSH readiness before replacing a flaky pod.",
    )
    p_dep.add_argument(
        "--runtime-null-timeout",
        type=float,
        default=120.0,
        help="Fail fast if a pod stays runtime=null for this many seconds.",
    )
    p_dep.add_argument(
        "--bootstrap-timeout",
        type=float,
        default=600.0,
        help="Seconds allowed for on-pod Boltz-2 stack bootstrap via uv/pip.",
    )
    p_dep.add_argument(
        "--pod-retries",
        type=int,
        default=2,
        help="Per-slot replacement retries when an individual pod fails SSH/bootstrap.",
    )
    p_dep.add_argument("--skip-bootstrap", action="store_true")
    p_dep.add_argument(
        "--detached-bootstrap",
        action="store_true",
        help=(
            "Run Boltz-2 stack bootstrap inside detached nohup launcher "
            "instead of blocking deploy-wave."
        ),
    )
    p_dep.add_argument(
        "--dry-run",
        action="store_true",
        help="Prepare/load jobs and print shard/pod plan without calling RunPod API.",
    )

    p_poll = sub.add_parser(
        "poll-wave",
        help="Poll GraphQL status, balance, checkpoint progress, nvidia-smi, and log tails.",
    )
    p_poll.add_argument("--wave-state", required=True, help="Path to wave_state.json.")
    p_poll.add_argument("--tail-lines", type=int, default=8, help="Log tail lines per shard.")
    p_poll.add_argument("--ssh-timeout", type=float, default=20.0)
    p_poll.add_argument("--ssh-key", default=None)

    p_pull = sub.add_parser(
        "pull-wave",
        help=(
            "Pull results/checkpoints/logs from wave pods, optionally score on-pod, and terminate."
        ),
    )
    p_pull.add_argument("--wave-state", required=True, help="Path to wave_state.json.")
    p_pull.add_argument("--out-dir", default=None, help="Override local output directory.")
    p_pull.add_argument(
        "--pods",
        default=None,
        help="Optional comma-separated pod indices or pod IDs (default: all wave pods).",
    )
    p_pull.add_argument(
        "--score-on-pod",
        action="store_true",
        help=(
            "Gather results onto pod 0 and run `--mode score` inside `/workspace/.venv` "
            "before pulling CSV/JSON."
        ),
    )
    p_pull.add_argument(
        "--score-per-pod",
        action="store_true",
        help="Run `--mode score` independently on each pod before pulling.",
    )
    p_pull.add_argument(
        "--rank-export-on-pod",
        action="store_true",
        help="Also run `--mode rank-export` on pod 0 after `--score-on-pod`.",
    )
    p_pull.add_argument(
        "--terminate",
        action="store_true",
        help="Terminate pulled/scored wave pods cleanly and verify active_pods == 0.",
    )
    p_pull.add_argument(
        "--force-terminate",
        action="store_true",
        help="Terminate selected wave pods even if a pull failed.",
    )
    p_pull.add_argument("--ssh-timeout", type=float, default=300.0)
    p_pull.add_argument("--ssh-key", default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.cmd == "status":
        print(json.dumps(get_account_status(), indent=2))
        return 0
    if args.cmd == "terminate":
        terminate_pod(args.pod_id)
        print(f"Terminated pod {args.pod_id}")
        return 0
    if args.cmd == "terminate-all":
        pods = get_account_status().get("pods") or []
        for p in pods:
            terminate_pod(p["id"])
            print(f"Terminated pod {p['id']}")
        if not pods:
            print("No active pods to terminate.")
        return 0
    if args.cmd == "smoke-yls":
        return run_smoke_yls(args)
    if args.cmd == "deploy-wave":
        return run_deploy_wave(args)
    if args.cmd == "poll-wave":
        return run_poll_wave(args)
    if args.cmd == "pull-wave":
        return run_pull_wave(args)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
