#!/usr/bin/env python3
"""Stdlib-only RunPod GraphQL + SSH controller for MATCHMAKERS TCR workflows.

Provides Modal-like lifecycle automation (boot -> sync/exec -> pull -> auto-terminate)
using `RUNPOD_API_KEY` via `Authorization: Bearer` over `https://api.runpod.io/graphql`
and direct TCP SSH/tar streaming with `~/.ssh/id_runpod`.

Examples:
    python3 scripts/runpod_ctl.py status
    python3 scripts/runpod_ctl.py smoke-yls --out-dir experiments/runpod_smoke_yls
    python3 scripts/runpod_ctl.py terminate-all
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
import tarfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from matchmakers_tcr.pipelines.schemas import load_design_manifest  # noqa: E402

RUNPOD_GRAPHQL_URL = "https://api.runpod.io/graphql"
DEFAULT_IMAGE = "runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04"
DEFAULT_SSH_KEY = Path.home() / ".ssh" / "id_runpod"
DEFAULT_GPU_FALLBACKS = (
    "NVIDIA GeForce RTX 4090",
    "NVIDIA A40",
    "NVIDIA RTX A6000",
    "NVIDIA L40S",
)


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
    timeout_s: float = 300.0,
) -> tuple[str, int, dict[str, Any]]:
    """Poll until the pod exposes public TCP port 22 and accepts an SSH command."""
    deadline = time.monotonic() + timeout_s
    last_endpoint: tuple[str, int] | None = None
    probe_cmd = (
        "echo READY && nvidia-smi --query-gpu=name,memory.total --format=csv,noheader"
    )
    while time.monotonic() < deadline:
        pod = get_pod(pod_id)
        if pod is None:
            raise RuntimeError(f"Pod {pod_id} disappeared while waiting for startup.")
        endpoint = _extract_ssh_endpoint(pod)
        if endpoint is not None:
            host, port = endpoint
            if endpoint != last_endpoint:
                print(
                    f"[runpod_ctl] Pod {pod_id} exposed TCP SSH at root@{host}:{port} "
                    f"(cost=${pod.get('costPerHr')}/hr); testing SSH...",
                    flush=True,
                )
                last_endpoint = endpoint
            probe = subprocess.run(
                [*_ssh_base_args(host, port, key_path), probe_cmd],
                capture_output=True,
                text=True,
                timeout=25,
            )
            if probe.returncode == 0 and "READY" in probe.stdout:
                gpu_line = probe.stdout.strip().splitlines()[-1]
                print(f"[runpod_ctl] SSH ready! GPU: {gpu_line}", flush=True)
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


def main(argv: list[str] | None = None) -> int:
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

    args = parser.parse_args(argv)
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
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
