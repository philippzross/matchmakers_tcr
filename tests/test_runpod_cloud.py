"""Focused unit tests for `matchmakers_tcr.cloud` and `scripts/runpod_ctl.py`."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from matchmakers_tcr.cloud import (
    DEFAULT_GPU_FALLBACKS,
    GPU_CANDIDATES,
    GRAPHQL_URL,
    RUNPOD_GRAPHQL_URL,
    CloudHooks,
    _build_pod_bootstrap_cmd,
    _compute_wave_shard_plan,
    _get_api_key,
    _select_wave_pods,
    run_deploy_wave,
    ssh_push_tar_file,
    wait_for_pod_ssh,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPO_ROOT / "scripts" / "runpod_ctl.py"
MANIFEST_PATH = REPO_ROOT / "configs" / "tcr_design_manifest.json"


def test_constants_and_api_key_dotenv_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert GRAPHQL_URL == RUNPOD_GRAPHQL_URL
    assert GPU_CANDIDATES == DEFAULT_GPU_FALLBACKS

    monkeypatch.delenv("RUNPOD_API_KEY", raising=False)
    env_file = tmp_path / ".env"
    env_file.write_text('export RUNPOD_API_KEY="rp_dummy_value_123"\n', encoding="utf-8")
    assert _get_api_key(env_path=env_file) == "rp_dummy_value_123"

    monkeypatch.setenv("RUNPOD_API_KEY", "rp_env_override")
    assert _get_api_key(env_path=env_file) == "rp_env_override"

    monkeypatch.delenv("RUNPOD_API_KEY", raising=False)
    missing_env = tmp_path / "missing.env"
    with pytest.raises(RuntimeError, match="RUNPOD_API_KEY"):
        _get_api_key(env_path=missing_env)


def test_ssh_push_tar_file_uses_secure_fuse_flags(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tar_path = tmp_path / "payload.tar.gz"
    tar_path.write_bytes(b"fake-tar-bytes")
    captured: list[list[str]] = []

    def _fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[bytes]:
        captured.append(cmd)
        return subprocess.CompletedProcess(cmd, returncode=0, stdout=b"", stderr=b"")

    monkeypatch.setattr("matchmakers_tcr.cloud.ssh_transport.subprocess.run", _fake_run)
    ssh_push_tar_file(
        "1.2.3.4",
        22222,
        tmp_path / "id_runpod",
        tar_path,
        "/workspace/run",
        skip_old_files=True,
    )
    assert len(captured) == 1
    remote_cmd = captured[0][-1]
    assert "--no-same-owner" in remote_cmd
    assert "--no-same-permissions" in remote_cmd
    assert "--skip-old-files" in remote_cmd
    assert "/workspace/run" in remote_cmd


def test_wait_for_pod_ssh_fails_fast_on_runtime_null(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = iter([0.0, 60.0, 125.0, 125.0])
    monkeypatch.setattr("matchmakers_tcr.cloud.ssh_transport.time.monotonic", lambda: next(clock))
    monkeypatch.setattr("matchmakers_tcr.cloud.ssh_transport.time.sleep", lambda _s: None)
    with pytest.raises(TimeoutError, match="runtime=null"):
        wait_for_pod_ssh(
            "pod-stuck",
            tmp_path / "id_runpod",
            timeout_s=300.0,
            runtime_null_timeout_s=120.0,
            get_pod_fn=lambda _pid: {"id": "pod-stuck", "runtime": None},
        )


def test_bootstrap_cmd_supports_boltz_and_protenix_stacks() -> None:
    boltz_cmd = _build_pod_bootstrap_cmd()
    assert "uv pip install" in boltz_cmd
    assert "assert torch.cuda.is_available()" in boltz_cmd
    assert "'boltz==2.2.1'" in boltz_cmd
    assert "'protenix'" not in boltz_cmd

    both_cmd = _build_pod_bootstrap_cmd(install_protenix=True)
    assert "uv pip install" in both_cmd
    assert "assert torch.cuda.is_available()" in both_cmd
    assert "'boltz==2.2.1'" in both_cmd
    assert "'protenix'" in both_cmd
    assert "'gemmi'" in both_cmd
    assert "'numpy'" in both_cmd
    assert "'pyyaml'" in both_cmd

    protenix_only_cmd = _build_pod_bootstrap_cmd(engines=["protenix_xray"])
    assert "uv pip install" in protenix_only_cmd
    assert "assert torch.cuda.is_available()" in protenix_only_cmd
    assert "'protenix'" in protenix_only_cmd
    assert "'boltz==2.2.1'" not in protenix_only_cmd
    assert "'gemmi'" in protenix_only_cmd
    assert "'numpy'" in protenix_only_cmd
    assert "'pyyaml'" in protenix_only_cmd

    mixed_cmd = _build_pod_bootstrap_cmd(engines=["boltz2_xray", "protenix_xray"])
    assert "'boltz==2.2.1'" in mixed_cmd
    assert "'protenix'" in mixed_cmd


def test_wave_shard_plan_and_select_wave_pods_edge_cases() -> None:
    jobs = [{"job_id": f"j{i}", "engine": "boltz2_xray"} for i in range(5)]
    plan = _compute_wave_shard_plan(jobs, num_pods=3, gpu_count=2)
    assert len(plan) == 3
    assert [p["shard_total_jobs"] for p in plan] == [2, 2, 1]
    assert sum(p["shard_total_jobs"] for p in plan) == 5
    # One GPU shard on pod 2 gets 0 jobs cleanly
    assert plan[2]["shard_job_counts"] == {"4": 1, "5": 0}

    with pytest.raises(ValueError, match=">= 1"):
        _compute_wave_shard_plan(jobs, num_pods=0, gpu_count=1)
    with pytest.raises(ValueError, match=">= 1"):
        _compute_wave_shard_plan(jobs, num_pods=1, gpu_count=0)

    wave_pods = [
        {"pod_index": 0, "pod_id": "pod-a"},
        {"pod_index": 1, "pod_id": "pod-b"},
    ]
    assert _select_wave_pods(wave_pods, "") == wave_pods
    assert [p["pod_id"] for p in _select_wave_pods(wave_pods, "1")] == ["pod-b"]
    assert [p["pod_id"] for p in _select_wave_pods(wave_pods, " pod-a , ")] == ["pod-a"]
    with pytest.raises(ValueError, match="matched no pods"):
        _select_wave_pods(wave_pods, "99")


def _make_deploy_args(tmp_path: Path, **overrides: Any) -> SimpleNamespace:
    out_dir = tmp_path / "wave_out"
    out_dir.mkdir(exist_ok=True)
    targets_dir = tmp_path / "targets"
    targets_dir.mkdir(exist_ok=True)
    cands_csv = tmp_path / "cands.csv"
    cands_csv.write_text("candidate_id\n", encoding="utf-8")
    (out_dir / "cofold_jobs.json").write_text(
        json.dumps(
            [
                {"job_id": "j0", "engine": "boltz2_xray"},
                {"job_id": "j1", "engine": "boltz2_xray"},
            ]
        ),
        encoding="utf-8",
    )
    base: dict[str, Any] = {
        "wave_name": "retry-test",
        "candidates_csv": str(cands_csv),
        "out_dir": str(out_dir),
        "wave_state": None,
        "manifest": str(MANIFEST_PATH),
        "targets_dir": str(targets_dir),
        "msa_dir": None,
        "prepared_dir": None,
        "force_prepare": False,
        "engines": ["boltz2_xray"],
        "targets": None,
        "max_candidates_per_target": None,
        "no_decoys": True,
        "groove_only": False,
        "use_msa_server": False,
        "template_matrix": False,
        "template_top_k": 20,
        "boltz_chunk_size": 30,
        "seed": 101,
        "diffusion_samples": 1,
        "recycling_steps": 3,
        "sampling_steps": 200,
        "num_pods": 1,
        "gpu_count": 1,
        "gpu": "NVIDIA GeForce RTX 4090,NVIDIA A40",
        "cloud": "AUTO",
        "image": "runpod/pytorch:test",
        "container_disk_gb": 40,
        "volume_gb": 25,
        "min_vcpu": 4,
        "min_mem_gb": 16,
        "volume_id": "",
        "ssh_key": str(tmp_path / "id_runpod"),
        "ssh_timeout": 10.0,
        "runtime_null_timeout": 5.0,
        "bootstrap_timeout": 30.0,
        "pod_retries": 1,
        "skip_bootstrap": True,
        "detached_bootstrap": False,
        "dry_run": False,
    }
    base.update(overrides)
    return SimpleNamespace(**base)


def test_run_deploy_wave_rotates_community_to_secure_on_retry(tmp_path: Path) -> None:
    deploy_calls: list[dict[str, Any]] = []
    terminated: list[str] = []
    ssh_attempts = 0

    def _deploy(**kwargs: Any) -> dict[str, Any]:
        deploy_calls.append(kwargs)
        idx = len(deploy_calls)
        return {
            "id": f"pod-{idx}",
            "costPerHr": 0.35 if idx == 1 else 0.59,
            "_selected_cloud": "COMMUNITY" if idx == 1 else "SECURE",
            "_selected_gpu": kwargs["gpu_types"][0],
        }

    def _wait_ssh(pid: str, key_path: Path, **_kw: Any) -> tuple[str, int, dict[str, Any]]:
        nonlocal ssh_attempts
        ssh_attempts += 1
        if pid == "pod-1":
            raise TimeoutError("Pod pod-1 stuck with runtime=null after 120s.")
        return "10.0.0.2", 22002, {"id": pid}

    def _exec_capture(*_a: Any, **_kw: Any) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess([], returncode=0, stdout="LAUNCHED_PID=123\n", stderr="")

    hooks = CloudHooks(
        ensure_ssh_key=lambda p: (Path(p), "ssh-ed25519 AAAA"),
        get_account_status=lambda: {"clientBalance": 25.0, "pods": []},
        deploy_pod=_deploy,
        terminate_pod=lambda pid: terminated.append(pid),
        wait_for_pod_ssh=_wait_ssh,
        ssh_exec_capture=_exec_capture,
        ssh_push_tar_file=lambda *_a, **_kw: None,
        ssh_push_text=lambda *_a, **_kw: None,
        build_repo_tarball=lambda p: p.write_bytes(b"") or p,
    )
    args = _make_deploy_args(tmp_path, pod_retries=1)
    rc = run_deploy_wave(args, hooks=hooks)
    assert rc == 0
    assert len(deploy_calls) == 2
    assert deploy_calls[0]["cloud_type"] == "AUTO"
    assert deploy_calls[1]["cloud_type"] == "SECURE"
    # Failed GPU rotated to the end
    assert deploy_calls[1]["gpu_types"] == ("NVIDIA A40", "NVIDIA GeForce RTX 4090")
    assert terminated == ["pod-1"]
    assert ssh_attempts == 2

    state = json.loads((Path(args.out_dir) / "wave_state.json").read_text(encoding="utf-8"))
    assert state["pods"][0]["pod_id"] == "pod-2"
    assert state["pods"][0]["cloud"] == "SECURE"


def test_run_deploy_wave_cleans_up_healthy_peers_on_partial_failure(tmp_path: Path) -> None:
    deployed: list[str] = []
    terminated: list[str] = []

    def _deploy(**kwargs: Any) -> dict[str, Any]:
        pid = f"pod-{len(deployed) + 1}"
        deployed.append(pid)
        return {
            "id": pid,
            "costPerHr": 0.4,
            "_selected_cloud": "SECURE",
            "_selected_gpu": "NVIDIA A40",
        }

    def _wait_ssh(pid: str, key_path: Path, **_kw: Any) -> tuple[str, int, dict[str, Any]]:
        if pid == "pod-2":
            raise TimeoutError("pod-2 unreachable")
        return "10.0.0.1", 22001, {"id": pid}

    def _exec_capture(*_a: Any, **_kw: Any) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess([], returncode=0, stdout="LAUNCHED_PID=999\n", stderr="")

    hooks = CloudHooks(
        ensure_ssh_key=lambda p: (Path(p), "ssh-ed25519 AAAA"),
        get_account_status=lambda: {"clientBalance": 25.0, "pods": []},
        deploy_pod=_deploy,
        terminate_pod=lambda pid: terminated.append(pid),
        wait_for_pod_ssh=_wait_ssh,
        ssh_exec_capture=_exec_capture,
        ssh_push_tar_file=lambda *_a, **_kw: None,
        ssh_push_text=lambda *_a, **_kw: None,
        build_repo_tarball=lambda p: p.write_bytes(b"") or p,
    )
    args = _make_deploy_args(tmp_path, num_pods=2, pod_retries=0)
    with pytest.raises(RuntimeError, match="pod-2 unreachable"):
        run_deploy_wave(args, hooks=hooks)
    assert set(terminated) == {"pod-1", "pod-2"}


@pytest.mark.parametrize(
    "argv",
    [
        ["--help"],
        ["status", "--help"],
        ["smoke-yls", "--help"],
        ["deploy-wave", "--help"],
        ["poll-wave", "--help"],
        ["pull-wave", "--help"],
        ["terminate", "--help"],
        ["terminate-all", "--help"],
    ],
)
def test_runpod_ctl_cli_help_exits_zero(argv: list[str]) -> None:
    proc = subprocess.run(
        [sys.executable, str(SCRIPT_PATH), *argv],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "usage:" in proc.stdout.lower()
