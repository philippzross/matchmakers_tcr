"""End-to-end tests for the matchmakers-tcr CLI."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from matchmakers_tcr.cli import main


def test_cli_info(capsys) -> None:
    rc = main(["info"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "YLSGLNYLV" in out
    assert "AIDAALTFV" in out
    assert "TRAV: 45" in out
    assert "TRAJ33, TRAJ38, TRAJ55" in out


def test_cli_assemble_and_validate_roundtrip(tmp_path: Path, capsys) -> None:
    cand_csv = tmp_path / "candidates.csv"
    with cand_csv.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            ["V_alpha", "V_beta", "CDR3_alpha", "CDR3_beta", "J_alpha", "J_beta", "Epitope"]
        )
        writer.writerow(
            ["TRAV21", "TRBV12-3", "CAVRSSNDYKLSF", "CASSPSGWEQYF", "TRAJ20", "TRBJ2-7", "1"]
        )
        writer.writerow(
            [
                "TRAV1-2",
                "TRBV6-5",
                "CAVRDSNYQLIW",
                "CASSLGQAYEQYF",
                "TRAJ33",
                "TRBJ2-7",
                "AIDAALTFV",
            ]
        )

    out_csv = tmp_path / "submission.csv"
    rc = main(["assemble", str(cand_csv), "-o", str(out_csv), "--team", "demo-team", "--auto-rank"])
    assert rc == 0
    assert out_csv.exists()
    capsys.readouterr()

    rc_val = main(["validate", str(out_csv), "--team", "demo-team", "--json"])
    assert rc_val == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["is_valid"] is True
    assert payload["summary"]["total_rows"] == 2
    assert payload["summary"]["designs_per_epitope"] == {"YLSGLNYLV": 1, "AIDAALTFV": 1}
