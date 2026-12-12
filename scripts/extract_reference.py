#!/usr/bin/env python3
"""Extract competition reference tables from the official Excel workbook.

Uses only the Python standard library so reference extraction is reproducible
without extra dependencies.
"""

from __future__ import annotations

import csv
import json
import zipfile
from pathlib import Path
from xml.etree import ElementTree as ET

NS = {
    "main": "http://schemas.openxmlformats.org/spreadsheetml/2006/main",
    "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships",
}
T_TAG = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}t"
REL_ID_ATTR = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_XLSX = REPO_ROOT / "data" / "raw" / "MATCHMAKERS_TCR_Competition_Reference_.xlsx"
DEFAULT_OUT_DIR = REPO_ROOT / "data" / "reference"

# Competition targets released in the kickoff email (Dec 2, 2026)
TARGETS_METADATA = {
    "competition": "MATCHMAKERS TCR Design Challenge",
    "website": "https://tcrmatchmakers.org/tcr-design-challenge/",
    "scaffold_reference": {
        "platform": "TCRAFT",
        "citation": "Gaglione et al., Immunity 2026, 59(2):477-493.e9",
        "doi": "10.1016/j.immuni.2026.01.001",
    },
    "constraints": {
        "cdr3_min_length": 10,
        "cdr3_max_length": 18,
        "max_designs_per_target": 200,
        "guaranteed_tested_per_target": 100,
        "team_name_pattern": "^[a-z0-9-]+$",
        "sample_id_format": "{team}_{epitope_number}_{rank}",
    },
    "timeline": {
        "kickoff_utc": "2026-12-02",
        "submission_deadline_pst": "2026-12-22T10:00:00-08:00",
    },
    "targets": [
        {
            "epitope_number": 1,
            "peptide": "YLSGLNYLV",
            "hla_allele": "HLA-A*02:01",
        },
        {
            "epitope_number": 2,
            "peptide": "AIDAALTFV",
            "hla_allele": "HLA-A*02:01",
        },
    ],
}


def _col_index(cell_ref: str) -> int:
    """Convert an Excel cell reference like 'AB12' to a 0-based column index."""
    col = 0
    for ch in cell_ref:
        if ch.isalpha():
            col = col * 26 + (ord(ch.upper()) - ord("A") + 1)
        else:
            break
    return col - 1


def read_xlsx_sheets(xlsx_path: Path) -> dict[str, list[list[str]]]:
    """Read all worksheets from an .xlsx archive as lists of row strings."""
    with zipfile.ZipFile(xlsx_path) as zf:
        shared_strings: list[str] = []
        if "xl/sharedStrings.xml" in zf.namelist():
            sst_root = ET.fromstring(zf.read("xl/sharedStrings.xml"))
            for si in sst_root.findall("main:si", NS):
                shared_strings.append("".join(t.text or "" for t in si.iter(T_TAG)))

        wb_root = ET.fromstring(zf.read("xl/workbook.xml"))
        rels_root = ET.fromstring(zf.read("xl/_rels/workbook.xml.rels"))
        rel_map = {rel.attrib["Id"]: rel.attrib["Target"] for rel in rels_root}

        sheets: dict[str, list[list[str]]] = {}
        for sheet_el in wb_root.findall(".//main:sheet", NS):
            name = sheet_el.attrib["name"]
            target = rel_map[sheet_el.attrib[REL_ID_ATTR]]
            if not target.startswith("xl/"):
                target = "xl/" + target.lstrip("/")
            ws_root = ET.fromstring(zf.read(target))

            rows: list[list[str]] = []
            for row_el in ws_root.findall(".//main:sheetData/main:row", NS):
                cells: dict[int, str] = {}
                for cell_el in row_el.findall("main:c", NS):
                    idx = _col_index(cell_el.attrib.get("r", "A1"))
                    cell_type = cell_el.attrib.get("t", "")
                    val_el = cell_el.find("main:v", NS)
                    if cell_type == "s" and val_el is not None and val_el.text is not None:
                        val = shared_strings[int(val_el.text)]
                    elif cell_type == "inlineStr":
                        is_el = cell_el.find("main:is", NS)
                        val = (
                            "".join(t.text or "" for t in is_el.iter(T_TAG))
                            if is_el is not None
                            else ""
                        )
                    elif val_el is not None and val_el.text is not None:
                        val = val_el.text
                    else:
                        val = ""
                    if val != "":
                        cells[idx] = val
                if cells:
                    width = max(cells) + 1
                    rows.append([cells.get(i, "") for i in range(width)])
            sheets[name] = rows
        return sheets


def write_csv(path: Path, header: list[str], rows: list[list[str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def extract_reference(xlsx_path: Path = DEFAULT_XLSX, out_dir: Path = DEFAULT_OUT_DIR) -> None:
    """Extract clean CSV/JSON/TXT reference artifacts from the competition workbook."""
    sheets = read_xlsx_sheets(xlsx_path)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Verbatim ReadMe text
    readme_lines = ["\t".join(r).strip() for r in sheets["ReadMe"]]
    (out_dir / "competition_readme.txt").write_text(
        "\n".join(readme_lines) + "\n", encoding="utf-8"
    )

    # 2. Gene lists (TRAV, TRAJ, TRBV, TRBJ)
    gene_sheets = {
        "TRAV": ("trav.csv", ["gene", "sequence"]),
        "TRAJ": ("traj.csv", ["gene", "sequence"]),
        "TRBV": ("trbv.csv", ["gene", "sequence"]),
        "TRBJ": ("trbj.csv", ["gene", "sequence"]),
    }
    for sheet_name, (filename, header) in gene_sheets.items():
        data_rows = [[row[0].strip(), row[1].strip()] for row in sheets[sheet_name][1:]]
        write_csv(out_dir / filename, header, data_rows)

    # 3. Constant regions (TRAC, TRBC)
    constants = {
        "TRAC": sheets["TRAC"][1][0].strip(),
        "TRBC": sheets["TRBC"][1][0].strip(),
    }
    (out_dir / "constant_regions.json").write_text(
        json.dumps(constants, indent=2) + "\n",
        encoding="utf-8",
    )

    # 4. Sample submission CSV
    sample_rows = sheets["Sample Submission"]
    write_csv(out_dir / "sample_submission.csv", sample_rows[0], sample_rows[1:])

    # 5. Targets & competition constraints JSON
    (out_dir / "targets.json").write_text(
        json.dumps(TARGETS_METADATA, indent=2) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    extract_reference()
    print(f"Extracted competition reference files to {DEFAULT_OUT_DIR}")
