"""Compare fresh output with the committed source files before overwriting anything."""

import subprocess
import sys
from pathlib import Path


def test_tables_match_manuscript(tmp_path):
    root = Path(__file__).resolve().parents[1]
    expected = root / "paper/tables"
    subprocess.run(
        [sys.executable, root / "scripts/derive_tables.py", "--output", tmp_path], check=True
    )
    tables = sorted(expected.glob("tab*.tex"))
    assert [p.name[:4] for p in tables] == [f"tab{i}" for i in range(1, 8)]
    files = tables + [expected / "metrics_macros.tex"]
    assert {p.name for p in tmp_path.iterdir()} == {p.name for p in files}
    for original in files:
        assert (tmp_path / original.name).read_bytes() == original.read_bytes(), original.name
