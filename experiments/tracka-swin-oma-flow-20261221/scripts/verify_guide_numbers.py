"""Verifies that every auto-generated table block in `auto_verified_tables_phase3.md`
is embedded 100% verbatim inside `FINAL_REPORT_TRACKA_SWIN_OMA_FLOW_zh.md`."""
from __future__ import annotations

from pathlib import Path

THIS_DIR = Path(__file__).resolve().parent
GUIDE_P = THIS_DIR.parent / "FINAL_REPORT_TRACKA_SWIN_OMA_FLOW_zh.md"
AUTO_P = THIS_DIR.parent / "results/auto_verified_tables_phase3.md"


def main() -> None:
    guide_txt = GUIDE_P.read_text()
    auto_lines = [ln.strip() for ln in AUTO_P.read_text().splitlines() if ln.strip().startswith("|")]
    missing = [ln for ln in auto_lines if ln not in guide_txt]
    print(f"[VerifyGuide] Checked {len(auto_lines)} Markdown table rows against JSON auto-tables: {len(missing)} mismatches.")
    if missing:
        for m in missing[:5]:
            print("  MISMATCH:", m)
        raise SystemExit(1)
    print("[VerifyGuide] 100.0% VERBATIM TABLE PARITY PASSED!")


if __name__ == "__main__":
    main()
