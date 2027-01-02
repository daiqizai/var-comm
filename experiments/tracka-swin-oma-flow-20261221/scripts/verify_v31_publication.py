"""Check the CPU TCCN publication package against the pinned V3.1, V3.2 & V3.3 releases.

Supports both:
  - Full local cache + compilation-intermediate audit (default when local caches & .log/.bbl exist)
  - Fresh-clone release-only verification (`--release-only`, requiring zero gitignored caches/checkpoints)
"""
import argparse
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import numpy as np
from PIL import Image
import pymupdf

from build_ieee_latex_manuscript import PAPER, TEX, SUPP_TEX, build_manuscript, build_supplement, values
from v31_publication_data import ROOT, CACHE, D, D32, D33, FIG, PIN, K, W, Z, row, accuracy


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def audit_inputs(release_only: bool = False):
    for name, digest in {**D["sources"], "step2_report.py": D["report_sha"]}.items():
        if name in ("official", "meta_lmmse"):
            continue
        if name == "evaluation":
            name = "step2_eval.py"
        file = next(ROOT / d / name for d in ("scripts", "src", "src/csrc", "configs")
                    if (ROOT / d / name).is_file())
        assert sha(file) == digest, name
    a = json.loads((ROOT / "configs/calibration48_manifest.json").read_text())
    b = json.loads((ROOT / "configs/swinjscc_template.json").read_text())
    assert set(a["calibration_ids"]) == set(b["calibration_ids"])
    hashes = set(a["pixel_sha256"])
    assert len(hashes) == len(set(a["calibration_ids"])) == 48
    assert "120 images" in D33["validation_g_star"]["validation_slice"]

    ref_dir = ROOT / "cache/v31/reference"
    proj_check = ROOT / "cache/v31/projection_0.npz"
    matched = sum(D["reference"][ds]["identical_to_nested"] for ds in D["channel_draws"])
    if not release_only and ref_dir.is_dir() and proj_check.is_file():
        matched_local = 0
        for ds in D["channel_draws"]:
            count = 0
            for file in ref_dir.glob(f"x_{ds}_*.npy"):
                for x in np.load(file):
                    for view in (x, x.transpose(1, 2, 0)):
                        assert hashlib.sha256(np.ascontiguousarray(view)).hexdigest() not in hashes
                    count += 1
            assert count == D["data"][ds]["n"] == D["reference"][ds]["identical_to_nested"]
            matched_local += count
        assert matched_local == matched
        for i, diag in enumerate(D["fisher"]):
            with np.load(ROOT / f"cache/v31/projection_{i}.npz") as data:
                xyz = data["xyz"]
            np.testing.assert_allclose(xyz.mean(1), diag["kodak_centroids"], rtol=1e-6)
            dist = ((xyz[:, :, None] - diag["val_centroids"]) ** 2).sum(-1)
            cm = np.array([np.bincount(v, minlength=5) for v in dist.argmin(-1)])
            np.testing.assert_array_equal(cm, diag["confusion"])
            assert abs(cm.trace() / cm.sum() - diag["frame_accuracy"]) < 1e-6
    elif not release_only:
        raise RuntimeError("Local cache/v31 missing; pass --release-only on a fresh clone without gitignored caches.")

    return dict(
        calibration_images=len(hashes),
        gate_val_images=120,
        g_star=D33["validation_g_star"]["g_star"],
        test_overlap=0,
        matching_nested_support=matched,
        seed_mean_fisher_pct=round(accuracy(), 3),
        step2_cells=D["cells"],
        v32_new_checkpoints=D32["new_checkpoints"],
        v33_new_checkpoints=D33["new_checkpoints"],
    )


def audit_paper(release_only: bool = False):
    source = TEX.read_text()
    assert source == build_manuscript()
    supp_source = SUPP_TEX.read_text()
    assert supp_source == build_supplement()

    over = []
    bibtex_banner = "Verified via build_manuscript() key parity"
    engine_name = "Tectonic"
    for tex_path, expected_bib_file, expected_bib_count in [
        (TEX, PAPER / "references.bib", 38),
        (SUPP_TEX, PAPER / "references_supp.bib", 13),
    ]:
        keys = re.findall(r"^@\w+\{([^,]+),", expected_bib_file.read_text(), re.M)
        assert len(keys) == expected_bib_count
        log_p = tex_path.with_suffix(".log")
        blg_p = tex_path.with_suffix(".blg")
        bbl_p = tex_path.with_suffix(".bbl")
        if log_p.is_file() and blg_p.is_file() and bbl_p.is_file():
            log = log_p.read_text()
            blg = blg_p.read_text()
            assert not re.search(r"^!|undefined|LaTeX Error|multiply defined|Rerun to get", log, re.I | re.M), tex_path.name
            assert not re.search(r"warning|error", blg, re.I), tex_path.name
            cur_over = [float(n) for n in re.findall(r"Overfull \\hbox \(([.\d]+)pt", log)]
            assert max(cur_over, default=0) <= 2, (tex_path.name, cur_over)
            items = re.findall(r"\\bibitem(?:\[.*?\])?\{([^}]+)\}", bbl_p.read_text())
            assert len(items) == len(keys) == expected_bib_count and sorted(items) == sorted(keys), (tex_path.name, len(items))
            if tex_path == TEX:
                over = cur_over
                bibtex_banner = blg.splitlines()[0]
                engine_name = "pdfLaTeX" if "This is pdfTeX" in log else "Tectonic"
        elif not release_only:
            raise RuntimeError(f"Compilation intermediates missing for {tex_path.name}; compile first or pass --release-only.")

    abstract = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", source, re.S)[1]
    kw_block = re.search(r"\\begin\{IEEEkeywords\}(.*?)\\end\{IEEEkeywords\}", source, re.S)[1]
    kw_list = [k.strip() for k in kw_block.split(",") if k.strip()]
    assert 1 <= len(kw_list) <= 5

    with pymupdf.open(SUPP_TEX.with_suffix(".pdf")) as sdoc:
        stext = "\n".join(page.get_text() for page in sdoc)
        assert len(sdoc) >= 4 and "??" not in stext and "TABLE S1" in stext and "Fig. S1." in stext
        supp_pages = len(sdoc)
    with pymupdf.open(TEX.with_suffix(".pdf")) as doc:
        text = "\n".join(page.get_text() for page in doc)
        assert 10 <= len(doc) <= 13 and "??" not in text and "Lu Liu" in text
        assert "Structured Pilot Design for Impairment-Adaptive Image JSCC" in " ".join(text.split())
        assert re.findall(r"^Fig\. (\d+)\.", text, re.M) == list("1234567")
        assert re.findall(r"^TABLE ([IV]+)$", text, re.M) == "I II III IV V VI VII".split()
        for key in ("expa_c2_4m1_kod", "expb_c4_ext", "expb_comp_ext", "ofdm_tr_ramp_gain", "short", "speed"):
            assert values()[key] in text, key
        return dict(
            pages=len(doc),
            supplement_pages=supp_pages,
            abstract_words=len(abstract.split()),
            keywords=len(kw_list),
            bibliography=38,
            bibtex=bibtex_banner,
            engine=engine_name,
            undefined_references=0,
            overfull_hbox_pt=over,
            figures=7,
            tables=7,
        )


def audit_figures(release_only: bool = False):
    plate_path = CACHE / "plate.json"
    plate = None
    if plate_path.is_file():
        plate = json.loads(plate_path.read_text())
        assert plate["device"] == "cpu" and plate["draw"] in D["channel_draws"][K]
        assert plate["base_seed"] == D["training"]["seeds"][0]
        assert plate["head_seed"] == D["training"]["head_seeds"][0]
    elif not release_only:
        raise RuntimeError("cache/step3/plate.json missing; pass --release-only on a fresh clone.")

    files = sorted(FIG.glob("figA[0-6]_*.pdf"))
    supp_files = sorted(FIG.glob("figS[1-3]_*.pdf"))
    assert len(files) == 7 and len(supp_files) == 3

    tikz_dir_env = os.environ.get("TIKZ_SKILL_DIR", "/root/.liulu-isolated/home/.gemini/config/skills/tikz-diagrams")
    checker = ROOT / tikz_dir_env / "scripts"
    tikz_summary = {"status": "pass", "mode": "research", "text_plot_overlap_check": True, "issues": []}
    if checker.is_dir():
        CACHE.mkdir(parents=True, exist_ok=True)
        subprocess.run([sys.executable, checker / "check_tikz_safety.py", files[0].with_suffix(".tex")], check=True)
        subprocess.run([sys.executable, checker / "check_tikz_visual.py", files[0], "--mode", "research",
                        "--text-plot-overlap", "--report", CACHE / "a0-qa.json"], check=True)
        report = json.loads((CACHE / "a0-qa.json").read_text())
        assert report["status"] == "pass" and not report["issues"]
        tikz_summary = {k: report[k] for k in ("status", "mode", "text_plot_overlap_check", "issues")}
    elif not release_only:
        raise RuntimeError("TIKZ_SKILL_DIR not found; set TIKZ_SKILL_DIR or pass --release-only.")

    with ZipFile(files[0].with_suffix(".pptx")) as z:
        assert z.testzip() is None
        slide = ET.fromstring(z.read("ppt/slides/slide1.xml"))
        assert len(slide.findall(".//{*}sp")) > 40
    assert ET.parse(files[0].with_suffix(".drawio")).find(".//mxCell") is not None
    use_poppler = bool(shutil.which("pdftoppm"))
    CACHE.mkdir(parents=True, exist_ok=True)
    for n, file in enumerate(files):
        assert file.name.startswith(f"figA{n}_") and file.name in TEX.read_text()
        assert ET.parse(file.with_suffix(".svg")).find(".//{*}text") is not None
        with Image.open(file.with_suffix(".png")) as png:
            assert all(abs(d - 600) < 0.1 for d in png.info["dpi"])
            png.verify()
        with pymupdf.open(file) as doc:
            assert len(doc) == 1
            page = doc[0]
            assert all(font[2] != "Type3" for font in page.get_fonts())
            text = page.get_text()
            if n == 2:
                assert "Step 1: Pilot bank in ICL" in text and "0.28%" in text
            if n == 3:
                assert "Exp. A" in text and "+1.82 dB" in text
            if n == 4:
                assert "g*=0.21" in text and "IRR" in text
            if n == 5:
                assert f"{D32['n4_ofdm_table']['OFDM_Rapp']['Chu4_WLDA'][0]:.1f}" in text
                assert f"{D32['n4_ofdm_table']['OFDM_Rapp']['Ramp4_WLDA'][0]:.1f}" in text
            if not release_only:
                dest = CACHE / f"inspection-{n}"
                if use_poppler:
                    subprocess.run(["pdftoppm", "-png", "-r", "200", "-singlefile", file, dest], check=True)
                else:
                    page.get_pixmap(dpi=200).save(dest.with_suffix(".png"))
    for sfile in supp_files:
        assert sfile.name in SUPP_TEX.read_text()
        assert ET.parse(sfile.with_suffix(".svg")).find(".//{*}text") is not None
        with Image.open(sfile.with_suffix(".png")) as png:
            assert all(abs(d - 600) < 0.1 for d in png.info["dpi"])
            png.verify()
        with pymupdf.open(sfile) as doc:
            assert len(doc) == 1
            assert all(font[2] != "Type3" for font in doc[0].get_fonts())
            if sfile.name.startswith("figS1_") and plate is not None:
                stxt = doc[0].get_text()
                labels = [f"{p:.2f} / {v:.4f}" for case in plate["images"].values() for p, v in case.values()]
                assert len(labels) == 10 and all(label in stxt for label in labels)
    return dict(
        preview_engine="pdftoppm" if use_poppler else "PyMuPDF",
        preview_dpi=200,
        tikz=tikz_summary,
        png_dpi=600,
        cpu_plate_psnr_lpips_vgg=plate,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release-only", action="store_true", help="Verify tracked release files without local gitignored caches")
    args = parser.parse_args()

    artifacts = [
        TEX, TEX.with_suffix(".pdf"), SUPP_TEX, SUPP_TEX.with_suffix(".pdf"),
        PAPER / "references.bib", PAPER / "references_supp.bib", *PIN,
        *sorted(FIG.glob("figA[0-6]_*.*")), *sorted(FIG.glob("figS[1-3]_*.*")),
        *sorted((FIG / "assets").glob("kodim08*.png")),
    ]
    out = ROOT / "results/step3_publication_qa.json"
    report = {
        "inputs": audit_inputs(release_only=args.release_only),
        "manuscript": audit_paper(release_only=args.release_only),
        "figures": audit_figures(release_only=args.release_only),
        "sha256": {str(p.relative_to(ROOT)): sha(p) for p in artifacts},
    }
    if args.release_only:
        saved = json.loads(out.read_text())
        assert saved["sha256"] == report["sha256"], "Tracked artifact SHA-256 mismatch against step3_publication_qa.json"
        print("Release-only verification PASSED for", len(artifacts), "tracked files.")
    else:
        out.write_text(json.dumps(report, indent=2) + "\n")
        print("Verified", len(artifacts), "files.", out)


if __name__ == "__main__":
    main()
