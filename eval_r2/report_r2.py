"""Build the results note from validated files."""

import json
from pathlib import Path

E = Path(__file__).resolve().parent


def load(name):
    return json.loads((E / (name + ".json")).read_text())


def model_note():
    c = load("ppv_len_cal_r2")
    v = load("theorem1_phase_r2")
    g = v["grid"]
    a = v["verification"]
    lines = [
        "# Length-aware PPV and Theorem 1",
        "",
        "The requested offset-only model misses the R² and log-error targets on the original audit. "
        "Adding a fitted width reaches all three targets on fitted audit curves. Neither model reaches them "
        "on unseen lengths. Use the held-out rows when judging interpolation.",
        "",
        "## AWGN calibration",
        "",
        "The fit uses synthetic LDPC trials only. It excludes all fading, video, and source distortion measurements. "
        "The table minimizes unweighted squared BLER error independently per MCS, stage and length. "
        "It interpolates dB offsets linearly in ln n, where n counts RV0 REs or total accumulated REs. "
        "Outside the knots the nearest endpoint applies. The controller nests combined failure under first failure. "
        "Calibration evaluates the unconditional combined measurements directly.",
        "",
        "The original audit contributes 312,000 trials. The 756+252 reference adds 68,640. "
        "The requested 4096+1368 and 6144+1904 brackets add 62,400. To reach both stage endpoints, "
        "192+64 and 6080+2112 contribute combined observations only and 8192 contributes RV0 only. "
        "These add 46,800 trials for a total of 489,840. Each new curve has six SNRs with 200 scored trials each "
        "after independent scouting. Endpoint-only rows use null for the unmeasured stage.",
        "",
        "LOLO removes the entire length pair before interpolation, including both stages when present. "
        "Linear MAE and R² use all listed points, weighted equally. The waterfall subset uses measured BLER "
        "from 0.005 to 0.20 inclusive. Log RMSE uses log10 BLER at measured rates from 0.01 to 0.10 inclusive. "
        "The 756+252 curves include saturated observations, so pooled R² has a different denominator.",
        "",
        "| Sample | Model | Points | MAE | R² | Band points | Log RMSE |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for group, subset, label in [
        ("original", "all", "Original"),
        ("extended", "all", "Original + two brackets"),
        ("extended", "waterfall", "Extended waterfall"),
        ("pooled", "all", "All AWGN"),
        ("pooled", "waterfall", "All AWGN waterfall"),
    ]:
        for col, title in [
            ("fixed", "R1 fixed"),
            ("fit", "Offset fit"),
            ("lolo", "Offset LOLO"),
            ("width_fit", "Offset + width fit"),
            ("width_lolo", "Offset + width LOLO"),
        ]:
            s = c[group][subset][col]
            lines.append(
                f"| {label} | {title} | {s['points']} | {s['mae']:.5f} | {s['r2']:.4f} | {s['band_points']} | {s['log10_rmse']:.4f} |"
            )
    lines.extend(
        [
            "",
            "The offset shifts the waterfall horizontally. It cannot change its shape independently. "
            "The optional model jointly fits an offset and a multiplier on the PPV standard deviation. "
            "For example, with 4096+1368 at MCS 12 one combined point measured 2/200 failures and the "
            "offset-only fit predicted about 2 × 10⁻⁷. A small count also makes the empirical tail noisy.",
            "",
            "Use `FBLControllerLenR2` from `ppv_len_model_r2.py` in place of `FBLControllerR2`. "
            "The default uses only the offset. Set `use_width=True` for the separate width experiment. "
            "Selection and first-CRC feedback use the same model. Positive RE price enables PLH_Eco in the full policy. "
            "It reserves RV2 for a first NACK and skips detail on a first ACK. Its expected charge is pilots + n₁ + Pr(NACK) n₂.",
            "",
            "## Theorem 1 phase verification",
            "",
            "The frozen R1 v2 continuous-source experiment holds expected data charge at 1,008 RE, excludes pilots, "
            "and uses clean feedback. The phase calculation uses the default offset model. "
            "The QP 24 source fit is used only for this experiment. With A = ln(D_H/D_F) and L = ln(D_B/D_F), "
            "the criterion h + bL/A < min(h_IR, h_G0) compares PLH to both alternatives. "
            "All 494 cells pass the probability, charge and dominance checks. The robust decision requires "
            "both hold and expected log-distortion gains above 10⁻¹⁰.",
            "",
            f"PLH wins in {a['reference']['dominates']} cells. The R1 fixed model wins in {a['fixed_r1']['dominates']} "
            f"with {a['fixed_r1']['changed']} changed decisions. Reducing the 1,536-node integration to 768 nodes changes "
            f"{a['order768']['changed']} decisions. The maximum charge residual is {g['max_charge_error']:.3g} RE.",
            "",
            "| Mean SINR (dB) | Winning standard deviations (dB) |",
            "|---:|---|",
        ]
    )
    for r in g["summary"]:
        lines.append(
            f"| {r['mu']} | "
            + (", ".join(f"{x:g}" for x in r["dominates"]) or "—")
            + " |"
        )
    (E / "ppv_phase_r2.md").write_text("\n".join(lines) + "\n")


def conventional_note():
    results = load("results_conv_r2")
    rd = load("source_rd_conv_r2")
    runs = results["runs"]
    lines = [
        "# Conventional wireless and source benchmarks",
        "",
        f"{len(runs):,} clip-seed runs cover 72 clips and {sum(r['metrics']['frames'] for r in runs):,} displayed frames. "
        "The export includes 2,168 verified R1 runs and 2,380 new runs.",
        "",
        "Each arm uses the frozen R1 encoder, search, rate adaptation and link. "
        "R1 verification checked input checksums, identical source files and GOPs, canonical job hashes, "
        "published metrics, regenerated channel shadowing, MCS, capacities and deterministic air-noise keys. "
        "The trace uses the unqualified clip name and seed index, pilot LMMSE, four receive antennas, K1 = 1 "
        "and clean feedback. Generate T = 120, 14 and 48 samples for Xiph, DAVIS and HD respectively. "
        "The channel covariance factorization depends on T. Truncating a 120-frame fading trace would break "
        "pairing on DAVIS and HD. Xiph and DAVIS use 1,024 RE. HD uses 8,192 RE.",
        "",
        "In `results_conv_r2.json`, `runs` includes every record. The balanced `points` matrices below use "
        "seeds 0–2 for B2–B5 and seed 0 for B6, with equal clip-seed weights. Extra B6 seeds on original "
        "Xiph fading runs and new DAVIS runs remain in `runs`. For cross-arm paired comparisons with B6, "
        "select seed 0 for every arm.",
        "",
        "PSNR is the mean of displayed RGB8 frame PSNRs. P10 is the linearly interpolated within-run "
        "10th percentile. Freeze is the within-run longest consecutive hold count, averaged in the table. "
        "Hold percentages include CRC, reference and source overflow holds. The P columns omit exactly t = 0 "
        "and retain later refreshes. JSON hold rates are fractions. MS-SSIM and AlexNet LPIPS use displayed RGB. "
        "New scoring ran on CPU. The original metrics are preserved.",
        "",
        "| Arm | Policy |",
        "|---|---|",
    ]
    for arm in results["arms"]:
        lines.append("| " + arm[:2] + " | " + arm[3:].replace("_", " ") + " |")
    for s in ["xiph30", "davis30", "hd720"]:
        lines.extend(
            [
                "",
                "## " + s,
                "",
                "| Regime | Arm | RGB dB | Hold % | P10 dB | Freeze | P dB | P hold % | MS-SSIM | LPIPS | RE |",
                "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for p in results["points"]:
            c = p["condition"]
            if c["split"] != s:
                continue
            m = p["mean"]
            lines.append(
                f"| {c['regime']} | {c['arm'][:2]} | {m['rgb_psnr_db']:.2f} | {100 * m['hold_rate']:.2f} | "
                f"{m['p10_psnr_db']:.2f} | {m['max_freeze_streak']:.2f} | {m['p_psnr_db']:.2f} | "
                f"{100 * m['p_hold_rate']:.2f} | {m['ms_ssim']:.4f} | {m['lpips_alex']:.4f} | {m['charged_re_mean']:.1f} |"
            )
    lines.extend(
        [
            "",
            "## Error-free source coding",
            "",
            "The source export contains 1,512 clip-method-QP rows across 30 Xiph and 12 HD clips. "
            "VVEnc 1.14.0 uses low-delay P coding. All methods use native resolution and GOP 30 or 24. "
            "Rate counts payload bytes after removal of encoder identification SEI, excluding wireless headers. "
            "The JSON retains original Annex B lengths and per-frame bit counts. "
            "BD metrics use the common support of monotone PCHIP curves versus x265 medium, with equal clip means.",
            "",
            "| Split | Encoder | QP 32 bpp | QP 32 RGB dB | BD-rate % | BD-PSNR dB |",
            "|---|---|---:|---:|---:|---:|",
        ]
    )
    for s, methods in rd["curves"].items():
        for m, curve in methods.items():
            p = next(r for r in curve if r["qp"] == 32)
            b = rd["bd_vs_x265_medium_rgb"][s][m]
            lines.append(
                f"| {s} | {m} | {p['bpp']:.5f} | {p['psnr_rgb']:.2f} | {b['bd_rate_pct']:.2f} | {b['bd_psnr_db']:.3f} |"
            )
    lines.extend(
        [
            "",
            "## Reproduction",
            "",
            "Run `bash reproduce.sh` from this directory. It hides GPUs, sets one thread per CPU worker, and uses up to 24 workers. Set `WORKERS` to lower that limit. Completed AWGN, wireless and source jobs are reused from `runtime/`. The script verifies frozen R1 inputs, rebuilds the reports, runs regression checks and verifies `SHA256SUMS`.",
            "",
            "See [PPV calibration and phase verification](ppv_phase_r2.md) for model limitations.",
        ]
    )
    (E / "conv_r2_summary.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    import sys

    model_note()
    if "--model-only" not in sys.argv:
        conventional_note()
