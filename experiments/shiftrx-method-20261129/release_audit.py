"""Collect the actual run receipts and check output identities on the deployed PFS."""
import csv
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent
BASE = Path("/mnt/pfs/pfs-yc2F4O/modelTeam")
RUN = BASE / "liberai-tmp/liulu/liulu-var-comm/shiftrx_method_20261129_v1"
ROLES = ("images", "adaptation", "extended", "examples", "mu", "bits")
DATA = ("images", "extended", "stats_1200", "stats_final", "adaptation", "mu_ofdm", "examples", "bit_diagnostics")


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    roles = {}
    for role in ROLES:
        job = RUN / ("job_" + role)
        wait, proc, registration = [read(job / n) for n in ("wait.json", "process.json", "registration.json")]
        assert wait["actual_wait"] == 0
        p = Path(f"/proc/{proc['child']}/stat")
        assert not p.exists() or p.read_text().split()[21] != proc["start_ticks"]
        for filename, expected in registration["sources"].items():
            assert sha(ROOT / filename) == expected, filename
        roles[role] = dict(wait=wait, process=proc, registration=registration)
    small = {}
    for folder in DATA:
        for f in sorted((ROOT / folder).iterdir()):
            assert f.is_file() and not f.is_symlink() and f.stat().st_nlink == 1
            assert f.suffix in {".json", ".csv", ".png"} and f.stat().st_size < 10_000_000
            small[f.relative_to(ROOT).as_posix()] = dict(bytes=f.stat().st_size, sha256=sha(f))
    first, final = (read(ROOT / d / "complete.json") for d in ("images", "extended"))
    assert first["image_events"] == final["image_events"] == 6000
    assert final["new_image_events"] + final["reused_image_events"] == 6000
    assert final["clean_sha256"] == sha(ROOT / "images/clean_source_scores.csv")
    assert final["original_events_sha256"] == sha(ROOT / "images/common500_events.csv")
    for d in ("stats_1200", "stats_final"):
        with (ROOT / d / "paired.csv").open() as fp:
            assert len(list(csv.DictReader(fp))) == 24
        assert read(RUN / (d + "_wait.json"))["actual_wait"] == 0
    examples = read(ROOT / "examples/examples_manifest.json")
    assert examples["sheet_sha256"] == sha(ROOT / "examples/examples.png")
    assert examples["comparison_sha256"] == sha(ROOT / "extended/common500_events.csv")
    assert len(examples["panels"]) == 20
    attribution = read(ROOT / "bit_diagnostics/diagnostics.json")
    assert attribution["frame_arm_error_counts_exact"] == 6000
    assert attribution["events_sha256"] == examples["comparison_sha256"]
    mu = read(ROOT / "mu_ofdm/receipt.json")
    assert mu["held_channels_per_snr"] == 64 and mu["qualification"]["max_clean_fft_error"] < 3e-5
    adaptation = read(ROOT / "adaptation/receipt.json")
    assert adaptation["held_tasks"] == 128
    aux = {d:read(RUN / (d + "_wait.json")) for d in ("stats_1200", "stats_final")}
    ledger = dict(parent="3fdb6d694b974966d5dc2e3463293b3fccfe16c6", roles=roles,
                  gpu_job_wall_seconds_sum=sum(r["wait"]["seconds"] for r in roles.values()),
                  cpu_statistics=aux, image_counts_initial=first, image_counts_extended=final,
                  example_training_steps=examples["new_training_steps"],
                  attribution_verified_decisions=attribution["frame_arm_error_counts_exact"], files=small,
                  engineering_check="A preliminary CPU smoke assumed a <0.7% error rate for a noiseless random data waveform with blockwise pilot LS. Data/pilot cross-correlation makes this assumption false (1.96% observed). Exact Gray mapping, unit energy and zero-bit-error recovery were verified on a reference-orthogonal synthetic control. No scientific model or test data were changed in response.",
                  checkpoint_directories=["liberai-checkpoint/liulu/var_comm/shiftrx_method_20261129_v1",
                                          "liberai-checkpoint/liulu/var_comm/shiftrx_method_20261129_v1_convergence"])
    with (ROOT / "ledger.json").open("x") as fp:
        json.dump(ledger, fp, indent=2)
        fp.write("\n")
    print("verified roles and output files", len(roles), len(small))


if __name__ == "__main__":
    main()
