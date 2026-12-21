"""Build the calibration report from the audited tables and timing samples."""
import json
import hashlib
from pathlib import Path


def read(name):
    return json.loads(Path(name).read_text())


def report():
    data = read('prog_codec_audit_r2.json')
    timing = read('prog_timing_r2.json')
    g = data['metrics']
    means = g['all']['means']
    bd = data['stratified_bd_vs_frozen']
    summary = data['wire']['summary']
    ci = data['fixed_qp_ci']['intervals']
    sha = hashlib.sha256(Path('checkpoints/dcvc_prog_r2.pt').read_bytes()).hexdigest()
    assert sha == data['weights']['checkpoint_sha256']
    assert all(v['monotone'] for group in g.values() for m in group['bd_vs_frozen'].values()
               for v in m.values())
    p = bd['prog']
    lines = [
        '# DCVC-RT-Prog | DAVIS calibration',
        '',
        f"At matched total split bytes, **Base gained {p['base']['bd_psnr_db']:+.3f} dB** "
        f"and Full cost **{p['full']['bd_rate_pct']:+.2f}% BD-rate** across the scale and cut groups. "
        f"The mean log distortion gap fell by {g['all']['prog_L_reduction_pct']:.1f}% at fixed QPs. "
        "Base gains and gap reduction fell short of the 1.2 dB and 35% lower targets.",
        '',
        '## Wire rate and quality',
        '',
        '| Method vs frozen | Full BD-rate | Full BD-PSNR | Base BD-rate | Base BD-PSNR |',
        '|---|---:|---:|---:|---:|',
    ]

    def row(label, pair):
        f, b = pair['full'], pair['base']
        return (f"| {label} | {f['bd_rate_pct']:+.3f}% | {f['bd_psnr_db']:+.4f} dB | "
                f"{b['bd_rate_pct']:+.3f}% | {b['bd_psnr_db']:+.4f} dB |")

    lines += [row('LCA, stratified', bd['lca']), row('Prog, stratified', p)]
    for key in ('all', 'I1', 'I2', 'I3', 'P', 'I1_0', 'I2_0', 'I3_0', 'P_0'):
        label = key.replace('_0', ' at 1×').replace('all', 'all rows pooled')
        lines.append(row('Prog, ' + label, g[key]['bd_vs_frozen']['prog']))
    lines += [
        '',
        'For each QP, average RGB8 PSNR over clips and use the arithmetic mean of Base plus detail bytes, including both four-byte headers. PCHIP integrates PSNR over common log-byte support and log bytes over common PSNR support without extrapolation. Stratified results average the 16 scale-by-cut curves, weighting P twice for frames 1 and 5. Pooled results first average across the listed rows. All curves are monotone. The weights describe the sampled packets. Estimating a GOP bitrate would require the actual I/P mix.',
        '', '### Fixed-QP means over 2,400 rows', '',
        '| Method | Total bytes | Base share | Full dB | Base dB | Next after Base dB | L |',
        '|---|---:|---:|---:|---:|---:|---:|'
    ]
    for k, label in [('frozen', 'Frozen + BaseMAP'), ('lca', 'Frozen + LCA'), ('prog', 'Prog')]:
        r = means[k]
        lines.append(f"| {label} | {r['bytes']:.2f} | {r['base_share']:.2%} | {r['full']:.4f} | "
                     f"{r['base']:.4f} | {r['next_base']:.4f} | {r['L']:.5f} |")
    gap = g['all']['matched_L']
    lines += [
        '',
        f"L averages ln(Base MSE / Full MSE). On common log-byte support the pooled L reduction was {gap['reduction_pct']:.2f}%. "
        f"At fixed QPs, paired 95% bootstrap intervals for Prog minus frozen were [{ci[0][0]:+.3f}, {ci[0][1]:+.3f}] dB for Base and [{ci[1][0]:+.3f}, {ci[1][1]:+.3f}] dB for Full. "
        "The bootstrap resampled whole clips 10,000 times. Continuations re-encode against their own parent and can change length.",
        '', '### Remaining differences in split bytes', '',
        '| QP | Frozen mean | Prog mean | All | I | P |', '|---:|---:|---:|---:|---:|---:|'
    ]
    for j, q in enumerate(data['qps']):
        c = g['all']['curves']
        delta = [g[t]['prog_byte_delta_pct'][j] for t in ('all', 'I', 'P')]
        lines.append(f"| {q} | {c['frozen'][j]['bytes']:.2f} | {c['prog'][j]['bytes']:.2f} | " +
                     ' | '.join(f'{d:+.2f}%' for d in delta) + ' |')
    lines += [
        '',
        'The rate penalty and subsequent scale adjustment target means. Individual packet sizes vary. The full breakdown is in `prog_codec_audit_r2.json`. The controls come from the unchanged `source_cal_basemap_r2.json` and `source_cal_r2.json`. The 1,814,368-parameter decoder-only control had little effect here. A small measured gain alone cannot prove Bayes optimality.',
        '', '## Synchronization', '',
        '| Direction | Mono | Split Full | Base | Full after Base | Exact | Invalid | Silent |',
        '|---|---:|---:|---:|---:|---:|---:|---:|'
    ]
    for key, label in [('gpu_to_cpu', 'A800 → Xeon'), ('cpu_to_gpu', 'Xeon → A800')]:
        v = summary[key]
        n = v['checks']
        lines.append(
            f"| {label} | {n.get('mono',0)} | {n['split']} | {n['base']} | {n['after_base']} | "
            f"{v['exact']} | {v['invalid_terminations']} | {v['silent_drift']} |")
    lines += [
        '',
        'Both directions cover 20 calibration clips × four coding sizes (256, 192, 128, 64 square) × six QPs. The A800 encoder runs a seven-frame chain with extra split, prefix and continuation probes at frames 0, 1 and 5. The Xeon encoder sends all three I cuts, then a P from a rescued I3. Each prefix also drives a full continuation. Each receiver checks the header, reference, C++ rANS cursor and terminal state, then compares sequence, picture and feature tensors exactly. No reference guards fired.',
        '',
        'The canonical profile uses strict FP32 endpoint analysis on physical GPU 1 or the Xeon. Both endpoints run authoritative priors and synthesis on the same Xeon runtime with one thread, Q4.12 references and CRC16. This verifies the tested configuration. It does not establish native GPU/CPU arithmetic equivalence or byte identity between encoders. The installed backend uses PyTorch CUDA operations and the C++ rANS extension. Custom CUDA inference kernels were unavailable.',
        '', '## Latency', '',
        'The model adds zero parameters and no inference layers. Entropy payload and scheduling can still change elapsed time. The following medians use native strict GPU arithmetic, QP 32, cut 1, batch one, 256×256, five warmups and 30 alternating synchronized measurements on the first calibration clip. Canonical CPU processing has different costs.',
        '', '| Operation | Frozen ms | Prog ms | Median paired change ms |', '|---|---:|---:|---:|'
    ]
    for key, v in timing['metrics'].items():
        lines.append(
            f"| {key.replace('_',' ')} | {v['frozen']:.3f} | {v['prog']:.3f} | {v['paired_median_delta_ms']:+.3f} |"
        )
    return '\n'.join(lines)


METHOD = r'''
## Training and rate matching

The student and frozen teacher used only the same 40 DAVIS fit sequences. Calibration used the 20 disjoint cal sequences. Calibration probes informed training choices, so these are development results. No held-out performance is inferred.

The 2,400 AdamW updates used eight six-frame sequences each. Sampling balanced clips and all 64 QPs, with random 128×128 crops, rotations and flips at three source scales. The learning rate decayed from 1e-4 to 5e-6 by cosine, with 1e-5 weight decay, optimizer epsilon 2e-4 and gradient norm clipping at 0.5. Training used TF32. The checkpoint replaces 37,324,144 I parameters and 11,214,080 P parameters. The audit verified changes in every designated module, unchanged remaining weights and identical archived integer CDFs.

The student differentiates through both encoders, frozen hyper transforms, masked priors, synthesis and recurrent state. Symbols use clipped straight-through rounding. Missing P residuals are zero. Missing I stages recursively use conditional means after a random cut from 1 through 3. Full and Base RGB MSE weights are 0.80 and 0.20 for I, 0.75 and 0.25 for P. Each sequence independently propagates the Base state with probability 0.4 at each frame and the Full state otherwise. Both paths apply a straight-through Q4.12 boundary. The teacher uses its own state with the same erasures.

The rate estimate sums masked Gaussian bin integrals and frozen z CDF differences. It clips scales to [0.11, 16] and floors probabilities at 1e-12 for y and 1e-9 for z. The forward pass uses discrete symbols. Rate gradients use additive uniform noise over half a quantization step in each direction. A preliminary straight-through rate gradient inflated low-QP rates and was discarded. Integer CDF quantization, bypass codes and packet overhead are measured separately by actual rANS encoding.

For each frame class and QP, the rate multiplier is the negative local regression slope of frozen RGB MSE against estimated bpp over up to nine neighboring QPs. The fit sweep uses center crops and full parents. Let D0 and R0 be its frozen means, R the estimated student rate and e the difference from the paired teacher rate T. The loss divides weighted distortion plus the rate multiplier times [R + 6 e²/(T + R0) + 2 mean(e)²/mean(R0)] by D0. The means in this penalty are over the batch at each frame.

A preliminary wire run showed excess low-QP intra bytes. The final fit-only pass resampled both learned intra scale tables to match estimated frozen first-frame rates on the 40 fit clips. It searched up to three QP steps downward, extrapolating from rows 0 and 4 below zero. The resulting scale rows are baked into the checkpoint. No header QP or entropy table changes. See `prog_lambda_r2.json`, `prog_training_r2.json` and `prog_match_r2.json`.

## Using the checkpoint

Both endpoints need the same weights and arithmetic profile. The packet header does not select a model. Supplying `prog_weights` turns LCA off automatically. Any supplied network instances receive replacement tensors in place, so use separate instances for the controls. The default constructor keeps the previous LCA behavior.

```python
from s2_plh_codec_r2 import S2PLHCodec
from fbl_r2 import R2Controller

path = "checkpoints/dcvc_prog_r2.pt"
tx = S2PLHCodec(device="cuda", prog_weights=path)
rx = S2PLHCodec(device="cpu", prog_weights=path)
policy = R2Controller(prog=True)
```

Run from `codec_r2` in the supplied environment. The optional training commands overwrite the progressive checkpoint. To verify the delivered weights directly, skip those two commands.

```bash
source env.sh
sha256sum -c SHA256SUMS
# Optional retraining
"$P" train_dcvc_prog.py --steps 2400
"$P" prog_match.py
# Rebuild the wire audit and calibration
bash prog_wire.sh
"$P" prog_audit.py
"$P" prog_timing.py
"$P" test_prog.py
"$P" test_r2.py
"$P" prog_report.py
```
'''

if __name__ == '__main__':
    Path('prog_codec_summary.md').write_text(report() + '\n' + METHOD)
