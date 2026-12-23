"""Rebuild the numerical report from immutable per-sample receipts and cross-check it."""
import json
import numpy as np
from scipy import stats

import step2_report as report
from step2_report import ch, ev, name, suite, W, CTX, KODAK


def close(x, y):
    np.testing.assert_allclose(x, y, rtol=5.1e-7, atol=1e-11)


def verify():
    result = json.loads(report.JSON.read_text())
    assert report.JSON.stat().st_size < 400000 and result["status"] == "COMPLETE"
    assert report.markdown(result) == report.MD.read_text()
    assert result["sources"] == ev.sources() and result["report_sha"] == ev.v.sha(report.__file__)
    assert result["training"] == report.compact(report.verify_training())
    assert result["data"] == report.data_audit()
    assert result["theory"] == report.compact(ch.theory())
    assert result["pilots"] == report.compact(report.pilots())
    assert result["latency"] == report.compact(json.loads((ev.CACHE/"latency.json").read_text()))
    records = {cell: ev.read(cell) for cell in ev.cells()}
    assert result["cells"] == len(records)
    assert result["fisher"] == report.compact([report.fisher(records, i) for i in range(3)])
    for section, reference in report.compact(report.aggregate(records)).items():
        assert result[section] == reference, section
    primary, groups = {}, {}
    for cell, data in records.items():
        groups.setdefault(cell._replace(i=0), []).append(data["scores"])
    metrics = comparisons = 0
    for cell, data in groups.items():
        ds, c, tag, _, k, r, alpha = cell
        t = name(tag)
        if tag in ev.AGC:
            recorded = [result["agc"][ds][c][t]["psnr"]]
        elif alpha != 1:
            recorded = result["alpha"][c][str(alpha)]
        elif cell.full:
            recorded = result["core"][ds][c][t]
            primary[ds, c, tag] = np.mean(np.asarray(data, dtype=float), axis=(0, 1))
        else:
            key = c if (k, r) == (32, 4) else f"{c}_k{k}_R{r}"
            recorded = [result["sweeps"][key][t]]
        values = np.array(data, dtype=float)
        by_seed = values.mean(axis=(1, 2))
        by_image = values.mean(axis=(0, 1))
        close(np.array(recorded)[:, 0], by_seed.mean(0))
        if len(values) == 3:
            close(np.array(recorded)[:, 1], by_seed.std(0, ddof=1))
            close(np.array(recorded)[:, 2:5].T, by_seed)
        else:
            assert tag in ev.STATIC or tag in ev.s1.DIGITAL
        width = stats.t.ppf(.975, len(by_image)-1)*stats.sem(by_image, axis=0)
        close(np.array(recorded)[:, -2], by_image.mean(0)-width)
        close(np.array(recorded)[:, -1], by_image.mean(0)+width)
        metrics += len(recorded)
    for ds in ch.DRAWS:
        for c in ch.CORE:
            assert all(name(t) in result["core"][ds][c] for t in suite.ARMS)
            for t1, t2 in report.PAIRS:
                rows = np.array(result["paired"][ds][c][name(t1)+" − "+name(t2)])
                a, b = primary[ds, c, t1], primary[ds, c, t2]
                test = stats.ttest_rel(a, b, axis=0)
                ci = test.confidence_interval()
                mask = np.ptp(a-b, axis=0) > 1e-11
                close(rows[:, 0], (a-b).mean(0))
                close(rows[mask, 3], ci.low[mask])
                close(rows[mask, 4], ci.high[mask])
                close(rows[mask, 5], test.pvalue[mask])
                assert np.all((rows[:, 5] <= rows[:, 6]) & (rows[:, 6] <= 1))
                comparisons += len(rows)
    print(f"Verified {len(records)} receipts, {metrics} metric rows and {comparisons} paired tests.")
    print("Report sizes", report.JSON.stat().st_size, report.MD.stat().st_size)


if __name__ == "__main__":
    verify()
