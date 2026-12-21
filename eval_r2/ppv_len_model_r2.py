"""Synthetic AWGN-only fit and length-aware R2 policy. Run with env.sh."""

from pathlib import Path
from functools import lru_cache
import json, math, hashlib
import numpy as np
from scipy.special import ndtr, log_ndtr, logsumexp
from scipy.optimize import minimize_scalar, least_squares
from neural_r1.fbl_theory import ppv, LN2, ROOT, offsets
from controller_r2 import FBLControllerR2, Action, source_table, nodes, caps, failure

HERE = Path(__file__).resolve().parent
CAL = HERE / "ppv_len_cal_r2.json"


def data():
    files = [
        HERE.parent / "ctrl_arena_r2/ppv_audit_r2.json",
        ROOT / "awgn_r1.json",
        HERE / "awgn_bracket.json",
    ]
    files.append(HERE / "awgn_edges.json")
    audit, central, extra, edges = [json.loads(p.read_text()) for p in files]
    rows = audit["rows"] + extra
    for c in central:
        for x in c["curve"]:
            rows.append(
                dict(
                    x,
                    n1=756,
                    n2=252,
                    m=c["m"],
                    ir=c["ir"],
                    tbs_bits=c["k"],
                    bler=x["errors"] / x["trials"],
                )
            )
    assert len(rows) == 1378 and sum(x["trials"] for x in rows) == 443040
    rows.extend(edges)
    for r in rows:
        r["n"] = r["n1"] + r["ir"] * r["n2"]
        assert r["bler"] == r["errors"] / r["trials"]
    assert len(rows) == 1612 and sum(x["trials"] for x in rows) == 489840
    return rows, {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files}


def fit(rs):
    x, y = np.array([(r["db"], r["bler"]) for r in rs]).T
    ((k, n),) = {(r["tbs_bits"], r["n"]) for r in rs}
    # Global bracket covers even a displaced, very narrow transition.
    grid = np.arange(-8.0, 12.01, 0.02)

    def loss(d):
        return ((ppv(x, k, n, d) - y) ** 2).sum(axis=-1)

    d = grid[loss(grid[:, None]).argmin()]
    assert grid[0] < d < grid[-1]
    d = minimize_scalar(
        loss, bounds=(d - 0.025, d + 0.025), method="bounded", options={"xatol": 1e-11}
    ).x

    result = least_squares(
        lambda p: scaled(x, k, n, *p) - y, [d, 1.0], bounds=([-5, 0.3], [8, 5])
    )
    assert result.success
    return [d, *result.x]


def scaled(x, k, n, d, width):
    """Optional diagnostic. Multiply the normal approximation SD by width."""
    g = 10 ** ((x - d) / 10)
    z = (k * LN2 - 2 * n * np.log1p(g)) / np.sqrt(2 * n * (1 - (1 + g) ** -2))
    return ndtr(z / width)


def interp(table, n, ir, m, omit=None, field="db"):
    if np.any(np.asarray(n) <= 0):
        raise ValueError("length must be positive")
    knots = sorted(
        (p["n1"] + ir * p["n2"], p[field][m][int(ir)])
        for p in table
        if p["n1"] != omit and p[field][m][int(ir)] is not None
    )
    ns, ds = zip(*knots)
    return np.interp(np.log(n), np.log(ns), ds)


def score(rows, col):
    p, y = np.array([(r[col], r["bler"]) for r in rows]).T
    band = (y >= 0.01) & (y <= 0.10)
    return dict(
        points=len(y),
        mae=abs(p - y).mean(),
        r2=1 - ((p - y) ** 2).sum() / ((y - y.mean()) ** 2).sum(),
        band_points=int(band.sum()),
        log10_rmse=np.mean(np.log10(p[band].clip(1e-300) / y[band]) ** 2) ** 0.5
        if band.any()
        else None,
    )


def report(rs):
    return {
        label: {
            col: score(group, col)
            for col in ("fixed", "fit", "lolo", "width_fit", "width_lolo")
        }
        for label, group in [
            ("all", rs),
            ("waterfall", [r for r in rs if 0.005 <= r["bler"] <= 0.20]),
            ("rv0", [r for r in rs if not r["ir"]]),
            ("combined", [r for r in rs if r["ir"]]),
        ]
        if group
    }


def calibrate():
    rows, sha = data()
    table = []
    for a, b in sorted({(r["n1"], r["n2"]) for r in rows}):
        stages = {r["ir"] for r in rows if r["n1"] == a}
        db = [
            [
                fit([r for r in rows if (r["n1"], r["m"], r["ir"]) == (a, m, v)])
                if v in stages
                else [None] * 3
                for v in [0, 1]
            ]
            for m in range(13)
        ]
        d, shift, width = np.moveaxis(np.array(db, dtype=object), -1, 0)
        table.append(
            dict(
                n1=a, n2=b, db=d.tolist(), width_db=shift.tolist(), width=width.tolist()
            )
        )
    for r in rows:
        a, v, m, n = r["n1"], r["ir"], r["m"], r["n"]
        for col, d in [
            ("fixed", offsets()[m, int(v)]),
            ("fit", interp(table, n, v, m)),
            ("lolo", interp(table, n, v, m, a)),
        ]:
            r[col] = float(ppv(r["db"], r["tbs_bits"], n, d))
        for col, omit in [("width_fit", None), ("width_lolo", a)]:
            r[col] = float(
                scaled(
                    r["db"],
                    r["tbs_bits"],
                    n,
                    interp(table, n, v, m, omit, "width_db"),
                    interp(table, n, v, m, omit, "width"),
                )
            )
        assert "ppv" not in r or abs(r["fixed"] - r.pop("ppv")) < 1e-12
    results = dict(
        inputs_sha256=sha,
        protocol="Unweighted BLER least squares per MCS and stage. "
        "db[m][0:2] = RV0, RV0+RV2. Interpolate on log(stage REs), clamp outside knots. "
        "LOLO removes both stages and all MCS at one length pair. Waterfall measured 0.005..0.20, "
        "log10 RMSE measured 0.01..0.10 inclusive. Fixed offsets use the original 756+252 calibration.",
        optional_model="Joint least squares in offset (width_db) and SD multiplier (width). Same log-length interpolation.",
        trials=sum(r["trials"] for r in rows),
        table=table,
        original=report(rows[:780]),
        extended=report(rows[:1092]),
        eight_pairs=report(rows[:1378]),
        endpoints=report(rows[1378:]),
        pooled=report(rows),
        by_pair={
            str(p["n1"]): report([r for r in rows if r["n1"] == p["n1"]]) for p in table
        },
        rows=rows,
    )
    CAL.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    for group in ("original", "extended", "pooled"):
        print(group, results[group]["all"], results[group]["waterfall"])
    return results


@lru_cache(None)
def knots():
    return json.loads(CAL.read_text())["table"]


def delta(m, n, ir=False):
    """Offset in dB at n accumulated REs for this stage."""
    return interp(knots(), n, ir, m)


@lru_cache(256)
def stage_offsets(n, total, field="db"):
    return np.array(
        [
            [
                interp(knots(), n, False, m, field=field),
                interp(knots(), total, True, m, field=field),
            ]
            for m in range(13)
        ]
    ).T[:, :, None]


def evaluate(g, n, total, use_width):
    k = 8 * caps(n)[:, None]
    if not use_width:
        return failure(g, k, n, total, *stage_offsets(n, total))
    d, h = stage_offsets(n, total, "width_db")
    u, v = stage_offsets(n, total, "width")
    e = scaled(g, k, n, d, u)
    return e, np.minimum(e, scaled(g, k, total, h, v))


@lru_cache(64)
def curves(n, total, use_width):
    return evaluate(np.arange(1201) * 0.1 - 60, n, total, use_width)


class FBLControllerLenR2(FBLControllerR2):
    def __init__(self, *args, use_width=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.use_width = use_width

    def probs(self, n1, n_data):
        """Conditional RV0 and nested combined failure by MCS and posterior node."""
        g, _, sl = nodes(self.mu, self.sigma)
        if sl is None:
            return evaluate(g, n1, n_data, self.use_width)
        e, h = curves(n1, n_data, self.use_width)
        return e[:, sl], h[:, sl]

    def candidates(self, n_data):
        for mode, n in super().candidates(n_data):
            yield mode, n
            if mode == "PLH" and self.lambda_re > 0:
                yield "PLH_Eco", n

    def feedback(self, action, ack):
        g, w, _ = nodes(self.mu, self.sigma)
        d = interp(
            knots(),
            action.n1,
            False,
            action.mcs,
            field="width_db" if self.use_width else "db",
        )
        width = (
            interp(knots(), action.n1, False, action.mcs, field="width")
            if self.use_width
            else 1.0
        )
        snr = 10 ** ((g - d) / 10)
        c = 2 * np.log1p(snr) / LN2
        v = 2 * (1 - (1 + snr) ** -2) / LN2**2
        z = (action.n1 * c - action.caps[0] * 8) / (width * np.sqrt(action.n1 * v))
        lw = np.log(w) + log_ndtr(z if ack else -z)
        weights = np.exp(lw - logsumexp(lw))
        post = float(weights @ g)
        self.bias = float(
            np.clip(
                self.gamma_c * self.bias
                + self.gain * np.clip(post - self.mu, -0.75, 0.75),
                -18.0,
                3.0,
            )
        )
        self.mu = post
        self.var = max(self.floor**2, float(weights @ (g - post) ** 2))

    def select(self, hold_mse, remaining, n_data=952, idr=False, n_pilot=0):
        if self.mu is None or remaining < 0 or n_data < 16 or n_data % 8 or n_pilot < 0:
            raise ValueError("invalid planning input")
        _, w, _ = nodes(self.mu, self.sigma)
        phi = sum(self.gop_decay**i for i in range(remaining))
        dh = math.log(max(hold_mse, 1e-12))
        tables = {}
        best = single = None
        for mode, n1 in self.candidates(n_data):
            pair = mode.startswith("PLH")
            rescue = mode in ("IR", "PLH", "PLH_Eco")
            n2 = n_data - n1
            c = caps(n1)
            e, h = self.probs(n1, n_data)
            first = np.clip(e @ w, 0.0, 1.0)
            hold = (np.clip(h @ w, 0.0, first) if rescue else first)[:, None]
            second = first if rescue else np.zeros_like(first)
            base = np.zeros_like(hold)
            if pair:
                cd = caps(n2)
                ed, _ = self.probs(n2, n2)
                base = np.clip(
                    ((1 - e) * w) @ ed.T + (first[:, None] - hold), 0.0, 1 - hold
                )
                second = second + 1 - first
                if mode == "PLH_Eco":
                    base = np.broadcast_to(1 - hold, base.shape)
                    second = first
            used = n1 + n_pilot + second[:, None] * n2
            stages = ((1, 2, 3) if pair else (4, 3, 2, 1)) if idr else (1,)
            for stage in stages:
                cut = stage if pair else 0
                k = (4 if pair else stage) if idr else 2
                if (cut, k) not in tables:
                    y = source_table(idr, cut, k, self.area, self.header)
                    df, db = np.log(np.maximum(1e-12, y[:, 3:5] * self.alpha_D)).T
                    fb, fh = np.maximum(0.0, np.log(y[:, 7:9] / y[:, 6:7])).T
                    tables[cut, k] = (
                        1.04 * y[:, :3] * self.alpha_R,
                        df,
                        dh - df + phi * fh,
                        db - df + phi * fb,
                    )
                lengths, df, ah, ab = tables[cut, k]
                valid = c[:, None, None] >= lengths[:, int(pair)]
                if pair:
                    valid = valid & (cd[None, :, None] >= lengths[:, 2])
                cost = (
                    df
                    + hold[..., None] * ah
                    + base[..., None] * ab
                    + self.lambda_re / (n_data + n_pilot) * used[..., None]
                )
                cost = np.where(valid, cost, np.inf)
                i, j, l = map(int, np.unravel_index(cost.argmin(), cost.shape))
                val = float(cost[i, j, l])
                if not np.isfinite(val) or best and val >= best.cost:
                    continue
                best = Action(
                    mode,
                    n1 / n_data,
                    n1,
                    n2,
                    i,
                    j if pair else None,
                    (int(c[i]), int(cd[j])) if pair else (int(c[i]),),
                    l // 64,
                    l % 64,
                    cut,
                    val,
                    float(hold[i, 0]),
                    float(base[i, j]),
                    float(used[i, 0]),
                    float(first[i]),
                    k,
                    rescue,
                )
                if mode == "G0":
                    single = best
        if best is None:
            raise ValueError("no calibrated source fits grant")
        if single and self.sigma <= 0.5 and single.cost <= best.cost + 0.025:
            return single
        return best


if __name__ == "__main__":
    calibrate()
