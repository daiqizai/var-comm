"""Verify the frozen four-user F gate on independent Gaussian empty frames."""
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
REPORTS = HERE.parents[1] / "reports"
HISTORY = REPORTS / "inband_image_frontiers_20261128/activity"
SEED = 30113047
TRIALS = 1_000_000
CHUNK = 20_000
USERS = 4
NUM_DF, DEN_DF = 128, 256


def wilson(errors, total):
    z = 1.959963984540054
    p = errors / total
    adjust = 1 + z*z/total
    center = (p + z*z/(2*total)) / adjust
    half = z * math.sqrt(p*(1-p)/total + z*z/(4*total*total)) / adjust
    return [0. if errors == 0 else max(0., center-half),
            1. if errors == total else min(1., center+half)]


def describe(errors, total):
    return dict(false_frames=errors, frames=total, rate=errors/total, wilson_95=wilson(errors,total))


def per_signature_tail(t):
    # If U and V are independent Gamma(a,1), Gamma(b,1), then
    # U/(U+V) follows Beta(a,b). Its exact tail is a binomial lower tail.
    a, b = NUM_DF//2, DEN_DF//2
    n = a+b-1
    p = a*t/(b+a*t)
    return math.fsum(math.comb(n,k) * p**k * (1-p)**(n-k) for k in range(a))


def stationary_family_probability(t, nodes):
    # Conditional on the shared quiet energy V~Gamma(128,1), all four
    # signature energies are independent Gamma(64,1).
    a, b = NUM_DF//2, DEN_DF//2
    lo, hi = 20., 350.
    nodes_x, weights = np.polynomial.legendre.leggauss(nodes)
    v = lo+(hi-lo)*(nodes_x+1)/2
    z = a*t*v/b
    poisson_mass = np.exp(-z)
    tail = poisson_mass.copy()
    for j in range(1,a):
        poisson_mass *= z/j
        tail += poisson_mass
    density = np.exp((b-1)*np.log(v) - v - math.lgamma(b))
    integrand = density * (1 - (1 - np.clip(tail,0.,1.))**USERS)
    omitted_tail_chernoff = sum(math.exp(b*(1+math.log(x/b)-x/b)) for x in (lo,hi))
    return float((hi-lo)/2 * (weights @ integrand)), omitted_tail_chernoff


def check_archived_frames():
    prior = HISTORY / "mask_decisions.csv"
    followup = REPORTS / "inband_followup_20261129/access/frame_decisions.csv"
    methods = ("force_one", "allow_empty", "calibrated_F")

    def get_empty(path):
        pools = {}
        with path.open(encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                if int(row["mask"]) != 0:
                    continue
                key = (int(row["draw"]),int(row["group"]))
                pool = pools.setdefault(row["condition"],{})
                assert key not in pool
                pool[key] = tuple(int(row[name]) for name in methods)
        assert set(pools) == {"spread14","edge"}
        assert pools["edge"] == pools["spread14"]
        assert set(pools["edge"]) == {(s,g) for s in (1001,2002) for g in range(125)}
        return pools["edge"]

    population = get_empty(prior)
    assert population == get_empty(followup)
    return {name: describe(sum(m[i] != 0 for m in population.values()),len(population))
            for i,name in enumerate(methods)}


def main():
    registration = json.loads((HISTORY/"threshold.json").read_text(encoding="utf-8"))
    historical_mc = json.loads((HISTORY/"noise_only.json").read_text(encoding="utf-8"))
    assert registration["null_numerator_df"] == NUM_DF and registration["null_denominator_df"] == DEN_DF
    t = registration["threshold"]
    target = registration["public_false_alarm_family_target"]
    assert abs(per_signature_tail(t) - target/USERS) < 1e-12
    analytic, omission = stationary_family_probability(t,128)
    independent_check, _ = stationary_family_probability(t,192)
    assert abs(analytic-independent_check) < 1e-12 and omission < 1e-12
    assert analytic <= target
    rng = np.random.Generator(np.random.PCG64(SEED))
    false = 0
    individual = np.zeros(USERS,dtype=np.int64)
    for start in range(0,TRIALS,CHUNK):
        n = min(CHUNK, TRIALS-start)
        quiet = rng.chisquare(DEN_DF, n) / DEN_DF
        probes = rng.chisquare(NUM_DF,(n,USERS)) / NUM_DF
        hits = probes > t*quiet[:,None]
        false += int(hits.any(axis=1).sum())
        individual += hits.sum(axis=0)
    assert abs(false/TRIALS-analytic) < 5*math.sqrt(analytic*(1-analytic)/TRIALS)
    assert historical_mc["methods"][-1] == "calibrated_F" and historical_mc["frames"] == 20000
    files = [HISTORY/"threshold.json", HISTORY/"noise_only.json", HISTORY/"mask_decisions.csv",
             REPORTS/"inband_followup_20261129/access/frame_decisions.csv"]
    results = dict(
        scope="Frozen calibrated_F only. Family false alarm = one or more of four idle users declared on an empty frame.",
        assumptions="Independent proper complex Gaussian noise, orthonormal Walsh signatures, two RX antennas and 32 blocks. Each numerator combines 64 complex samples; one shared denominator combines 128 complex samples on two quiet signatures.",
        protocol=registration, per_signature_tail=per_signature_tail(t), bonferroni_upper=target,
        integration=dict(family_probability=analytic, quadrature_orders=(128,192), result_at_second_order=independent_check,
                         truncated_gamma_mass_upper_bound=omission),
        monte_carlo=dict(seed=SEED, generator="NumPy PCG64", batch_size=CHUNK,
                         by_user_false=individual.tolist(), **describe(false,TRIALS)),
        archived_noise_only=dict(independent_of_new_mc=True,
                                 **describe(historical_mc["false_frames"][-1],historical_mc["frames"])),
        archived_empty_air_frames=check_archived_frames(),
        deduplication="125 quartet indices x two channel seeds = 250 distinct empty waveforms; levels do not change a silent waveform. Historical replay confirmed identical decisions for both levels.",
        inputs_sha256={p.relative_to(REPORTS).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    )
    (HERE/"null_check.json").write_text(json.dumps(results,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print(json.dumps({k:results[k] for k in ("integration","monte_carlo","archived_empty_air_frames")}))


if __name__ == "__main__":
    main()
