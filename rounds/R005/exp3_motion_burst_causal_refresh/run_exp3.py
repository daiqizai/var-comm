"""Development-only entry point. All inputs and output directories are explicit."""
import argparse
import time
from pathlib import Path
import json
from protocol import D, HERE, np, screen, load_dev
from motion import train_stats, fit
from experiment import sample, simulate
from calibration import calibrate


def main():
    parser = argparse.ArgumentParser()
    for name in ("manifest", "culm", "raw"):
        parser.add_argument("--"+name, required=True, type=Path)
    args = parser.parse_args()
    if args.raw.name != "R005_exp3" or args.raw.parent.name != "raw_outputs":
        raise ValueError("Use the local experiment raw directory")
    started = time.process_time()
    groups, err = load_dev(args.manifest, args.culm)
    check = screen(groups, err)
    args.raw.mkdir(exist_ok=True)
    (args.raw/"screen.json").write_text(json.dumps(check))
    index = {}
    for j, (name, group) in enumerate(groups.items()):
        c = D[name]
        def rng(i, stream):
            return np.random.default_rng([D["seed"], j, i, stream])
        index[name] = list(group)
        stats = {u: train_stats(xs, c, rng(i, 0)) for i, (u, xs) in enumerate(group.items())}
        for i, (uid, tracks) in enumerate(group.items()):
            nl, ar = fit(stats, uid)
            raw = sample(tracks, c, rng(i, 1), ar)
            n = len(raw["A"])
            # Balanced cyclic derangements, random shifts independent of outcomes.
            raw["shift"] = rng(i, 2).permutation(np.arange(n) % 4+1)
            simulate(raw, c, nl, ar)
            raw.update(calibrate(tracks, c, rng(i, 3)))
            np.savez(args.raw/(uid+".npz"), **raw)
            print(name, uid, n, raw["eligible"], round(time.process_time()-started, 2), flush=True)
    (args.raw/"index.json").write_text(json.dumps(index))
    from report import summarize
    summarize(args.raw)
    (args.raw/"cpu_seconds.txt").write_text(str(time.process_time()-started))


if __name__ == "__main__":
    main()
