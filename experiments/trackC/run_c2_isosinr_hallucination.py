"""Study C2. Reuse C1 checkpoints without any receiver adaptation."""
import argparse
import time

import numpy as np
import torch

from trackC_adardp import DOMAINS, Run, save_npz, setup
from trackC_adardp.channels import CHANNEL_SEEDS, VARIANTS
from trackC_adardp.endpoints import Engine, blend, grid_costs, stream
from trackC_adardp.gates import load_gates
from trackC_adardp.matching import contrast
from run_c1_context_gates import evaluate, gate_maps, header


@torch.no_grad()
def plates(engine, fits):
    run = engine.run
    path = run.cache("visual_plates", "npz")
    if path.exists():
        return path.name
    arrays = {}
    for name in ("kodak512", "openimages512"):
        for scene in ("ofdm_inhomog", "phase_hallucination"):
            prefix = name+"_"+scene+"_"
            if scene == "ofdm_inhomog":
                data = engine.endpoints(name, name+"_ofdm_inhomog", CHANNEL_SEEDS[scene])
            else:
                data = engine.endpoints(name, name+"_phase35", CHANNEL_SEEDS["c2"], "phase_sweep", deg=35)
            b = next(stream(data))
            del data
            for k in ("x", "mu", "g", "fid", "gen", "csi", "sinr", "diag", "phase", "amplitude"):
                arrays[prefix+k] = b[k].cpu().numpy()
            for domain in DOMAINS:
                costs, _ = grid_costs(engine.vae, engine.ev, b, domain, run.grid, scalar=False)
                levels = b["x"].new_tensor(run.lams)
                maps = [m for _, m in gate_maps(b, domain, fits[domain], costs, levels, run.grid)]
                for j, label in ((2, "global"), (3, "img"), (4, "chan"), (5, "eff"),
                                 (6, "full"), (7, "wave2"), (8, "oracle")):
                    field = prefix+domain+"_"+label
                    alpha = torch.stack([m[j] for m in maps]).mean(0)
                    arrays[field+"_alpha"] = alpha.cpu().numpy()
                    index = run.lams.index(0.75)
                    y = blend(engine.vae, b, domain, alpha[:, index:index+1])
                    arrays[field+"_rgb"] = y.cpu().numpy()
                    arrays[field+"_abs_error"] = (y-b["x"]).abs().mean(1).cpu().numpy()
    save_npz(path, **arrays, lambdas=run.lams, rgb_lambda=0.75,
             openimages=engine.source("openimages512")[2][:len(b["x"])])
    return path.name


def main(smoke):
    start = time.monotonic()
    setup()
    run = Run(smoke)
    engine = Engine(run)
    fits = {d: load_gates(run, d) for d in DOMAINS}
    result = header(engine)
    result.update(natural={}, surgical={})
    for name in (["coco120"] if smoke else ["coco120","test150","kodak512"]):
        def evaluate_link(key, mode, **kwargs):
            data = engine.endpoints(name, key, CHANNEL_SEEDS["c2"], mode, **kwargs)
            scores, row = evaluate(engine, data, key, fits)
            result["cells"][key] = dict(mode=mode, settings=kwargs, **row)
            return data["sinr"].numpy(), scores

        for db in ([3.] if smoke else [0., 1.5, 3., 5.]):
            pair = f"{name}_iso{db}"
            thermal, csi = pair+"_T", pair+"_C"
            st, t = evaluate_link(thermal, "natural_isosinr", mean_sinr_db=db, err_db=-28.)
            sc, c = evaluate_link(csi, "natural_isosinr", mean_sinr_db=db,
                                  err_db=-7. if db == 5 else -5.)
            assert np.array_equal(st, sc)
            # The empirical CDFs are identical at every point, including ties.
            result["natural"][pair] = dict(ks=0., max_abs=float(abs(sc-st).max()),
                                           thermal=thermal, csi=csi,
                                           c_minus_t={d: contrast(t[d], c[d]) for d in DOMAINS})
            run.progress("c2", result)
        # T and Full are algebraically and numerically the natural 3 dB pair.
        # Keep explicit aliases to their paired arrays to avoid duplicate inference.
        surgical = {"Regime-T": name+"_iso3.0_T", "Regime-C-Full": name+"_iso3.0_C"}
        for variant in VARIANTS[1:3]:
            key = name+"_"+variant
            evaluate_link(key, "surgical_Mechanism", variant=variant)
            surgical[variant] = key
        for deg in ([0,35] if smoke else [0,10,20,35,50]):
            key = f"{name}_phase{deg}"
            evaluate_link(key, "phase_sweep", deg=deg)
            surgical[f"phase{deg}"] = key
        result["surgical"][name] = surgical
        run.progress("c2", result)
    result["visual_plates"] = plates(engine, fits)
    run.finish("c2", result)
    print("C2 seconds", time.monotonic()-start)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    main(parser.parse_args().smoke)
