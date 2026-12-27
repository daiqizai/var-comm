## Reproduction and files

From `tracks/track4_aliasbit`, use the supplied wrapper for every Python invocation. It sets the requested offline environment, GPU 0 and the frozen visual interpreter. In a clean Track 4 directory run the following commands in order.

```bash
bash run.sh data.py
bash run.sh validate.py
bash run.sh networks.py
bash run.sh part4a_theory_and_cut.py
bash run.sh diagnostics.py
bash run.sh tune.py
bash run.sh tests.py
bash run.sh run_track4_aliasbit.py
bash run.sh source_check.py
bash run.sh summarize.py
bash run.sh audit.py
bash run.sh report_tables.py
```

The cache, model checkpoints, full graphs, cut labels, dev sweep and per-image observations are local to Track 4. Existing extraction shards, base checkpoints and complete raw evaluation cells are reused. To change seeds or methods, use a clean copy to avoid mixing runs. The network seed sequence starts at 73, graph sampling uses 916, tuning noise uses 928 plus B, and evaluation noise uses 16000 + 100B + SNR. cuDNN algorithm selection and mixed precision may introduce small run-to-run differences. The report generator combines the protocol, human interpretation in findings.md and tables computed from the JSON. The interpretation describes this run.

The JSON at `../../results/track4_aliasbit.json` contains graph and power diagnostics, per-dataset/SNR cells, sweep averages and paired comparisons. The files in `raw/` contain eight arrays in COCO, Kodak and ImageNet order, with one value per image for seven metrics and transmitted power. Latent-only copies are in `latent/`. Case tags use the variable names in run_track4_aliasbit.py.
