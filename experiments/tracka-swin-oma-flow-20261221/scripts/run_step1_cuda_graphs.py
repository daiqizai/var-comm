"""Supplement eager latency after the main grid with matched CUDA Graph replay.

Run with CUDA_VISIBLE_DEVICES=1 after run_step1_v3_validation.py --stage eval.
The fixed-shape buffers stay on device. Both timings exclude TX, channel, graph
construction and host transfers. The graph comparison checks output parity for
each method, length and path. It never overwrites the eager timing measurements.
"""
import json
from pathlib import Path
import time

import numpy as np
import torch

import run_step1_v3_validation as run
from run_step1_v3_validation import v


def capture(fn):
    for _ in range(10):
        reference = fn()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        result = fn()
    graph.replay()
    torch.cuda.synchronize()
    ref = reference if isinstance(reference, tuple) else (reference,)
    values = result if isinstance(result, tuple) else (result,)
    torch.testing.assert_close(values, ref, rtol=1e-5, atol=1e-6)
    error = max(float((a-b).abs().max()) for a, b in zip(values, ref))
    # Retain both input closure and output buffers through the last replay.
    return graph, fn, result, error


def measure(methods, key, table):
    tags = list(methods)
    samples = {tag: [] for tag in tags}
    graphs = {tag: capture(fn) for tag, fn in methods.items()}
    for i in range(-10, 40):
        for j in range(len(tags)):
            tag = tags[(i+j) % len(tags)]
            graph = graphs[tag][0]
            torch.cuda.synchronize()
            start = time.perf_counter_ns()
            graph.replay()
            torch.cuda.synchronize()
            dt = (time.perf_counter_ns()-start)*1e-6
            if i >= 0:
                samples[tag].append(dt)
    for tag in tags:
        table[tag][key+"_ms"] = float(np.median(samples[tag]))
        table[tag][key+"_ms_p90"] = float(np.percentile(samples[tag], 90))
        table[tag][key+"_max_abs_error"] = graphs[tag][-1]


@torch.no_grad()
def benchmark(models, gpu):
    tags = ["LMMSE", "V2", v.HUA, v.FAST]
    result = dict(pre_run_gpu=gpu, source_sha256=v.sha(Path(__file__)), repeats=40,
                  warmup_replays=10, precision="FP32", lengths={},
                  protocol="Synchronized CUDA Graph replay, fixed on-device inputs and outputs, "
                           "including inverse scrambling where used. Rotating order, same process.")
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for nd in (252, 508, 1020):
            src = torch.randn(1, 16, nd, device=run.D, dtype=torch.complex64)
            methods = {}
            for tag in tags:
                torch.cuda.manual_seed(20261234+nd)
                methods[tag] = run.latency_functions(tag, models[tag], src)
            table = {tag: {} for tag in tags}
            for i, key in enumerate(("equalizer", "full_rx")):
                measure({tag: methods[tag][i] for tag in tags}, key, table)
            result["lengths"][str(nd)] = table
            print(nd, table, flush=True)
    torch.cuda.current_stream().wait_stream(stream)
    first = result["lengths"]["252"]
    result["beats_hua_252"] = first[v.FAST]["full_rx_ms"] < first[v.HUA]["full_rx_ms"]
    result["under_19_ms"] = first[v.FAST]["full_rx_ms"] < 19
    result["equalizer_1020_over_252"] = {
        tag: result["lengths"]["1020"][tag]["equalizer_ms"]/first[tag]["equalizer_ms"] for tag in tags}
    return result


def main():
    gpu = v.gpu_check()
    if gpu["utilization_pct"] > 5:
        raise RuntimeError("Wait for GPU 1 to be idle")
    original = v.sha(run.OUT)
    report = json.loads(run.OUT.read_text())
    if report["status"] != "COMPLETE" or report["source_sha256"] != run.identity():
        raise RuntimeError("A complete evaluation with matching sources is required")
    if "latency_cuda_graphs" in report:
        print(report["latency_cuda_graphs"])
        return
    check = {}
    models = run.load_models(check)
    # V2 otherwise constructs its constant slot indices from a Python list
    # inside forward. Keep the identical indices on device during capture.
    slots = torch.arange(4, device=run.D)
    def device_slots(module, args, kwargs):
        return args, dict(kwargs, slot_ids=slots)

    models["V2"].oma.register_forward_pre_hook(device_slots, with_kwargs=True)
    for name, row in check["checkpoints"].items():
        assert report["checkpoints"][name]["sha256"] == row["sha256"]
    report["latency_cuda_graphs"] = benchmark(models, gpu)
    if v.sha(run.OUT) != original:
        raise RuntimeError("Result file changed during the benchmark")
    run.save(report)


if __name__ == "__main__":
    main()
