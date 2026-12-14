"""Paired frozen-model topology experiments. No optimizers or checkpoint writes."""

import csv
import json
from contextlib import ExitStack
from dataclasses import asdict

import torch

from loopmap_controlled.data.ring import Dataset
from loopmap_controlled.simulation.graph import topology

from ..models.checkpoint import load_model
from ..simulation.runner import run_case


def run(a, cases, paths):
    torch.set_num_threads(4)
    if torch.device(a.device).type == "cuda" and any(paths.values()):
        torch.cuda.set_per_process_memory_fraction(0.2, torch.device(a.device))
    models = {
        n: load_model(path, a.device) if path else None
        for n, path in paths.items()
    }
    data = Dataset("cpu")
    a.out.mkdir(parents=True, exist_ok=False)
    (a.out / "manifest.json").write_text(
        json.dumps(
            {
                "args": vars(a),
                "weights": paths,
                "cases": [asdict(c) for c in cases.values()],
            },
            default=str,
            indent=2,
        )
    )
    with ExitStack() as stack:
        files = {
            n: stack.enter_context((a.out / f"{n}.csv").open("w"))
            for n in ["summary", "hops", "nodes"]
        }
        graphs = stack.enter_context((a.out / "graphs.jsonl").open("w"))
        writers = {}

        def write(name, row):
            if name not in writers:
                writers[name] = csv.DictWriter(files[name], fieldnames=row)
                writers[name].writeheader()
            writers[name].writerow(row)

        for c in cases.values():
            for seed in range(a.seed, a.seed + a.sets):
                top = topology(c, seed)
                print(
                    json.dumps(
                        dict(
                            case=c.name, seed=seed, edge_list=top[2].tolist(), **top[-1]
                        )
                    ),
                    file=graphs,
                    flush=True,
                )
                for name, model in models.items():
                    run_case(a, c, top, seed, data, name, model, write)
                    for f in files.values():
                        f.flush()
    if any(paths.values()) and torch.device(a.device).type == "cuda":
        print("peak MiB", torch.cuda.max_memory_allocated(a.device) / 2**20)
