"""Appendix H five-set evaluation with independent seeds and per-hop output."""

import json
from pathlib import Path

from loopmap_controlled.data.ring import Dataset
from loopmap_controlled.evaluation.ring import evaluate
from loopmap_controlled.models.checkpoint import load_model
from loopmap_controlled.storage import dump


def run(a):
    model = load_model(a.weights, a.device)
    data = Dataset(a.device)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    (out / "evaluation.json").write_text(json.dumps(vars(a), default=str, indent=2))
    rows, hops = [], []
    for radius in a.radii:
        for test_set in range(a.sets):
            seed = 10000 + test_set + 100 * radius
            scores = evaluate(
                model,
                data,
                radius,
                a.loops if model.fusion else 1,
                a.samples,
                seed,
                a.batch,
            )
            for k, acc in enumerate(scores, 1):
                posed = int((acc[:, 0] >= 0.9).cumprod(0).sum())
                row = {
                    "layers": model.L,
                    "test_radius": radius,
                    "test_set": test_set,
                    "seed": seed,
                    "samples": a.samples,
                    "loop": k,
                    "radius_posed": posed,
                    "hop1_ring": acc[0, 0].item(),
                }
                rows.append(row)
                for i, (ring, view) in enumerate(acc.tolist(), 1):
                    hops.append(
                        dict(**row, hop=i, ring_accuracy=ring, view_accuracy=view)
                    )
            print(rows[-1], flush=True)
            dump(out / "summary.csv", rows)
            dump(out / "per_hop.csv", hops)
    if sorted(a.radii) == [32, 64]:
        from .figures import render_evaluation

        render_evaluation(out, model.fusion is not None)
