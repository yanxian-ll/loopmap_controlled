"""Publish the generated ring figure and table in the repository README."""

import argparse
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def publish(root):
    table = (root / "ring_results.md").read_text()
    image = (root / "ring_results.png").read_bytes()
    readme = REPO / "README.md"
    text = readme.read_text()
    start, end = "<!-- ring-results:start -->", "<!-- ring-results:end -->"
    i = text.index(start) + len(start)
    j = text.index(end, i)
    (REPO / "assets/figures/ring_results.png").write_bytes(image)
    readme.write_text(text[:i] + "\n\n" + table + "\n" + text[j:])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument(
        "--watch",
        action="store_true",
        help="Refresh after each evaluation until all five stages finish",
    )
    args = parser.parse_args()
    report = args.root / "ring_results.md"
    last = None
    while True:
        done = all(
            (args.root / name / "DONE").exists()
            for name in ("single_L2", "single_L4", "single_L8", "single_L16", "loop_L4")
        )
        if not args.watch or (report.exists() and report.stat().st_mtime_ns != last):
            last = report.stat().st_mtime_ns
            publish(args.root)
            print("Updated README from", report, flush=True)
        if not args.watch or done:
            break
        time.sleep(60)
