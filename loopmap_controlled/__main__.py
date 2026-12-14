"""Entry point for the controlled LoopMap experiments."""

import sys
from importlib import import_module

COMMANDS = {
    "resume": "Resume a run from its latest training state",
    "train": "Train and save one model",
    "trial": "Train in memory, without saving artifacts",
    "evaluate": "Evaluate a checkpoint on rings",
    "diagnose": "Measure per-hop errors and descriptor interventions",
    "matching": "Break descriptor pairings and evaluate one-hop performance",
    "simulate": "Evaluate synthetic topologies",
    "plot": "Plot a saved topology experiment",
}


def main():
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
        print("python -m loopmap_controlled COMMAND [options]\n")
        for key, description in COMMANDS.items():
            print(f"  {key:12} {description}")
        return
    command = sys.argv.pop(1)
    if command not in COMMANDS:
        raise SystemExit(f"Unknown command {command}. Use --help.")
    sys.argv[0] = f"python -m loopmap_controlled {command}"
    import_module(f".cli.{command}", package=__package__).main()


if __name__ == "__main__":
    main()
