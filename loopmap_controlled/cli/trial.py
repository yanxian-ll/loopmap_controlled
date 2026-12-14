"""Short runs without writing model weights, logs or evaluation files."""

from .train import execute


def main():
    execute(trial=True)
