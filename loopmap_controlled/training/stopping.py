"""Stopping rules use the training-size ring only. Hold out the 129-view ring."""

from dataclasses import dataclass


@dataclass
class EarlyStop:
    target: int | None = None
    patience: int | None = None
    best: int = -1
    stale: int = 0

    def update(self, radius):
        if radius > self.best:
            self.best, self.stale = radius, 0
        else:
            self.stale += 1
        if self.target is not None and radius >= self.target:
            return "target-radius"
        if self.patience is not None and self.stale >= self.patience:
            return "patience"
        return None
