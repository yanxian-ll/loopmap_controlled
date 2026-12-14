import torch
from torch import nn
from torch.nn import functional as F


class DualLinear(nn.Module):
    """Independently normalize the 32D descriptor and 9D rotation before projection."""

    def __init__(self, width):
        super().__init__()
        if width % 2:
            raise ValueError("Dual linear embedding requires an even width")
        self.descriptor = nn.Linear(32, width // 2)
        self.rotation = nn.Linear(9, width // 2)

    def forward(self, desc, matrix):
        return torch.cat(
            (
                self.descriptor(F.normalize(desc, dim=-1)),
                self.rotation(F.normalize(matrix, dim=-1)),
            ),
            dim=-1,
        )
