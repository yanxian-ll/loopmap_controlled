import torch
from torch import nn
from torch.nn import functional as F

from ..data.rotations import quaternion_to_matrix
from .attention import Block, DescriptorBlock
from .embedding import DualLinear

ARCHITECTURE = "dual-bias"


class MatrixToy(nn.Module):
    def __init__(self, width, heads, layers):
        super().__init__()
        self.d, self.L = width, layers
        self.fusion = None
        self.patch = DualLinear(width)
        self.camera = nn.Parameter(torch.randn(2, width) * 0.1)
        self.frame = nn.ModuleList(
            Block(width, heads, layer_scale=0.1) for _ in range(layers)
        )
        self.glob = nn.ModuleList(
            DescriptorBlock(width, heads, layer_scale=0.1) for _ in range(layers)
        )
        self.head = nn.Linear(2 * width, 9)

    @classmethod
    def from_config(cls, cfg):
        return cls(cfg["width"], cfg["heads"], cfg["layers"])

    def propagate(self, state, descriptors):
        b, n, t, d = state.shape
        for local, global_block in zip(self.frame, self.glob):
            frame = local(state.reshape(b * n, t, d)).reshape(b, n, t, d)
            tokens = frame.reshape(b, n * t, d)
            mixed = global_block(tokens, descriptors)
            state = mixed.reshape(b, n, t, d)
        return frame[:, :, 0], state

    def forward(self, x, ref, k=1):
        """Full unrolling with a single decode and loss on the last pass."""
        if k < 1 or (k > 1 and self.fusion is None):
            raise ValueError("Invalid loop count or missing fusion")
        for frame, state in self.iterate_latent(x, ref, k):
            pass
        return self.decode(frame, state)

    def iterate_latent(self, x, ref, k):
        matrices = quaternion_to_matrix(x[..., 32:]).flatten(-2)
        patches = self.patch(x[..., :32], matrices)
        # Camera tokens have zero matching bias. Reuse the same keys on every pass.
        descriptors = F.pad(F.normalize(x[..., :32], dim=-1), (0, 0, 1, 0)).flatten(1, 2)
        fixed = torch.cat((self.camera[ref.long()].unsqueeze(2), patches), 2)
        state = fixed
        for i in range(k):
            if i:
                with torch.autocast(x.device.type, enabled=False):
                    state = self.fusion(torch.cat((fixed.float(), state.float()), -1))
            frame, state = self.propagate(state, descriptors)
            yield frame, state

    def decode(self, frame, state):
        with torch.autocast(state.device.type, enabled=False):
            return self.head(torch.cat((frame.float(), state[:, :, 0].float()), -1))

    def enable_loop(self):
        self.fusion = nn.Linear(2 * self.d, self.d).to(self.camera.device)
        with torch.no_grad():
            self.fusion.weight.zero_()
            self.fusion.weight[:, : self.d].copy_(
                torch.eye(self.d, device=self.camera.device)
            )
            self.fusion.bias.zero_()

    def iterate(self, x, ref, k):
        """Decode every round for per-loop evaluation only."""
        for frame_camera, z in self.iterate_latent(x, ref, k):
            yield self.decode(frame_camera, z)
