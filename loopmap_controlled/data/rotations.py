import torch


def normalize_quaternion(q):
    """Unit wxyz quaternion; use identity for numerically zero input."""
    q = q.float()
    norm = torch.linalg.vector_norm(q, dim=-1, keepdim=True)
    identity = torch.zeros_like(q)
    identity[..., 0] = 1.0
    return torch.where(norm > 1e-8, q / norm.clamp_min(1e-8), identity)


def quaternion_to_matrix(q):
    """wxyz to SO(3), used by the geometry oracle."""
    w, x, y, z = normalize_quaternion(q).unbind(-1)
    return torch.stack(
        (
            1 - 2 * (y * y + z * z),
            2 * (x * y - w * z),
            2 * (x * z + w * y),
            2 * (x * y + w * z),
            1 - 2 * (x * x + z * z),
            2 * (y * z - w * x),
            2 * (x * z - w * y),
            2 * (y * z + w * x),
            1 - 2 * (x * x + y * y),
        ),
        dim=-1,
    ).reshape(*q.shape[:-1], 3, 3)
