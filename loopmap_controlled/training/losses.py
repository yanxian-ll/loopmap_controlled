from torch.nn import functional as F


def pose_loss(pred, labels, ref, rotations, batch_size, objective="matrix"):
    """Return this microbatch's contribution to the full batch mean."""
    pred = pred.float()
    if objective == "matrix":
        per_view = (pred - rotations[labels].flatten(-2)).square().sum(-1) / 3
    elif objective == "group-ce":
        logits = pred @ rotations.flatten(1).T
        per_view = F.cross_entropy(logits.transpose(1, 2), labels, reduction="none")
    else:
        raise ValueError(objective)
    return (per_view * ~ref).sum() / (batch_size * (labels.shape[1] - 1))
