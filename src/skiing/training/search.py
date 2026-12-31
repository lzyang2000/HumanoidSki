"""Rank-based optimization of learned intent and output calibration."""

import torch


def paired_cost(loss: torch.Tensor) -> torch.Tensor:
    """Compare proposals on each common launch before averaging across launches."""
    # Each column has the same start and sensor noise across proposals.
    # A handful of early falls can otherwise dominate small technique gains
    # on all other starts. Retain some absolute cost to penalize large misses.
    if loss.ndim != 2 or loss.size(0) < 2 or not loss.size(1) or loss.size(1) % 8:
        raise ValueError("Expected multiple proposals and blocks of eight launches")
    scale = loss.std(0).clamp_min(1.0)
    relative = ((loss - loss.mean(0)) / scale).clamp(-2.5, 2.5)
    # Match the nominal, standard and doubled order in Batch.reset.
    weights = loss.new_tensor([0.4, 0.4, 1.3, 1.3, 1.3, 1.3, 1.0, 1.0])
    return (
        ((relative + 0.035 * loss).unflatten(1, (-1, 8)) * weights).flatten(1).mean(1)
    )


class Search:
    """Rank mirrored perturbations on common launch distributions."""

    def __init__(
        self,
        count: int,
        groups: int,
        dim: int,
        seed: int,
        device: str,
        elites: int | None = None,
    ):
        self.eye = torch.eye(dim, device=device)
        self.cov = self.eye.repeat(count, 1, 1)
        self.mean = torch.zeros(count, dim, device=device)
        self.path = torch.zeros_like(self.mean)
        self.random = torch.Generator(device=device).manual_seed(seed + 230)
        self.half = groups // 2 - 1
        k = groups // 5 if elites is None else elites
        w = torch.log((k + 0.5) / torch.arange(1, k + 1, device=device))
        self.weights = w / w.sum()

    def propose(self, scale: float) -> torch.Tensor:
        noise = torch.randn(
            (len(self.mean), self.half, self.mean.size(1)),
            device=self.mean.device,
            generator=self.random,
        )
        delta = noise @ torch.linalg.cholesky(self.cov).transpose(1, 2)
        self.changes = torch.cat((delta, -delta), 1)
        return torch.cat(
            (
                self.mean[:, None],
                self.mean[:, None] * 0,
                self.mean[:, None] + scale * self.changes,
            ),
            1,
        )

    def update(self, costs: torch.Tensor, scale: float) -> None:
        ids = costs[:, 2:].argsort(1)[:, : len(self.weights)]
        elite = self.changes.gather(
            1, ids[:, :, None].expand(-1, -1, self.mean.size(1))
        )
        step = (elite * self.weights[None, :, None]).sum(1)
        self.path = 0.76 * self.path + 0.65 * step
        cov = elite.transpose(1, 2) @ (elite * self.weights[None, :, None])
        self.cov = (
            0.933 * self.cov
            + 0.046 * cov
            + 0.016 * self.path[:, :, None] * self.path[:, None, :]
            + 0.005 * self.eye
        )
        self.cov *= (
            self.mean.size(1) / self.cov.diagonal(dim1=1, dim2=2).sum(1)[:, None, None]
        )
        self.mean += 0.84 * scale * step
