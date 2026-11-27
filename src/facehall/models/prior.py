"""Prior-guided face SR: coarse SR → facial landmark heatmaps → fine SR (Phase 3).

The layout follows FSRNet (arXiv:1711.10703): a coarse SR network makes a first estimate, a
prior network estimates facial structure from it, and a fine network refines the coarse
estimate with that prior. Here:

- **coarse:** an SRResNet-v2 (``facehall.models.srresnet``), so it can start from a trained
  model of the same layout (``train.init`` with ``train.init_part: coarse``);
- **prior:** five landmark heatmaps (eye centres, nose tip, mouth corners: the CelebA points)
  at ``1 / heatmap_stride`` of the HR size, from a small stride-``heatmap_stride`` encoder of
  the coarse SR; FSRNet also uses parsing maps, which CelebA lacks;
- **fine:** an encoder of the coarse SR at half the HR size, joined with the heatmaps, residual
  blocks, and a ×2 upsampling to a correction that is added to the coarse SR. The correction's
  last layer starts at zero, so an untrained fine stage passes the coarse SR through.

``forward_train`` returns the fine SR with the coarse SR and the heatmaps, which the training
objective supervises (``facehall.train.objective``). ``forward`` returns the fine SR only and,
in eval mode, clamps it to [0, 1]: the model contract of ``facehall.models``, so evaluation,
export and the pipeline need nothing new.
"""

import torch
import torch.nn.functional as F
from torch import nn

from facehall.models.srresnet import ResidualBlock, SRResNet

POINTS = 5


class PriorSR(nn.Module):
    def __init__(
        self,
        scale: int,
        channels: int = 64,
        residual_blocks: int = 16,
        res_scale: float = 0.1,
        prior_channels: int = 64,
        prior_blocks: int = 4,
        fine_blocks: int = 8,
        heatmap_stride: int = 4,
    ) -> None:
        super().__init__()
        if min(prior_channels, prior_blocks, fine_blocks) < 1:
            raise ValueError("prior_channels, prior_blocks and fine_blocks must be positive")
        if heatmap_stride < 2 or heatmap_stride & (heatmap_stride - 1):
            raise ValueError(f"heatmap_stride must be a power of 2 from 2, got {heatmap_stride}")
        self.scale = scale
        self.heatmap_stride = heatmap_stride
        self.coarse = SRResNet(scale, channels, residual_blocks, res_scale, bicubic_skip=True)
        downs: list[nn.Module] = []
        width = 3
        for _ in range(heatmap_stride.bit_length() - 1):
            downs += [nn.Conv2d(width, prior_channels, 3, stride=2, padding=1), nn.ReLU(True)]
            width = prior_channels
        self.prior = nn.Sequential(
            *downs,
            *(ResidualBlock(prior_channels, res_scale) for _ in range(prior_blocks)),
            nn.Conv2d(prior_channels, POINTS, 1),
        )
        self.encode = nn.Sequential(
            nn.Conv2d(3, channels, 3, padding=1),
            nn.ReLU(True),
            nn.Conv2d(channels, channels, 3, stride=2, padding=1),
            nn.ReLU(True),
        )
        self.join = nn.Conv2d(channels + POINTS, channels, 1)
        self.refine = nn.Sequential(
            *(ResidualBlock(channels, res_scale) for _ in range(fine_blocks)),
            nn.Conv2d(channels, channels * 4, 3, padding=1),
            nn.PixelShuffle(2),
            nn.ReLU(True),
            nn.Conv2d(channels, 3, 3, padding=1),
        )
        # The correction starts at zero: before training, the fine SR equals the coarse SR, so a
        # coarse stage loaded from a trained model gives that model's output.
        last = self.refine[-1]
        assert isinstance(last, nn.Conv2d)
        nn.init.zeros_(last.weight)
        if last.bias is not None:
            nn.init.zeros_(last.bias)

    def forward_train(self, lr: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """The fine SR (not clamped) and ``{"coarse": …, "heatmaps": …}`` for the losses."""
        coarse = self.coarse.predict(lr)
        heatmaps = self.prior(coarse)
        features = self.encode(coarse)
        prior = F.interpolate(heatmaps, size=features.shape[-2:], mode="bilinear")
        joined = self.join(torch.cat([features, prior], dim=1))
        fine = coarse + self.refine(joined)
        return fine, {"coarse": coarse, "heatmaps": heatmaps}

    def forward(self, lr: torch.Tensor) -> torch.Tensor:
        sr, _ = self.forward_train(lr)
        return sr if self.training else sr.clamp(0.0, 1.0)
