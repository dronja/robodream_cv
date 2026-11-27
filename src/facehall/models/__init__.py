"""Super-resolution models: (B, 3, h, w) in [0, 1] -> (B, 3, h * scale, w * scale) in [0, 1].

Phase 1 baselines (``docs/PROJECT.md`` §9): ``bicubic`` and the 1:1 ports of the legacy ``fnet``
and ``cnet``. Phase 3: ``srresnet`` (SRResNet-v2: no BatchNorm, residual scaling) and ``prior``
(coarse SR → landmark heatmaps → fine SR). Models are built from a ``ModelConfig``
(``configs/model/*.yaml``).
"""

from dataclasses import dataclass

from omegaconf import MISSING
from torch import nn

from facehall.models.bicubic import Bicubic
from facehall.models.cnet import CNet
from facehall.models.fnet import FNet
from facehall.models.prior import PriorSR
from facehall.models.srresnet import SRResNet

MODELS = ("bicubic", "fnet", "cnet", "srresnet", "prior")


@dataclass
class ModelConfig:
    name: str = MISSING  # one of MODELS
    channels: int = 64  # fnet, cnet, srresnet
    residual_blocks: int = 5  # fnet, srresnet; prior: of its coarse SRResNet-v2
    res_scale: float = 0.1  # srresnet, prior: scale of each residual branch
    bicubic_skip: bool = True  # srresnet: add the bicubic upsampling of the input
    prior_channels: int = 64  # prior: width of the heatmap network
    prior_blocks: int = 4  # prior: residual blocks of the heatmap network
    fine_blocks: int = 8  # prior: residual blocks of the fine network
    heatmap_stride: int = 4  # prior: HR pixels per heatmap pixel


def coarse_config(config: ModelConfig) -> ModelConfig:
    """The ``srresnet`` config of a ``prior`` model's coarse stage (for ``train.init_part``)."""
    return ModelConfig(
        name="srresnet",
        channels=config.channels,
        residual_blocks=config.residual_blocks,
        res_scale=config.res_scale,
        bicubic_skip=True,
    )


def build_model(config: ModelConfig, scale: int, lr_size: int) -> nn.Module:
    """Build the model named in ``config`` for ``scale`` and LR crops of side ``lr_size``."""
    if config.name == "bicubic":
        return Bicubic(scale)
    if config.name == "fnet":
        return FNet(scale, channels=config.channels, residual_blocks=config.residual_blocks)
    if config.name == "cnet":
        return CNet(scale, lr_size, channels=config.channels)
    if config.name == "srresnet":
        return SRResNet(
            scale,
            channels=config.channels,
            residual_blocks=config.residual_blocks,
            res_scale=config.res_scale,
            bicubic_skip=config.bicubic_skip,
        )
    if config.name == "prior":
        return PriorSR(
            scale,
            channels=config.channels,
            residual_blocks=config.residual_blocks,
            res_scale=config.res_scale,
            prior_channels=config.prior_channels,
            prior_blocks=config.prior_blocks,
            fine_blocks=config.fine_blocks,
            heatmap_stride=config.heatmap_stride,
        )
    raise ValueError(f"unknown model {config.name!r}; expected one of {MODELS}")


def count_parameters(model: nn.Module) -> int:
    """Number of trainable parameters (Keras "Trainable params")."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


__all__ = [
    "MODELS",
    "Bicubic",
    "CNet",
    "FNet",
    "ModelConfig",
    "PriorSR",
    "SRResNet",
    "build_model",
    "coarse_config",
    "count_parameters",
]
