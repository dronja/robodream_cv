"""Losses of the prior-guided model (``facehall.models.prior``, Phase 3).

- **Heatmaps:** the mean squared error between the predicted landmark heatmaps and Gaussians
  (peak 1, ``sigma`` heatmap pixels) at the annotated landmarks of the HR crop.
- **Facial components:** the L1 error of SR against HR inside boxes around the two eyes and
  the mouth, placed by the annotated landmarks and resampled to a fixed size, so each component
  weighs the same whatever its size in the crop. Box sizes are in interocular distances.

Landmarks are (B, 5, 2) in the HR crop's pixel-centre coordinates (eye centres, nose tip, mouth
corners), as ``AlignedFaces`` returns them.
"""

import torch
import torch.nn.functional as F
from torchvision.ops import roi_align


def heatmap_targets(landmarks: torch.Tensor, size: int, stride: int, sigma: float) -> torch.Tensor:
    """(B, 5, size / stride, size / stride) Gaussians at ``landmarks``, peak 1."""
    side = size // stride
    grid = torch.arange(side, dtype=torch.float32, device=landmarks.device)
    centres = (landmarks.float() + 0.5) / stride - 0.5  # heatmap pixel-centre coordinates
    dx = grid.view(1, 1, 1, side) - centres[..., 0, None, None]
    dy = grid.view(1, 1, side, 1) - centres[..., 1, None, None]
    return torch.exp(-(dx.square() + dy.square()) / (2.0 * sigma * sigma))


def heatmap_loss(
    heatmaps: torch.Tensor, landmarks: torch.Tensor, size: int, sigma: float
) -> torch.Tensor:
    """MSE of predicted heatmaps against Gaussians at the landmarks; ``size``: the HR size."""
    stride = size // heatmaps.shape[-1]
    return F.mse_loss(heatmaps.float(), heatmap_targets(landmarks, size, stride, sigma))


def component_boxes(
    landmarks: torch.Tensor, eye: float, mouth_width: float, mouth_height: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """``roi_align`` boxes (K, 5) of the eyes and of the mouths, in continuous coordinates."""
    points = landmarks.float()
    batch = torch.arange(len(points), dtype=torch.float32, device=points.device)
    distance = (points[:, 0] - points[:, 1]).norm(dim=1)

    def boxes(centre: torch.Tensor, width: torch.Tensor, height: torch.Tensor) -> torch.Tensor:
        corner = centre + 0.5  # pixel centres -> continuous coordinates (pixel i spans [i, i+1))
        return torch.stack(
            [
                batch,
                corner[:, 0] - width / 2,
                corner[:, 1] - height / 2,
                corner[:, 0] + width / 2,
                corner[:, 1] + height / 2,
            ],
            dim=1,
        )

    side = eye * distance
    eyes = torch.cat([boxes(points[:, 0], side, side), boxes(points[:, 1], side, side)])
    mouth = boxes(
        (points[:, 3] + points[:, 4]) / 2, mouth_width * distance, mouth_height * distance
    )
    return eyes, mouth


def component_loss(
    sr: torch.Tensor,
    hr: torch.Tensor,
    landmarks: torch.Tensor,
    *,
    eye: float,
    mouth_width: float,
    mouth_height: float,
    resolution: int = 16,
) -> torch.Tensor:
    """Mean L1 of SR against HR over the eye and mouth boxes, each resampled to a fixed size
    (``resolution`` square for an eye, ``resolution`` by twice that for the mouth)."""
    eyes, mouth = component_boxes(landmarks, eye, mouth_width, mouth_height)
    sr, hr = sr.float(), hr.float()
    loss = torch.zeros((), device=sr.device)
    for boxes, shape in ((eyes, (resolution, resolution)), (mouth, (resolution, 2 * resolution))):
        crops = [roi_align(image, boxes, shape, aligned=True) for image in (sr, hr)]
        loss = loss + F.l1_loss(crops[0], crops[1])
    return loss / 2
