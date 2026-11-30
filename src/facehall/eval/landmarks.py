"""Landmark error of SR against HR: the NME of five facial landmarks (Phase 3, D42).

The YuNet detector (D31) finds the five landmarks (eyes, nose tip, mouth corners) in the SR crop
and in the HR crop. Per image, the NME is the mean distance between the matching points,
divided by the interocular distance: the distance between the two annotated eye centres in the HR
crop (CelebA landmarks, carried into the crop by its alignment). Lower is better; 0.1 means the
points moved by a tenth of the eye distance on average.

- **Reference:** YuNet's points on HR, not the CelebA annotations. YuNet places its points by
  its own convention (``facehall.align.detect``), about 0.09 of the eye distance away from the
  CelebA ones on HR crops. Against HR detections that offset cancels, so the NME measures how far
  the SR moved the facial features as the detector sees them. It is not the absolute accuracy
  of a landmark model.
- **Which detection:** the one whose landmarks lie closest, on average, to where the landmarks
  of an aligned crop belong (the crop template), so another face in the background is not taken.
- **No face found** in SR or HR: the image has no NME (NaN). ``missing`` in ``metrics.json``
  counts such images per subset; the mean is over the others.
"""

from collections.abc import Callable

import numpy as np
import numpy.typing as npt
import torch

from facehall.align import Face
from facehall.align.similarity import Points

Detect = Callable[[npt.NDArray[np.uint8]], list[Face]]


def to_pixels(images: torch.Tensor) -> npt.NDArray[np.uint8]:
    """(B, 3, H, W) in [0, 1] -> (B, H, W, 3) uint8, rounded like a saved image."""
    pixels: npt.NDArray[np.uint8] = (
        (images.detach().clamp(0, 1) * 255.0).round().byte().permute(0, 2, 3, 1).cpu().numpy()
    )
    return pixels


def interocular(landmarks: npt.ArrayLike) -> npt.NDArray[np.float64]:
    """Distance between the two eye centres (points 0 and 1) of (N, 5, 2) landmarks."""
    points = np.asarray(landmarks, dtype=np.float64)
    distance: npt.NDArray[np.float64] = np.linalg.norm(points[:, 0] - points[:, 1], axis=1)
    return distance


def nme(
    found: npt.ArrayLike, reference: npt.ArrayLike, distance: npt.ArrayLike
) -> npt.NDArray[np.float64]:
    """Mean point distance of (N, 5, 2) landmarks over ``distance``; NaN where any is NaN."""
    error = np.linalg.norm(np.asarray(found) - np.asarray(reference), axis=2).mean(axis=1)
    result: npt.NDArray[np.float64] = error / np.asarray(distance, dtype=np.float64)
    return result


class LandmarkError:
    """The NME of the landmarks ``detect`` finds in SR against those it finds in HR.

    ``template`` is the crop template (normalized coordinates) and ``size`` the crop size; they
    say where the landmarks of an aligned face lie, which picks the detection to use.
    """

    def __init__(self, detect: Detect, template: Points, size: int) -> None:
        self.detect = detect
        self.expected: Points = np.asarray(template, dtype=np.float64) * size - 0.5

    def find(self, images: torch.Tensor) -> npt.NDArray[np.float64]:
        """(B, 5, 2) landmarks in pixel-centre coordinates of each crop; NaN without a face."""
        result = np.full((len(images), 5, 2), np.nan)
        for row, image in enumerate(to_pixels(images)):
            faces = self.detect(np.ascontiguousarray(image))
            if faces:
                result[row] = min(faces, key=self.distance).landmarks
        return result

    def distance(self, face: Face) -> float:
        return float(np.linalg.norm(face.landmarks - self.expected, axis=1).mean())

    def __call__(
        self, sr: torch.Tensor, hr: torch.Tensor, distance: npt.ArrayLike
    ) -> npt.NDArray[np.float64]:
        """Per-image NME of SR against HR; ``distance``: the interocular distance per image."""
        return nme(self.find(sr), self.find(hr), distance)
