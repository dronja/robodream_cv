"""Apparent skin tone of the evaluated people: the Individual Typology Angle (Phase 3, D43).

CelebA has no skin-tone annotation (`Pale_Skin` is one binary attribute), so evaluation
estimates one from the HR crops. The estimate is coarse; it is used to split the results into
subgroups, never to describe a person.

- **Per image:** the ITA, ``atan2(L* - 50, b*)`` in degrees, of the median CIELAB colour of two
  cheek patches. Each patch is a square of side about ``2 * size`` interocular distances,
  centred ``position`` of the way from an eye centre to the mouth corner below it (CelebA
  landmarks carried into the crop). Higher ITA means lighter skin. Images whose cheek colour is
  nearly grey (chroma below ``min_chroma``) or not yellowish (b* <= 0) get no ITA.
- **Per person:** the median ITA of the person's images in the evaluated split. One photo
  depends mostly on its lighting, white balance, make-up and tan; the median over a person's
  photos is much more stable (``DECISIONS.md``, D43).
- **Groups:** the person's median ITA against ``bounds`` (degrees, descending). The default
  bounds 41 and 10 merge the six ITA classes of Chardon et al. (1991) in pairs: very light and
  light (above 41), intermediate and tan (10 to 41), brown and dark (10 or less). The classes
  were defined for colorimeter readings of skin, not for photos, so the groups are relative
  ("lighter", "darker") rather than calibrated skin types. A person without any image with an
  ITA is in no group.
"""

from collections.abc import Sequence

import cv2
import numpy as np
import numpy.typing as npt
import torch

from facehall.eval.landmarks import interocular, to_pixels

UNKNOWN = -1


def cheek_colour(
    image: npt.NDArray[np.uint8], landmarks: npt.NDArray[np.float64], position: float, size: float
) -> npt.NDArray[np.float64]:
    """Median CIELAB (L* in [0, 100], a*, b*) of the two cheek patches of an RGB uint8 image."""
    lab = cv2.cvtColor(image.astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)
    height, width = lab.shape[:2]
    half = max(1, round(size * float(interocular(landmarks[None])[0])))
    pixels = []
    for eye, mouth in ((0, 3), (1, 4)):
        x, y = np.rint(landmarks[eye] + position * (landmarks[mouth] - landmarks[eye])).astype(int)
        patch = lab[
            max(0, y - half) : min(height, y + half + 1),
            max(0, x - half) : min(width, x + half + 1),
        ]
        pixels.append(patch.reshape(-1, 3))
    inside = np.concatenate(pixels)
    if not len(inside):  # both patches outside the image
        return np.full(3, np.nan)
    colour: npt.NDArray[np.float64] = np.median(inside, axis=0).astype(np.float64)
    return colour


def ita(lab: npt.ArrayLike, min_chroma: float) -> npt.NDArray[np.float64]:
    """ITA in degrees of (N, 3) CIELAB colours; NaN for nearly grey or non-yellowish ones."""
    colours = np.asarray(lab, dtype=np.float64).reshape(-1, 3)
    lightness, a, b = colours.T
    valid = (np.hypot(a, b) >= min_chroma) & (b > 0)
    angle: npt.NDArray[np.float64] = np.where(
        valid, np.degrees(np.arctan2(lightness - 50.0, b)), np.nan
    )
    return angle


def crop_ita(
    images: torch.Tensor,
    landmarks: npt.ArrayLike,
    *,
    position: float,
    size: float,
    min_chroma: float,
) -> npt.NDArray[np.float64]:
    """Per-image ITA of (B, 3, H, W) crops in [0, 1] with their (B, 5, 2) landmarks."""
    points = np.asarray(landmarks, dtype=np.float64)
    colours = [
        cheek_colour(image, points[row], position, size)
        for row, image in enumerate(to_pixels(images))
    ]
    return ita(np.stack(colours) if colours else np.zeros((0, 3)), min_chroma)


def person_ita(values: npt.ArrayLike, identity: npt.ArrayLike) -> npt.NDArray[np.float64]:
    """Per image: the median ITA of all images of its person, NaN values left out."""
    angles = np.asarray(values, dtype=np.float64)
    people = np.asarray(identity)
    result = np.full(len(angles), np.nan)
    for person in np.unique(people):
        rows = people == person
        kept = angles[rows][np.isfinite(angles[rows])]
        if len(kept):
            result[rows] = np.median(kept)
    return result


def tone_groups(values: npt.ArrayLike, bounds: Sequence[float]) -> npt.NDArray[np.int64]:
    """Group of each ITA against descending ``bounds``: 0 above the first bound, then 1, …;
    ``UNKNOWN`` for NaN. A value equal to a bound falls in the group below it (darker)."""
    angles = np.asarray(values, dtype=np.float64)
    groups = np.full(len(angles), UNKNOWN, dtype=np.int64)
    known = np.isfinite(angles)
    groups[known] = np.sum(angles[known, None] <= np.asarray(bounds, dtype=np.float64), axis=1)
    return groups


def group_names(bounds: Sequence[float]) -> list[str]:
    """Subset names of the groups, lightest first: ``ita_above_41``, ``ita_10_to_41``, …"""

    def number(value: float) -> str:
        return f"{value:g}".replace("-", "minus_")

    edges = [number(b) for b in bounds]
    names = [f"ita_above_{edges[0]}"]
    names += [f"ita_{low}_to_{high}" for high, low in zip(edges, edges[1:], strict=False)]
    names.append(f"ita_{edges[-1]}_or_below")
    return names
