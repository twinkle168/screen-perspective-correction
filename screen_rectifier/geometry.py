from __future__ import annotations

import cv2
import numpy as np


def order_quad(points: np.ndarray) -> np.ndarray:
    """Return four points in TL, TR, BR, BL order."""
    points = np.asarray(points, dtype=np.float32).reshape(-1, 2)
    if points.shape != (4, 2):
        raise ValueError(f"Expected four 2-D points, got shape {points.shape}")

    center = points.mean(axis=0)
    angles = np.arctan2(points[:, 1] - center[1], points[:, 0] - center[0])
    ordered = points[np.argsort(angles)]

    start = int(np.argmin(ordered[:, 0] + ordered[:, 1]))
    ordered = np.roll(ordered, -start, axis=0)

    # A clockwise/anticlockwise contour can start at any corner. Ensure the
    # first edge points towards the right before assigning semantic names.
    if ordered[1, 0] < ordered[0, 0]:
        ordered = ordered[::-1]
    return ordered.astype(np.float32)


def signed_polygon_area(points: np.ndarray) -> float:
    x = points[:, 0]
    y = points[:, 1]
    return float(0.5 * np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def is_convex_quad(points: np.ndarray) -> bool:
    points = np.asarray(points, dtype=np.float32).reshape(-1, 2)
    if points.shape != (4, 2):
        return False
    hull = cv2.convexHull(points)
    return len(hull) == 4 and cv2.contourArea(hull) > 0


def side_lengths(points: np.ndarray) -> np.ndarray:
    return np.linalg.norm(np.roll(points, -1, axis=0) - points, axis=1)


def warp_screen(
    image: np.ndarray,
    source_quad: np.ndarray,
    target_aspect: float = 4.0 / 3.0,
    long_edge: int = 1600,
    supersample: int = 2,
) -> tuple[np.ndarray, np.ndarray]:
    """Rectify a quadrilateral with one planar projective transformation.

    OpenCV's perspective transform is a homography. For a planar object this
    is the image-space result of a 3-D pinhole-camera projection, so it models
    rotation, translation, non-uniform scale, shear, and perspective at once.
    """
    src = order_quad(source_quad)
    if not is_convex_quad(src):
        raise ValueError("Detected screen polygon is not a convex quadrilateral")

    aspect = float(target_aspect)
    if not np.isfinite(aspect) or aspect <= 0:
        raise ValueError("target_aspect must be a positive finite number")

    if aspect >= 1.0:
        target_width = int(long_edge)
        target_height = max(1, int(round(target_width / aspect)))
    else:
        target_height = int(long_edge)
        target_width = max(1, int(round(target_height * aspect)))

    ss_width = target_width * max(1, int(supersample))
    ss_height = target_height * max(1, int(supersample))
    dst = np.array(
        [
            [0.0, 0.0],
            [ss_width - 1.0, 0.0],
            [ss_width - 1.0, ss_height - 1.0],
            [0.0, ss_height - 1.0],
        ],
        dtype=np.float32,
    )

    homography = cv2.getPerspectiveTransform(src, dst)
    sampled = cv2.warpPerspective(
        image,
        homography,
        (ss_width, ss_height),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )
    if supersample > 1:
        sampled = cv2.resize(
            sampled,
            (target_width, target_height),
            interpolation=cv2.INTER_AREA,
        )
    return sampled, homography

