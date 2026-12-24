from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np

from geometry import is_convex_quad, order_quad, side_lengths


@dataclass
class ScreenCandidate:
    quad: np.ndarray
    score: float
    source: str
    area_ratio: float
    rectangularity: float
    brightness: float
    border_contrast: float


@dataclass
class DetectionResult:
    quad: np.ndarray
    score: float
    source: str
    process_scale: float
    candidates: list[ScreenCandidate]
    masks: dict[str, np.ndarray]


def _resize_for_detection(
    image: np.ndarray, max_dimension: int
) -> tuple[np.ndarray, float]:
    height, width = image.shape[:2]
    longest = max(height, width)
    scale = min(1.0, float(max_dimension) / float(longest))
    if scale == 1.0:
        return image.copy(), 1.0
    resized = cv2.resize(
        image,
        None,
        fx=scale,
        fy=scale,
        interpolation=cv2.INTER_AREA,
    )
    return resized, scale


def _auto_canny(gray: np.ndarray) -> np.ndarray:
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    median = float(np.median(blurred))
    lower = int(max(0, 0.60 * median))
    upper = int(min(255, 1.40 * median))
    if upper <= lower:
        lower, upper = 40, 120
    return cv2.Canny(blurred, lower, upper, L2gradient=True)


def _build_masks(image: np.ndarray) -> dict[str, np.ndarray]:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)

    edges = _auto_canny(enhanced)
    edge_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
    edge_mask = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, edge_kernel, iterations=1)

    _, bright = cv2.threshold(
        enhanced, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    bright_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (11, 11))
    bright_mask = cv2.morphologyEx(
        bright, cv2.MORPH_CLOSE, bright_kernel, iterations=2
    )
    bright_mask = cv2.morphologyEx(
        bright_mask,
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5)),
    )

    # The gradient of the thresholded region catches a display boundary even
    # when its bright fill merges with a wall or ceiling.
    bright_boundary = cv2.morphologyEx(
        bright_mask, cv2.MORPH_GRADIENT, np.ones((5, 5), np.uint8)
    )
    bright_boundary = cv2.dilate(bright_boundary, np.ones((3, 3), np.uint8))
    return {
        "edge": edge_mask,
        "bright": bright_mask,
        "bright_boundary": bright_boundary,
        "gray": gray,
    }


def _contour_to_quad(contour: np.ndarray) -> np.ndarray | None:
    perimeter = cv2.arcLength(contour, True)
    if perimeter <= 0:
        return None

    for epsilon_ratio in (0.012, 0.018, 0.025, 0.035, 0.050):
        approx = cv2.approxPolyDP(
            contour, epsilon_ratio * perimeter, True
        ).reshape(-1, 2)
        if len(approx) == 4:
            return order_quad(approx)

    hull = cv2.convexHull(contour).reshape(-1, 2)
    for epsilon_ratio in (0.015, 0.025, 0.040, 0.060):
        approx = cv2.approxPolyDP(
            hull, epsilon_ratio * cv2.arcLength(hull, True), True
        ).reshape(-1, 2)
        if len(approx) == 4:
            return order_quad(approx)
    return None


def _polygon_mask(shape: tuple[int, int], quad: np.ndarray) -> np.ndarray:
    mask = np.zeros(shape, dtype=np.uint8)
    cv2.fillConvexPoly(mask, np.rint(quad).astype(np.int32), 255)
    return mask


def _candidate_metrics(
    gray: np.ndarray, quad: np.ndarray
) -> tuple[float, float, float, float] | None:
    height, width = gray.shape
    image_area = float(height * width)
    contour_area = abs(float(cv2.contourArea(quad)))
    area_ratio = contour_area / image_area

    hull = cv2.convexHull(quad)
    hull_area = abs(float(cv2.contourArea(hull)))
    if hull_area <= 0:
        return None
    rectangularity = min(1.0, contour_area / hull_area)

    lengths = side_lengths(order_quad(quad))
    if lengths.min() < 0.015 * min(height, width):
        return None

    full_mask = _polygon_mask(gray.shape, quad)
    inside_kernel_size = max(5, int(round(min(height, width) * 0.008)) | 1)
    inside_kernel = np.ones(
        (inside_kernel_size, inside_kernel_size), dtype=np.uint8
    )
    inside = cv2.erode(full_mask, inside_kernel, iterations=1)
    outside_kernel_size = max(5, int(round(min(height, width) * 0.012)) | 1)
    outside_kernel = np.ones(
        (outside_kernel_size, outside_kernel_size), dtype=np.uint8
    )
    around = cv2.dilate(full_mask, outside_kernel, iterations=1)
    outside_ring = cv2.bitwise_and(around, cv2.bitwise_not(full_mask))

    inside_pixels = gray[inside > 0]
    outside_pixels = gray[outside_ring > 0]
    if inside_pixels.size < 100 or outside_pixels.size < 100:
        return None

    brightness = float(np.mean(inside_pixels)) / 255.0
    border_contrast = (
        float(np.mean(inside_pixels)) - float(np.mean(outside_pixels))
    ) / 255.0
    return area_ratio, rectangularity, brightness, border_contrast


def _deduplicate(candidates: Iterable[ScreenCandidate]) -> list[ScreenCandidate]:
    kept: list[ScreenCandidate] = []
    for candidate in sorted(candidates, key=lambda c: c.score, reverse=True):
        duplicate = False
        for existing in kept:
            corner_error = np.mean(
                np.linalg.norm(candidate.quad - existing.quad, axis=1)
            )
            difference = abs(candidate.area_ratio - existing.area_ratio)
            if corner_error < 12.0 and difference < 0.015:
                duplicate = True
                break
        if not duplicate:
            kept.append(candidate)
    return kept


def detect_screen(
    image: np.ndarray,
    max_dimension: int = 1600,
    min_area_ratio: float = 0.035,
) -> DetectionResult:
    """Detect the dominant screen quadrilateral without user-provided points."""
    if image is None or image.size == 0:
        raise ValueError("Input image is empty")

    working, scale = _resize_for_detection(image, max_dimension)
    height, width = working.shape[:2]
    masks = _build_masks(working)
    gray = masks["gray"]
    candidates: list[ScreenCandidate] = []

    for source in ("edge", "bright", "bright_boundary"):
        mask = masks[source]
        contours, _ = cv2.findContours(
            mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE
        )
        for contour in contours:
            contour_area = abs(float(cv2.contourArea(contour)))
            if contour_area / (height * width) < min_area_ratio:
                continue

            quad = _contour_to_quad(contour)
            if quad is None or not is_convex_quad(quad):
                continue

            metrics = _candidate_metrics(gray, quad)
            if metrics is None:
                continue
            area_ratio, rectangularity, brightness, border_contrast = metrics
            if area_ratio < min_area_ratio or area_ratio > 0.94:
                continue

            x, y, box_width, box_height = cv2.boundingRect(quad)
            edge_touches = sum(
                (
                    x <= 2,
                    y <= 2,
                    x + box_width >= width - 3,
                    y + box_height >= height - 3,
                )
            )
            if edge_touches >= 3:
                continue

            center_bias = 1.0 - min(
                1.0,
                np.linalg.norm(quad.mean(axis=0) - np.array([width / 2, height / 2]))
                / np.linalg.norm([width / 2, height / 2]),
            )
            score = (
                2.20 * min(area_ratio / 0.45, 1.0)
                + 0.35 * rectangularity
                + 0.30 * brightness
                + 1.50 * max(0.0, border_contrast)
                + 0.05 * center_bias
            )
            candidates.append(
                ScreenCandidate(
                    quad=quad,
                    score=float(score),
                    source=source,
                    area_ratio=float(area_ratio),
                    rectangularity=float(rectangularity),
                    brightness=float(brightness),
                    border_contrast=float(border_contrast),
                )
            )

    unique = _deduplicate(candidates)
    if not unique:
        raise RuntimeError(
            "No valid screen quadrilateral found. Keep the whole screen in "
            "the image and avoid excessive blur or obstruction."
        )

    best = max(unique, key=lambda candidate: candidate.score)
    original_quad = best.quad / scale
    return DetectionResult(
        quad=order_quad(original_quad),
        score=best.score,
        source=best.source,
        process_scale=scale,
        candidates=unique,
        masks=masks,
    )


def save_debug_images(
    original: np.ndarray,
    result: DetectionResult,
    output_directory: str | Path,
) -> None:
    output = Path(output_directory)
    output.mkdir(parents=True, exist_ok=True)
    overlay = original.copy()
    points = np.rint(result.quad).astype(np.int32).reshape(-1, 1, 2)
    cv2.polylines(
        overlay, [points], True, (0, 0, 255), thickness=8, lineType=cv2.LINE_AA
    )
    for index, point in enumerate(result.quad.astype(int), start=1):
        cv2.circle(overlay, tuple(point), 16, (0, 255, 0), -1, cv2.LINE_AA)
        cv2.putText(
            overlay,
            str(index),
            (int(point[0]) + 18, int(point[1]) - 18),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.2,
            (0, 255, 0),
            3,
            cv2.LINE_AA,
        )
    cv2.imwrite(str(output / "detected_screen.png"), overlay)

    mask_directory = output / "masks"
    mask_directory.mkdir(exist_ok=True)
    for name, mask in result.masks.items():
        if name == "gray":
            continue
        cv2.imwrite(str(mask_directory / f"{name}.png"), mask)

