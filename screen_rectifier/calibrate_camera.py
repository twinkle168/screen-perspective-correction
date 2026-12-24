from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Calibrate a camera from chessboard photos."
    )
    parser.add_argument(
        "images",
        type=Path,
        help="Folder containing at least ten chessboard photos",
    )
    parser.add_argument(
        "--columns",
        type=int,
        default=9,
        help="Number of inner chessboard corners per row (default: 9)",
    )
    parser.add_argument(
        "--rows",
        type=int,
        default=6,
        help="Number of inner chessboard corners per column (default: 6)",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=Path("camera_calibration.npz"),
        help="Output calibration file",
    )
    return parser.parse_args()


def read_image(path: Path) -> np.ndarray:
    encoded = np.fromfile(path, dtype=np.uint8)
    image = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Cannot decode image: {path}")
    return image


def main() -> None:
    args = parse_args()
    if args.columns < 3 or args.rows < 3:
        raise ValueError("Chessboard must have at least a 3 x 3 inner grid")
    if not args.images.is_dir():
        raise NotADirectoryError(f"Image folder does not exist: {args.images}")

    paths = sorted(
        path
        for path in args.images.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )
    if len(paths) < 10:
        raise ValueError(
            f"At least 10 chessboard photos are required, found {len(paths)}"
        )

    pattern = (args.columns, args.rows)
    object_template = np.zeros(
        (args.columns * args.rows, 3), dtype=np.float32
    )
    grid = np.mgrid[0 : args.columns, 0 : args.rows].T.reshape(-1, 2)
    object_template[:, :2] = grid

    object_points: list[np.ndarray] = []
    image_points: list[np.ndarray] = []
    image_size: tuple[int, int] | None = None
    flags = cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_EXHAUSTIVE

    for path in paths:
        image = read_image(path)
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        current_size = (gray.shape[1], gray.shape[0])
        if image_size is None:
            image_size = current_size
        elif current_size != image_size:
            raise ValueError(
                f"All calibration photos must have one resolution; "
                f"{path.name} differs"
            )

        found, corners = cv2.findChessboardCornersSB(gray, pattern, flags)
        if not found:
            print(f"Skip (chessboard not found): {path.name}")
            continue

        refined = corners.astype(np.float32)
        if hasattr(cv2, "cornerSubPix"):
            criteria = (
                cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
                60,
                1e-4,
            )
            refined = cv2.cornerSubPix(
                gray,
                corners,
                (11, 11),
                (-1, -1),
                criteria,
            )
        object_points.append(object_template.copy())
        image_points.append(refined)
        print(f"Accepted: {path.name}")

    if len(object_points) < 10:
        raise RuntimeError(
            f"Only {len(object_points)} usable calibration images were found; "
            "take more sharp chessboard photos at different angles and distances."
        )

    rms, camera_matrix, dist_coeffs, _, _ = cv2.calibrateCamera(
        object_points,
        image_points,
        image_size,
        None,
        None,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        args.output,
        camera_matrix=camera_matrix,
        dist_coeffs=dist_coeffs,
        image_size=np.array(image_size, dtype=np.int32),
        rms=np.array(rms),
    )
    print(f"Calibration RMS reprojection error: {rms:.4f} px")
    print(f"Saved: {args.output.resolve()}")


if __name__ == "__main__":
    main()
