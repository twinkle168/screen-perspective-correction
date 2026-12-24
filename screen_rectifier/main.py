from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from geometry import order_quad, warp_screen
from screen_detector import detect_screen, save_debug_images


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Automatically detect and rectify a photographed screen."
    )
    parser.add_argument(
        "input",
        type=Path,
        nargs="?",
        default=None,
        help="Input photo (default: <project>/test.jpg)",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=Path("output"),
        help="Output directory (default: output)",
    )
    parser.add_argument(
        "--aspect",
        default="4:3",
        help="Target aspect ratio, for example 4:3 or 16:9 (default: 4:3)",
    )
    parser.add_argument(
        "--long-edge",
        type=int,
        default=1600,
        help="Long edge of the rectified image (default: 1600)",
    )
    parser.add_argument(
        "--debug", action="store_true", help="Save detection overlay and masks"
    )
    parser.add_argument(
        "--camera",
        type=Path,
        help="Optional .npz file produced by calibrate_camera.py",
    )
    return parser.parse_args()


def parse_aspect(value: str) -> float:
    try:
        left, right = value.split(":", maxsplit=1)
        aspect = float(left) / float(right)
    except (ValueError, ZeroDivisionError) as exc:
        raise argparse.ArgumentTypeError(
            "Aspect ratio must look like 4:3"
        ) from exc
    if aspect <= 0:
        raise argparse.ArgumentTypeError("Aspect ratio must be positive")
    return aspect


def find_default_input() -> Path:
    """Find the sample image without depending on PyCharm's working directory."""
    project_directory = Path(__file__).resolve().parent.parent
    candidates = [
        project_directory / "test.jpg",
        Path.cwd() / "test.jpg",
        Path(__file__).resolve().parent / "test.jpg",
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate

    searched = "\n".join(f"  {path}" for path in candidates)
    raise FileNotFoundError(
        "No input image was supplied and test.jpg was not found. "
        "Use the PyCharm run parameter `test.jpg`, or place test.jpg in the "
        f"project root.\nSearched:\n{searched}"
    )


def main() -> None:
    args = parse_args()
    image_path: Path = args.input if args.input is not None else find_default_input()
    if not image_path.is_file():
        raise FileNotFoundError(f"Input image does not exist: {image_path}")
    if args.long_edge < 320:
        raise ValueError("--long-edge must be at least 320")

    # cv2.imread does not support Chinese paths reliably on every Windows
    # installation, so read bytes and decode them explicitly.
    encoded = np.fromfile(image_path, dtype=np.uint8)
    image = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Cannot decode image: {image_path}")

    if args.camera is not None:
        if not args.camera.is_file():
            raise FileNotFoundError(
                f"Camera calibration file does not exist: {args.camera}"
            )
        calibration = np.load(args.camera)
        required = {"camera_matrix", "dist_coeffs"}
        missing = required.difference(calibration.files)
        if missing:
            raise ValueError(
                f"Camera calibration is missing keys: {sorted(missing)}"
            )
        image = cv2.undistort(
            image,
            calibration["camera_matrix"],
            calibration["dist_coeffs"],
        )

    result = detect_screen(image)
    rectified, homography = warp_screen(
        image,
        result.quad,
        target_aspect=parse_aspect(args.aspect),
        long_edge=args.long_edge,
        supersample=2,
    )

    output_directory = args.output
    if not output_directory.is_absolute():
        output_directory = Path(__file__).resolve().parent.parent / output_directory
    output_directory.mkdir(parents=True, exist_ok=True)
    rectified_path = output_directory / "rectified.png"
    cv2.imwrite(str(rectified_path), rectified)
    np.savetxt(
        output_directory / "homography.txt",
        homography,
        fmt="%.10f",
    )

    print("Detected corners (TL, TR, BR, BL):")
    for index, point in enumerate(order_quad(result.quad), start=1):
        print(f"  {index}: ({point[0]:.1f}, {point[1]:.1f})")
    print(f"Detection source: {result.source}")
    print(f"Confidence score: {result.score:.3f}")
    print(f"Output: {rectified_path.resolve()}")

    if args.debug:
        save_debug_images(image, result, output_directory)
        print(f"Debug files: {output_directory.resolve()}")


if __name__ == "__main__":
    main()

