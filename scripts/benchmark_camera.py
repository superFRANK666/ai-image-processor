"""Run offline inference. Reject fallback results, including failed GPU requests."""

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def scene():
    image = np.full((480, 640, 3), (180, 150, 100), np.uint8)
    image[250:] = (92, 120, 86)
    cv2.ellipse(image, (325, 362), (140, 20), 0, 0, 360, (53, 70, 43), -1)
    cv2.circle(image, (300, 240), 116, (39, 69, 226), -1)
    cv2.circle(image, (256, 196), 23, (130, 145, 252), -1)
    return image


def measure(fn, runs):
    durations = []
    for i in range(runs + 1):
        start = time.perf_counter()
        result = fn(i)
        durations.append(round((time.perf_counter() - start) * 1000, 2))
    return result, {
        "first_ms": durations[0],
        "median_ms": statistics.median(durations[1:]),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=["cpu", "mps", "cuda"], required=True)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--threads", type=int)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("--runs must be positive")

    import torch
    from src.ai.agi_camera import AGICamera

    if args.threads:
        torch.set_num_threads(args.threads)
        cv2.setNumThreads(args.threads)
    image = scene()
    camera = AGICamera(use_gpu=args.device != "cpu")
    depth = camera.generator.depth_estimator
    if depth.backend != "depth-anything" or depth.device != args.device:
        raise RuntimeError(
            f"Expected Depth Anything on {args.device}, got {depth.backend}/{depth.device}"
        )
    prediction, depth_stats = measure(lambda _: depth.estimate_depth(image), args.runs)
    if (
        depth.device != args.device
        or prediction.shape != image.shape[:2]
        or not np.isfinite(prediction).all()
        or np.ptp(prediction) < 0.1
    ):
        raise RuntimeError("Invalid depth output or device fallback")

    segmenter = camera.segmenter
    if segmenter.predictor is None or segmenter.device != args.device:
        raise RuntimeError(f"MobileSAM unavailable on {args.device}")

    def segment(i):
        # Invalidate the image embedding cache while leaving the target unchanged.
        sample = image.copy()
        sample[0, 0, 0] = i % 256
        camera.set_image(sample)
        return camera.select_object_with_box(178, 115, 424, 366)

    mask, sam_stats = measure(segment, args.runs)
    if (
        segmenter.device != args.device
        or segmenter.last_backend != "MobileSAM"
        or mask is None
        or mask.shape != image.shape[:2]
        or not 0 < mask.mean() < 255
    ):
        raise RuntimeError("Invalid SAM mask or device fallback")
    expected = np.zeros_like(mask)
    cv2.circle(expected, (300, 240), 116, 255, -1)
    iou = np.count_nonzero(mask & expected) / np.count_nonzero(mask | expected)
    if args.output:
        np.savez(args.output, depth=prediction, mask=mask)
    print(
        json.dumps(
            {
                "device": args.device,
                "torch": torch.__version__,
                "runs": args.runs,
                "depth": depth_stats,
                "sam": sam_stats,
                "circle_iou": round(iou, 4),
            }
        )
    )


if __name__ == "__main__":
    main()
