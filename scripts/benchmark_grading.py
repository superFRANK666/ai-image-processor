"""Run each resolution in a fresh process so peak RSS is comparable."""

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("width", type=int)
    parser.add_argument("height", type=int)
    parser.add_argument("--low-memory", action="store_true")
    parser.add_argument(
        "--local",
        choices=("strips", "reference"),
        help="Blend two recipes in synchronized strips or render two full frames first",
    )
    args = parser.parse_args()
    if args.low_memory:
        os.environ["AIP_LOW_MEMORY"] = "1"
    if min(args.width, args.height) < 1:
        parser.error("Expected positive dimensions")
    from src.ai import ColorGradingEngine, ColorGradingParams
    from src.core.runtime import configure_threads, low_memory

    configure_threads(1)
    image = np.random.default_rng(57).integers(
        256, size=(args.height, args.width, 3), dtype=np.uint8
    )
    params = ColorGradingParams(
        exposure=0.2,
        contrast=1.12,
        temperature=15,
        highlights=-10,
        shadows=12,
        saturation=1.1,
        vignette=23,
    )
    engine = ColorGradingEngine()
    if args.local:
        from src.ai.cutout import CutoutOptions, composite
        from src.ai.local_grading import LocalGrade
        from src.utils.pixels import blend_pixels

        mask = np.empty(image.shape[:2], dtype=np.uint8)
        mask[:] = np.linspace(0, 255, args.width, dtype=np.uint8)
        background = ColorGradingParams(saturation=0, contrast=1.1, exposure=-0.1)
        options = CutoutOptions(mode="local", local=LocalGrade(params, background))
    start = time.perf_counter()
    if args.local == "strips":
        output = composite(image, mask, options)
    elif args.local == "reference":
        subject = engine.apply_grading(image, params)
        outside = engine.apply_grading(image, background)
        output = np.empty_like(image)
        rows = max(1, engine.tile_pixels // args.width)
        for y in range(0, args.height, rows):
            block = slice(y, y + rows)
            output[block] = blend_pixels(subject[block], outside[block], mask[block])
    else:
        output = engine.apply_grading(image, params)
    elapsed = time.perf_counter() - start
    if sys.platform == "win32":
        import psutil

        peak = psutil.Process().memory_info().peak_wset
    else:
        import resource

        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        if sys.platform != "darwin":
            peak *= 1024
    print(
        json.dumps(
            {
                "shape": output.shape,
                "local": args.local,
                "low_memory": low_memory(),
                "opencv_threads": cv2.getNumThreads(),
                "seconds": round(elapsed, 3),
                "peak_rss_mib": round(peak / 1024**2, 1),
                "sha256": hashlib.sha256(output).hexdigest(),
            }
        )
    )


if __name__ == "__main__":
    main()
