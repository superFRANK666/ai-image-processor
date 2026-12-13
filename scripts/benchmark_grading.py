"""Run each resolution in a fresh process so peak RSS is comparable."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("width", type=int)
    parser.add_argument("height", type=int)
    parser.add_argument("--low-memory", action="store_true")
    args = parser.parse_args()
    if args.low_memory:
        os.environ["AIP_LOW_MEMORY"] = "1"
    if min(args.width, args.height) < 1:
        parser.error("Expected positive dimensions")
    from src.ai import ColorGradingParams, ColorGradingEngine

    cv2.setNumThreads(1)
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
    start = time.perf_counter()
    output = ColorGradingEngine().apply_grading(image, params)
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
                "seconds": round(elapsed, 3),
                "peak_rss_mib": round(peak / 1024**2, 1),
                "sha256": hashlib.sha256(output).hexdigest(),
            }
        )
    )


if __name__ == "__main__":
    main()
