"""Measure end-to-end JPEG export in a fresh process, independent of input creation."""

import argparse
import json
import multiprocessing
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def run(folder, args):
    from src.ai import ColorGradingParams
    from src.core.batch import ExportOptions, export_images, gather_sources
    from src.core.runtime import configure_threads, low_memory

    if args.low_memory:
        os.environ["AIP_LOW_MEMORY"] = "1"
    configure_threads()
    options = ExportOptions(
        folder / "output",
        max_edge=args.max_edge,
        params=ColorGradingParams(
            temperature=12,
            contrast=1.1,
            vignette=18,
            tone_curve=[(0, 0), (120, 139), (255, 255)],
        ),
    )
    sources = gather_sources([folder])
    started = time.perf_counter()
    results = list(export_images(sources, options))
    seconds = time.perf_counter() - started
    if len(results) != args.count or not all(r.status == "saved" for r in results):
        raise RuntimeError([r.message for r in results if r.status != "saved"])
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
                "input": [args.width, args.height],
                "noise": args.noise,
                "output": results[0].size,
                "count": len(results),
                "low_memory": low_memory(),
                "opencv_threads": cv2.getNumThreads(),
                "seconds": round(seconds, 3),
                "peak_rss_mib": round(peak / 1024**2, 1),
                "bytes": sum(r.bytes_written for r in results),
            }
        )
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--width", type=int, default=6000)
    parser.add_argument("--height", type=int, default=4000)
    parser.add_argument("--count", type=int, default=8)
    parser.add_argument("--max-edge", type=int, default=1600)
    parser.add_argument("--low-memory", action="store_true")
    parser.add_argument(
        "--noise",
        action="store_true",
        help="Use seeded random pixels instead of smooth gradients",
    )
    args = parser.parse_args()
    if min(args.width, args.height, args.count) < 1:
        parser.error("Expected positive dimensions and count")
    from src.utils.image_io import imwrite

    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        source = folder / "0000.jpg"
        if args.noise:
            image = np.random.default_rng(57).integers(
                256, size=(args.height, args.width, 3), dtype=np.uint8
            )
        else:
            image = np.empty((args.height, args.width, 3), dtype=np.uint8)
            image[..., 0] = np.arange(args.width) // 8
            image[..., 1] = np.arange(args.height)[:, None] // 8
            np.add(image[..., 0], image[..., 1], out=image[..., 2])
        if not imwrite(source, image):
            raise RuntimeError("Input creation failed")
        del image
        for i in range(1, args.count):
            shutil.copyfile(source, folder / f"{i:04}.jpg")
        child = multiprocessing.get_context("spawn").Process(
            target=run, args=(folder, args)
        )
        child.start()
        child.join()
        if child.exitcode:
            sys.exit(child.exitcode)


if __name__ == "__main__":
    main()
