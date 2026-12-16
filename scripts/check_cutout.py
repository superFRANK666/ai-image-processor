"""Check segmentation, the actual backend, and the re-opened lossless PNG."""

import argparse
import hashlib
import importlib.util
import json
import os
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def inputs(sample):
    if sample == "flower":
        spec = importlib.util.find_spec("sklearn")
        if spec is None:
            raise RuntimeError("--sample flower requires scikit-learn")
        from src.utils.image_io import imread

        path = Path(spec.origin).parent / "datasets/images/flower.jpg"
        image = imread(path)
        if image is None or image.shape[:2] != (427, 640):
            raise RuntimeError("Expected the 640 x 427 scikit-learn flower sample")
        return image, (162, 78, 451, 365)
    from src.core.camera_probe import scene

    return scene(), (178, 115, 424, 366)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--device", required=True, choices=("cpu", "mps", "cuda", "grabcut")
    )
    parser.add_argument("--sample", choices=("circle", "flower"), default="circle")
    parser.add_argument("--model", choices=("mobile-sam", "sam2"), default="mobile-sam")
    parser.add_argument("--scale", type=int, default=1)
    parser.add_argument("--low-memory", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.scale <= 18:
        parser.error("Expected --scale between 1 and 18")
    if args.low_memory:
        os.environ["AIP_LOW_MEMORY"] = "1"
    if args.device == "grabcut":
        if args.model == "sam2":
            parser.error("--device grabcut cannot be combined with --model sam2")
        os.environ["AIP_NO_AI"] = "1"
    from src.core.runtime import configure_threads

    configure_threads()
    from src.ai.agi_camera import AGICamera
    from src.ai.cutout import CutoutOptions, save_cutout

    camera = AGICamera(use_gpu=args.device not in ("cpu", "grabcut"))
    backend = "grabcut" if args.device == "grabcut" else args.model
    expected_backend = {
        "mobile-sam": "MobileSAM",
        "sam2": "SAM 2",
        "grabcut": "traditional",
    }[backend]
    camera.set_segmentation_backend(backend)
    segmenter = camera.segmenter
    if args.device != "grabcut" and (
        segmenter.predictor is None or segmenter.device != args.device
    ):
        raise RuntimeError(f"Requested {expected_backend} on {args.device} is unavailable")
    image, box = inputs(args.sample)
    scale = args.scale
    if scale > 1:
        image = cv2.resize(image, None, fx=scale, fy=scale)
    start = time.perf_counter()
    camera.set_image(image)
    mask = camera.select_object_with_box(*(v * scale for v in box))
    inferred = time.perf_counter()
    if segmenter.last_backend != expected_backend or (
        args.device != "grabcut" and segmenter.device != args.device
    ):
        raise RuntimeError("The requested backend fell back during inference")
    if (
        mask is None
        or mask.shape != image.shape[:2]
        or mask[0, 0]
        or not mask[220 * scale, 300 * scale]
    ):
        raise RuntimeError("Invalid selection")
    metrics = {
        "device": args.device,
        "opencv_threads": cv2.getNumThreads(),
        "backend": segmenter.last_backend,
        "sample": args.sample,
        "shape": mask.shape,
        "selected": cv2.countNonZero(mask),
        "mask_sha256": hashlib.sha256(mask).hexdigest(),
        "inference_ms": round(1000 * (inferred - start), 2),
    }
    if args.sample == "circle":
        expected = np.zeros_like(mask)
        cv2.circle(expected, (300 * scale, 240 * scale), 116 * scale, 255, -1)
        iou = cv2.countNonZero(mask & expected) / cv2.countNonZero(mask | expected)
        metrics["circle_iou"] = round(iou, 4)
        if iou < 0.9:
            raise RuntimeError("Unexpectedly low circle overlap")
        del expected

    with tempfile.TemporaryDirectory() as folder:
        start = time.perf_counter()
        path, w, h = save_cutout(
            Path(folder) / "subject.png", image, mask, CutoutOptions(feather=0)
        )
        metrics["export_ms"] = round(1000 * (time.perf_counter() - start), 2)
        with Image.open(path) as result:
            if (
                result.mode != "RGBA"
                or result.size != (w, h)
                or result.getpixel((0, 0)) != (0, 0, 0, 0)
                or not np.array_equal(np.asarray(result.getchannel("A")), mask)
            ):
                raise RuntimeError(
                    "PNG round trip did not preserve the mask and dimensions"
                )
    print(json.dumps(metrics))


if __name__ == "__main__":
    main()
