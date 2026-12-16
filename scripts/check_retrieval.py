"""Test the complete image-to-index-to-prompt path without a user library."""

import argparse
import json
import multiprocessing
import os
import sys
import tempfile
from contextlib import redirect_stdout
from pathlib import Path
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def run(args, directory):
    os.environ.update(HF_HUB_OFFLINE="1", ANONYMIZED_TELEMETRY="False")
    if args.device == "cpu":
        os.environ["AIP_DEVICE"] = "cpu"
    else:
        os.environ.pop("AIP_DEVICE", None)
    if args.low_memory:
        os.environ.update(AIP_LOW_MEMORY="1", OMP_NUM_THREADS="1")

    import cv2
    from sklearn.datasets import load_sample_image

    from src.ai.image_retrieval import ImageFeatureExtractor, ImageIndexDatabase
    from src.core.model_status import report
    from src.core.runtime import configure_threads

    configure_threads()
    keys = ["clip"] if args.english_only else ["clip", "multilingual"]
    checks = report(keys)
    if any(row["state"] != "verified" for row in checks["models"]):
        raise RuntimeError(
            f"Install the test models with python -m src.models --only {' '.join(keys)}"
        )
    db = ImageIndexDatabase(directory, memory_only=args.storage == "memory")
    if args.storage == "chroma" and db.collection is None:
        raise RuntimeError("Chroma unavailable, refusing an in-memory fallback")
    if args.english_only:
        db.feature_extractor = ImageFeatureExtractor(model_name="english")
    inputs = [load_sample_image(n) for n in ("flower.jpg", "china.jpg")]
    start = perf_counter()
    extractor = db.feature_extractor
    extractor._init_model()
    if extractor.model is None or extractor._is_multilingual == args.english_only:
        raise RuntimeError("Incorrect or unavailable visual/text encoder")
    loaded = perf_counter()
    # Neutral paths prevent metadata matches from satisfying a semantic query.
    for number, rgb in enumerate(inputs):
        image = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        db.add_image(f"{number:03}.png", image, require_semantic=True)
    indexed = perf_counter()
    if db.collection is not None:
        db = ImageIndexDatabase(directory)
        if db.collection is None or db.get_image_count() != 2:
            raise RuntimeError("Failed to reopen the test index")
        db.feature_extractor = extractor
    prompts = ["a flower", "a Chinese building"]
    if not args.english_only:
        prompts += ["一朵盛开的花", "中国古代建筑"]
    matches = []
    for number, prompt in enumerate(prompts):
        tick = perf_counter()
        results = db.search_by_text(prompt, top_k=2)
        ms = round((perf_counter() - tick) * 1000, 2)
        if (
            not results
            or results[0]["match_type"] != "semantic"
            or results[0]["path"] != f"{number % 2:03}.png"
        ):
            raise RuntimeError(
                f"Failed query {prompt!r}: {[x['path'] for x in results]}"
            )
        matches.append(
            {
                "prompt": prompt,
                "top": results[0]["path"],
                "cosine": round(results[0]["semantic_similarity"], 5),
                "elapsed_ms": ms,
            }
        )
    for encoder in (extractor.image_model, extractor.model):
        if str(encoder.device).split(":")[0] != args.device:
            raise RuntimeError(
                f"Expected {args.device}, actually used {encoder.device}"
            )
    return {
        "device": args.device,
        "storage": args.storage,
        "low_memory": checks["low_memory"],
        "opencv_threads": cv2.getNumThreads(),
        "load_ms": round((loaded - start) * 1000, 1),
        "index_ms": round((indexed - loaded) * 1000, 1),
        "matches": matches,
    }


def worker(args, folder):
    with redirect_stdout(sys.stderr):
        result = run(args, Path(folder))
    print(json.dumps(result, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", required=True, choices=("cpu", "mps", "cuda"))
    parser.add_argument("--storage", choices=("memory", "chroma"), default="memory")
    parser.add_argument("--low-memory", action="store_true")
    parser.add_argument("--english-only", action="store_true")
    args = parser.parse_args()
    # Close all Chroma handles before the parent removes the test folder on Windows.
    with tempfile.TemporaryDirectory() as folder:
        process = multiprocessing.get_context("spawn").Process(
            target=worker, args=(args, folder)
        )
        process.start()
        process.join()
        raise SystemExit(process.exitcode)


if __name__ == "__main__":
    main()
