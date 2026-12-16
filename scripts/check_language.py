"""Run a small offline grading check directly against a pinned Qwen snapshot."""

import argparse
import json
import os
import sys
from pathlib import Path
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# text, expected field, neutral value and direction. None means no grading.
CASES = (
    ("渲染出偏暖的烛光晚餐氛围", "temperature", 0, 1),
    ("像冬天清晨的雾凇，冷蓝色调", "temperature", 0, -1),
    ("把画面整体提亮一点", "exposure", 0, 1),
    ("把照片的整体曝光降低一点", "exposure", 0, -1),
    ("降低对比度，想要柔和的画面", "contrast", 1, -1),
    ("让色彩更浓郁一些，提高饱和度", "saturation", 1, 1),
    ("把照片变成一张黑白老照片", "saturation", 0, 0),
    ("明天几点出门？", None, 0, 0),
    ("鱼香肉丝怎么做？", None, 0, 0),
)


def check(analyzer, case):
    text, field, neutral, direction = case
    started = perf_counter()
    row = {"text": text}
    try:
        answer = analyzer.analyze(text)
        params = answer["parameters"]
        row["parameters"] = params
        if field is None:
            passed = not answer["is_color_related"] and not params
        elif field not in params:
            passed = False
        else:
            delta = params[field] - neutral
            passed = delta * direction > 0 if direction else delta == 0
        row["passed"] = passed
    except (ValueError, TypeError) as exc:
        row.update(passed=False, error=str(exc))
    row["elapsed_ms"] = round(1000 * (perf_counter() - started))
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), required=True)
    parser.add_argument("--low-memory", action="store_true")
    args = parser.parse_args()
    os.environ["HF_HUB_OFFLINE"] = "1"
    if args.low_memory:
        os.environ.update(AIP_LOW_MEMORY="1", OMP_NUM_THREADS="1")
    if args.device == "cpu":
        os.environ["AIP_DEVICE"] = "cpu"
    else:
        os.environ.pop("AIP_DEVICE", None)
    from src.ai.local_llm_analyzer import LocalLLMColorAnalyzer
    from src.core.runtime import configure_threads

    configure_threads()
    analyzer = LocalLLMColorAnalyzer(device=args.device, lazy=True, standard_only=True)
    try:
        rows = [check(analyzer, case) for case in CASES]
        repeat = check(analyzer, CASES[0])
        stable = repeat["passed"] and repeat["parameters"] == rows[0].get("parameters")
        correct = sum(row["passed"] for row in rows)
        result = {
            "device": analyzer.device,
            "dtype": str(analyzer.model.dtype).removeprefix("torch."),
            "passed": correct,
            "total": len(rows),
            "repeat_identical": stable,
            "memory_gib": analyzer.get_memory_usage(),
            "rows": rows,
            "repeat_ms": repeat["elapsed_ms"],
        }
        print(json.dumps(result, indent=2))
        return int(correct != len(rows) or not stable or analyzer.device != args.device)
    finally:
        analyzer.unload()


if __name__ == "__main__":
    sys.exit(main())
