"""Headless batch export. Run with python -m src.batch --help."""

import argparse
import json
import os
import sys
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from .ai import ColorGradingParams
from .core.batch import FORMATS, ExportOptions, export_images, gather_sources
from .core.config import COLOR_PRESETS
from .core.recipes import read_recipe
from .core.runtime import configure_threads


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="批量导出副本，保留原片，不覆盖已有文件"
    )
    parser.add_argument("inputs", nargs="+", type=Path, help="照片或文件夹（不递归）")
    parser.add_argument("-o", "--output", required=True, help="输出文件夹")
    grades = parser.add_mutually_exclusive_group()
    grades.add_argument("--recipe", type=Path, help="由编辑器导出的 JSON 配方")
    grades.add_argument("--preset", choices=COLOR_PRESETS, help="内置配方")
    grades.add_argument("--auto", action="store_true", help="逐张估算自动曲线")
    parser.add_argument("--format", choices=FORMATS, default="jpg")
    parser.add_argument(
        "--quality", type=int, default=92, help="JPEG 和 WebP 质量（1–100）"
    )
    parser.add_argument(
        "--max-edge", type=int, default=0, help="最长边像素数，0 保留原尺寸"
    )
    parser.add_argument("--suffix", default="_edited", help="文件名后缀，默认 _edited")
    parser.add_argument(
        "--skip-existing", action="store_true", help="同名时跳过，默认自动编号"
    )
    parser.add_argument(
        "--low-memory", action="store_true", help="单线程和较小的调色分块"
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="只检查路径和重名，不解码或写入"
    )
    parser.add_argument(
        "--jsonl", action="store_true", help="每张照片向标准输出写一条 JSON 记录"
    )
    args = parser.parse_args(argv)
    try:
        if args.low_memory:
            os.environ["AIP_LOW_MEMORY"] = "1"
        configure_threads()
        params = None
        if args.recipe:
            _, params = read_recipe(args.recipe)
        elif args.preset:
            params = ColorGradingParams(**COLOR_PRESETS[args.preset])
        options = ExportOptions(
            output=args.output,
            params=params,
            automatic=args.auto,
            format=args.format,
            max_edge=args.max_edge,
            suffix=args.suffix,
            quality=args.quality,
            skip_existing=args.skip_existing,
        )
        paths = gather_sources(args.inputs)
        if not paths:
            raise ValueError("未找到支持的图片")
        counts = Counter()
        for result in export_images(paths, options, dry_run=args.dry_run):
            counts[result.status] += 1
            if args.jsonl:
                print(
                    json.dumps(asdict(result), default=str, ensure_ascii=False),
                    flush=True,
                )
            else:
                print(
                    f"[{result.status}] {result.source} → {result.target or result.message}",
                    flush=True,
                )
        print(
            f"计划 {counts['planned']}，已导出 {counts['saved']}，跳过 {counts['skipped']}，"
            f"失败 {counts['failed']}",
            file=sys.stderr,
        )
        return 1 if counts["failed"] else 0
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"导出失败：{exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("已取消，完成的副本将保留。", file=sys.stderr)
        return 130


if __name__ == "__main__":
    sys.exit(main())
