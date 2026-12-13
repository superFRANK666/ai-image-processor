#!/usr/bin/env python
"""Download local models without loading them into GPU memory."""

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
from src.utils.model_download import FILES, install_model

MODELS_DIR = PROJECT_ROOT / "models"
ENCODERS = {
    "minilm": "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
    "clip": "sentence-transformers/clip-ViT-B-32",
    "multilingual": "sentence-transformers/clip-ViT-B-32-multilingual-v1",
}
OPTIONAL = {"qwen": "Qwen/Qwen2.5-1.5B-Instruct", "sam2": "facebook/sam2-hiera-tiny"}


def snapshot(repo):
    from huggingface_hub import snapshot_download

    # Use Hub's resumable cache and limit connections. Do not fetch alternative
    # TensorFlow, ONNX or quantized copies of the same weights.
    destination = MODELS_DIR / repo.split("/")[-1]
    snapshot_download(
        repo_id=repo,
        local_dir=str(destination),
        max_workers=2,
        allow_patterns=[
            "*.json",
            "*.txt",
            "*.model",
            "*.safetensors",
            "*.bpe",
            "*.vocab",
        ],
    )
    if (
        not (destination / "config.json").exists()
        and not (destination / "modules.json").exists()
    ):
        raise ValueError("缺少模型配置")
    if not any(destination.rglob("*.safetensors")):
        raise ValueError("未找到 safetensors 权重，请检查模型仓库和版本")


def main():
    parser = argparse.ArgumentParser(description="下载或续传本地模型")
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--camera", action="store_true", help="只下载 Depth Anything 和 MobileSAM"
    )
    group.add_argument("--only", choices=[*FILES, *ENCODERS, *OPTIONAL], nargs="+")
    args = parser.parse_args()
    if args.only:
        names = list(dict.fromkeys(args.only))
    elif args.camera:
        names = list(FILES)
    else:
        names = [*FILES, *ENCODERS]
        if sys.stdin.isatty():
            for key, repo in OPTIONAL.items():
                if input(f"同时下载可选模型 {repo}？[y/N] ").strip().lower() == "y":
                    names.append(key)

    failed = []
    for name in names:
        print(f"正在检查 {name}…", flush=True)
        try:
            if name in FILES:
                install_model(MODELS_DIR, name)
            else:
                snapshot({**ENCODERS, **OPTIONAL}[name])
            print(f"{name} 已就绪")
        except Exception as exc:
            print(f"{name} 下载失败：{exc}", file=sys.stderr)
            failed.append(name)
    if failed:
        print("重试命令：python scripts/download_all_models.py --only", *failed)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
