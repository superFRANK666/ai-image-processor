"""Inspect local model availability or explicitly download selected weights."""

import argparse
import json
import sys
from contextlib import redirect_stdout

from .core.config import MODELS_DIR
from .core.model_status import (
    ENCODERS,
    LABELS,
    MODELS,
    OPTIONAL,
    OPTIONAL_PROBES,
    report,
)
from .utils.model_download import FILES, install_model


def show_status(
    names, as_json, probe_camera=False, probe_encoders=False, probe_optional=None
):
    from .core.runtime import configure_threads

    configure_threads()
    # Model loaders can print progress messages. Keep stdout valid JSON.
    with redirect_stdout(sys.stderr):
        result = report(
            names,
            probe_camera=probe_camera,
            probe_encoders=probe_encoders,
            probe_optional=probe_optional,
        )
    probing = probe_camera or probe_encoders or probe_optional is not None
    if as_json:
        # A redirected Windows console may use an ANSI code page.
        print(json.dumps(result))
    else:
        print("模型目录", result["models_dir"])
        print("图库目录", result["index_dir"])
        activity = "离线推理检查" if probing else "仅检测环境，未执行推理"
        if result["models_enabled"]:
            print("首选设备", result["preferred_device"].upper(), "·", activity)
        else:
            print("本次启动已停用 AI 模型，仅检查本地文件")
        for row in result["models"]:
            print(row["name"], "·", LABELS[row["state"]], "·", row["detail"])
            if row["missing_packages"]:
                print("  缺少依赖", ", ".join(row["missing_packages"]))
            if "probe" in row:
                print("  实测", row["probe"]["detail"])
    if probing:
        return int(any(item["probe"]["state"] != "passed" for item in result["models"]))
    # An explicit subset can serve as a file check for deployment scripts.
    return int(
        bool(names) and any(row["state"] != "verified" for row in result["models"])
    )


def _download_progress(path, received, size):
    mib = 1024 * 1024
    if size >= 10 * mib:
        print(
            f"  {path.name}  {received / mib:.1f} / {size / mib:.1f} MiB"
            f"  ({received / size:.1%})",
            flush=True,
        )


def main(argv=None, *, install_default=False):
    parser = argparse.ArgumentParser(description="离线检查、下载或续传本地模型")
    parser.add_argument("--status", action="store_true", help="只检查本地文件与设备")
    parser.add_argument("--json", action="store_true", help="仅检查并输出 JSON")
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--probe-camera", action="store_true", help="检查文件并用合成图离线实测相机模型"
    )
    group.add_argument(
        "--probe-encoders", action="store_true", help="离线实测中英文搜图与调色编码器"
    )
    group.add_argument("--probe", choices=OPTIONAL_PROBES, help="实测指定的可选模型")
    group.add_argument("--all", action="store_true", help="下载相机和检索模型")
    group.add_argument(
        "--camera", action="store_true", help="仅选择 Depth Anything 和 MobileSAM"
    )
    group.add_argument("--only", choices=list(MODELS), nargs="+")
    args = parser.parse_args(argv)
    if args.probe_camera:
        return show_status(list(FILES), args.json, probe_camera=True)
    if args.probe_encoders:
        return show_status(list(ENCODERS), args.json, probe_encoders=True)
    if args.probe:
        return show_status([args.probe], args.json, probe_optional=args.probe)
    if args.only:
        names = list(dict.fromkeys(args.only))
    elif args.all:
        names = [*FILES, *ENCODERS]
    elif args.camera:
        names = list(FILES)
    else:
        names = None
    if args.status or args.json or (not names and not install_default):
        return show_status(names, args.json)
    if not names:
        names = [*FILES, *ENCODERS]
        if install_default and sys.stdin.isatty():
            for key, repo in OPTIONAL.items():
                if input(f"同时下载可选模型 {repo}？[y/N] ").strip().lower() == "y":
                    names.append(key)

    failed = []
    for name in names:
        print(f"正在检查 {name}…", flush=True)
        try:
            install_model(MODELS_DIR, name, progress=_download_progress)
            print(f"{name} 已就绪")
        except Exception as exc:  # noqa: BLE001 - continue with the remaining models
            print(f"{name} 下载失败：{exc}", file=sys.stderr)
            failed.append(name)
    if failed:
        print("可运行以下命令重试\npython -m src.models --only", *failed)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
