"""Assemble a private relocatable interpreter and offline desktop payload."""

import os
import platform
import plistlib
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))
from src.core.config import APP_VERSION
from src.utils.model_download import FILES, install_model

here = Path(__file__).parent.resolve()
out = ROOT / "build" / "desktop"
system = platform.system()
name = "AI Image Processor"
app = out / "root" / "Applications" / (name + ".app") / "Contents"
dest = {
    "Darwin": app / "Resources",
    "Linux": out / "root/opt/ai-image-processor",
    "Windows": out / "payload",
}[system]


def run(*args):
    subprocess.run(args, check=True)


def script(path, body):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "#!/bin/sh\nset -eu\n"
        + body
        + '\nexec "$home/runtime/bin/python3" -I -B "$home/launch.py" "$@"\n'
    )
    path.chmod(0o755)


def assemble():
    if out.exists():
        shutil.rmtree(out)
    dest.mkdir(parents=True)
    runtimes = out / "interpreters"
    run("uv", "python", "install", "3.11", "--install-dir", runtimes, "--no-bin")
    runtime = dest / "runtime"
    next(
        x for x in runtimes.glob("cpython-*") if x.is_dir() and not x.is_symlink()
    ).rename(runtime)
    python = runtime / ("python.exe" if system == "Windows" else "bin/python3")
    run(
        "uv",
        "pip",
        "install",
        "--python",
        python,
        "--target",
        dest / "vendor",
        "--link-mode",
        "copy",
        "--only-binary",
        ":all:",
        "-r",
        here / "requirements.txt",
    )
    shutil.copytree(
        ROOT / "src",
        dest / "src",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )
    for f in ("main.py", "LICENSE", "THIRD_PARTY_NOTICES.md"):
        shutil.copy2(ROOT / f, dest)
    for f in ("launch.py", "smoke.py", "MODELS.md", "Apache-2.0.txt"):
        shutil.copy2(here / f, dest)
    for model in FILES:
        install_model(dest / "bundled", model)
    # Verify relocation in the installed copy, never against the checkout.
    if system == "Darwin":
        script(
            app / "MacOS/AIImageProcessor",
            'home=$(cd "$(dirname "$0")/../Resources" && pwd)',
        )
        (app / "Info.plist").write_bytes(
            plistlib.dumps(
                dict(
                    CFBundleExecutable="AIImageProcessor",
                    CFBundleName=name,
                    CFBundleIdentifier="io.github.superfrank666.ai-image-processor",
                    CFBundlePackageType="APPL",
                    CFBundleVersion=APP_VERSION,
                    CFBundleShortVersionString=APP_VERSION,
                    NSHighResolutionCapable=True,
                )
            )
        )
    elif system == "Linux":
        script(out / "root/usr/bin/ai-image-processor", "home=/opt/ai-image-processor")
        for f, target in [
            ("control", "DEBIAN/control"),
            (
                "ai-image-processor.desktop",
                "usr/share/applications/ai-image-processor.desktop",
            ),
        ]:
            path = out / "root" / target
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text((here / f).read_text().replace("@VERSION@", APP_VERSION))
    else:
        # Avoid shipping build-only C++ headers with paths beyond MAX_PATH.
        shutil.rmtree(dest / "vendor/torch/include", ignore_errors=True)


if __name__ == "__main__":
    assemble()
