"""Run only the installed application with its private dependencies."""

import os
import shutil
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

base = Path(__file__).resolve().parent
sys.path[:0] = [str(base), str(base / "vendor")]
os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")
os.environ.setdefault("SSL_CERT_FILE", str(base / "vendor/certifi/cacert.pem"))


def seed_models():
    from src.core.config import MODELS_DIR
    from src.utils.model_download import FILES

    if os.environ.get("AIP_MODELS_DIR"):
        return
    for name in FILES:
        target = MODELS_DIR / name
        if target.exists():
            continue
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=MODELS_DIR) as temp:
            staged = Path(temp) / name
            shutil.copytree(base / "bundled" / name, staged)
            if not target.exists():
                staged.rename(target)


def start():
    from src.core.config import APP_HOME

    if sys.stderr is None:
        APP_HOME.mkdir(parents=True, exist_ok=True)
        sys.stdout = sys.stderr = (APP_HOME / "desktop.log").open("w", encoding="utf-8")
    seed_models()
    if sys.argv[1:2] == ["--models"]:
        from src.models import main

        return main(sys.argv[2:])
    if sys.platform == "win32" and "--no-ai" not in sys.argv:
        import torch  # noqa: F401 - initialize CPU DLLs before Qt
    from main import main

    if sys.argv[1:] == ["--self-test"]:
        from smoke import exercise

        sys.argv[1:] = ["--cpu"]
        main(on_ready=exercise)
    else:
        main()


if __name__ == "__main__":
    sys.exit(start())
