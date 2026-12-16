"""Locate the checkout or a per-user workspace without writing on import."""

import os
import sys
from pathlib import Path


def user_home(platform, home, env):
    if platform == "darwin":
        base = home / "Library" / "Application Support"
    elif platform == "win32":
        base = Path(env.get("LOCALAPPDATA") or home / "AppData" / "Local")
    else:
        base = Path(env.get("XDG_DATA_HOME", ""))
        if not base.is_absolute():
            base = home / ".local" / "share"
    return base / "ai-image-processor"


def locations(project_root):
    override = os.environ.get("AIP_HOME", "").strip()
    if override:
        root = Path(override).expanduser().absolute()
    elif (project_root / "pyproject.toml").is_file() and (
        project_root / "scripts" / "download_all_models.py"
    ).is_file():
        # Source and editable installs keep the existing index and weights.
        root = project_root
    else:
        # A wheel can be installed in a read-only or shared site-packages.
        root = user_home(sys.platform, Path.home(), os.environ)
    models = os.environ.get("AIP_MODELS_DIR", "").strip()
    return root, Path(models).expanduser().absolute() if models else root / "models"
