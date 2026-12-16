"""Keep the original source checkout installer and its default model selection."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.models import main

if __name__ == "__main__":
    sys.exit(main(install_default=True))
