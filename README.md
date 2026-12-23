# AI Image Processor (v1.0.0)

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](./LICENSE)

AI Image Processor is a desktop application for local AI-powered image workflows, including:
- Natural-language color grading
- Interactive tone curves, portable recipes and batch export
- Subject cutouts with brush corrections and replaceable backgrounds
- Image library indexing and semantic retrieval
- Single-image and object-focused 3D generation

The project is designed for local/offline usage after model download, with a PySide6 GUI and modular AI backends.

[主体抠图、局部调色与换背景](docs/CUTOUT.md) · [曲线、配方库与批量导出](docs/BATCH_EXPORT.md) · [按色搜图与语义调色](docs/LIBRARY.md) · [离线模型与设备自检](docs/MODELS.md) · [性能实测与设备选择](docs/PERFORMANCE.md) · [桌面编辑器审查](docs/EDITOR_REVIEW.md)

## Desktop installers

Download a tested **Windows x64 EXE**, **macOS PKG for Apple Silicon or Intel** or **Ubuntu 22.04+ amd64 DEB** from [GitHub Releases](https://github.com/superFRANK666/ai-image-processor/releases). Verify the file against the accompanying SHA256SUMS.txt. The Windows installer is per-user. The macOS installer places the app in Applications. On Ubuntu, run `sudo apt install ./AI-Image-Processor-1.0.0-Linux-amd64.deb` from the download directory. These packages have no publisher signature or Apple notarization.

The private Python and Qt runtime needs no system Python. The first run seeds MobileSAM and Depth Anything Small in the per-user model directory unless `AIP_MODELS_DIR` is set. Use **帮助 → 离线模型与设备** to inspect weights or copy the command to install additional models. Paste the command into Command Prompt on Windows or Terminal on macOS/Linux. The desktop packages use CPU PyTorch on Windows, Linux and Intel Macs, support MPS on Apple Silicon and use the built-in 3D renderer.

Maintainers can run **Desktop installers** in Actions. Each job installs the generated package on a fresh runner, checks the UI, image round-trip and actual local inference, then uploads the tested installer. A full unsigned run stages all four installers and SHA-256 checksums in a draft. For Windows Authenticode or Apple Developer ID signing and notarization, see the [signing workflow](packaging/desktop/SIGNING.md).

## Desktop workspaces

Use the left navigation to switch between **调色** (grading), **主体与背景** (selection and backgrounds), **3D 创作** (mesh and animation) and **图库** (library). The first two share a zoomable canvas. Scroll to zoom and drag with the middle button to pan. **视图** can hide either sidebar. Adjusting color preserves the selection and the last render. Regenerate a marked preview before exporting if you want the latest edits.

Switch between light and dark with the sun or moon button. Choose **视图 → 减少动效** to skip transitions. Low-memory mode skips them automatically. The desktop app remembers your theme, motion preference and library thumbnail size on this device.

- Type an exact value beside a grading slider or adjust it with the arrow keys.
- In **对比**, drag the divider or move it with Left and Right. Hold Shift for larger steps and press Home to center it.
- In **主体与背景**, adjust the overlay color and opacity to inspect edges. These controls only change the preview.
- In **图库**, use the size slider to resize thumbnails while keeping your selection.

Use **保存** to save the current document, **另存为** to change its path, or **导出 → 图片副本** to keep editing the original. The export menu also offers masks, transparent images, frames, animated or static models and video.

## Key Features

- Drag-and-drop opening, fit-to-window preview and a draggable comparison divider
- Keep 8-bit transparency across grading, comparison, undo and PNG, WebP or TIFF saves
- Jump through grading history, recover saved edits and replay large frames within a bounded undo cache
- Copy and paste validated JSON grading settings
- Cancellable batch import and index rebuild, with background thumbnail decoding
- Luminance and RGB histograms, editable curves and per-photo automatic levels
- Local grading recipes, JSON exchange, and non-overwriting JPEG / PNG / WebP export
- Choose automatic, rules-only or [local Qwen grading](docs/LLM_QUICKSTART.md), cancel inference and see which backend ran
- Local image library management with semantic + visual feature search
- Filter by palette, orientation, brightness or saturation in the shared library and picker
- Run separate synthetic camera and encoder checks with device and fallback reporting
- 3D mesh and animation generation from images (depth + segmentation workflow)
- [Scrub a turntable, save individual frames or export self-contained animated GLB and glTF files](docs/TURNTABLE.md)
- Point, box and freehand selection with MobileSAM or optional SAM 2, with alternative outlines from one inference
- Refine masks, export transparent PNGs, blur or replace the background, and reuse a corrected selection in 3D
- Import full-size grayscale masks or reuse an existing alpha channel without running segmentation
- Give subjects and backgrounds independent looks, swap recipes and compare against the original before exporting
- Chinese-path-safe image I/O utilities
- Lazy/asynchronous model loading to reduce UI startup blocking

## Tech Stack

- Language: Python 3.9+
- GUI: PySide6 (Qt for Python)
- Imaging: OpenCV, Pillow, scikit-image, NumPy
- AI/ML: PyTorch, Transformers, Sentence-Transformers, ONNX Runtime, MobileSAM
- Retrieval/Storage: ChromaDB
- 3D: Open3D, trimesh

## Project Structure

```text
AIImageProcessor/
├── main.py
├── requirements.txt
├── pyproject.toml
├── llm_config.example.json
├── run.bat
├── run.sh
├── src/
│   ├── ai/
│   ├── core/
│   ├── mobile_sam/
│   ├── ui/
│   └── utils/
├── scripts/
│   ├── setup.bat
│   ├── setup.sh
│   └── download_all_models.py
├── docs/
└── submission/
```

## Setup and Installation

### 1. Create environment

Windows:
```powershell
python -m venv venv
venv\Scripts\activate
```

Linux/macOS:
```bash
python3 -m venv venv
source venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

Optional GPU ONNX runtime:
- Replace `onnxruntime` with `onnxruntime-gpu` in your environment.

### 3. Check and install models

Open **帮助 → 离线模型与设备** to check local files, copy an installation command, or run the camera and retrieval models on synthetic images and sample prompts. To do the same from a terminal, choose the commands you need. Back up custom weights before installing. A verified download replaces a mismatched file.

```bash
python -m src.models --status
python -m src.models --camera
python -m src.models --probe-camera --json
python -m src.models --only clip multilingual minilm
python -m src.models --probe-encoders --json
```

Use `python -m src.models --all` for the five standard models. The original checkout installer `python scripts/download_all_models.py` is also supported. Downloads resume from partial files. SAM 2 and Qwen are separate optional downloads.

To use SAM 2 on still photos, install Torch, torchvision and a compatible Transformers version in the same environment. Then select **SAM 2** under **模型设置 → 主体识别**. **自动** keeps MobileSAM as the default and falls back to traditional selection. See [cutout examples and benchmarks](docs/CUTOUT.md).

```bash
python -m pip install "transformers>=4.57,<5"
python -m src.models --only sam2
python -m src.models --probe sam2 --json
```

Source and editable installs keep the existing project directories. Wheel installs use per-user storage. Set `AIP_HOME` to change the workspace or `AIP_MODELS_DIR` to share weights across installations. See the [offline diagnostic guide](docs/MODELS.md) for paths, verification levels and exit codes.

Model weights are intentionally not tracked in Git. The retrieval backend loads cached or local CLIP encoders only. After upgrading from a text-only CLIP installation, rerun the download script and rebuild the library index once. Without ChromaDB the library is temporary.

### Lightweight development and tests

For rule-based grading, temporary indexing, CPU mesh generation and the offline test suite, use a separate environment and run the following commands.

```bash
python -m pip install PySide6-Essentials numpy opencv-python-headless Pillow pytest
python -m pytest -q
```

## Run

Recommended:
```bash
python main.py
```

Helper launchers:
- Windows: `run.bat`
- Linux/macOS: `bash run.sh`

Use `python main.py --low-memory` to reduce working memory and animation resolution. Add `--cpu` to run models on the CPU. For a lighter session, run `python main.py --low-memory --no-ai`. This skips model loading and retains manual tools, rule-based edits, colour filters, GrabCut and traditional depth estimation. See [measurements and limitations](docs/PERFORMANCE.md).

For batch export, drag a folder into the editor or use the toolbar's **批量导出** action. The headless command also accepts JSON recipes exported from the editor. It writes new copies and never overwrites existing files.

```bash
python -m src.batch ./photos -o ./exports --auto --max-edge 2048 --format webp --dry-run
python -m src.batch ./photos -o ./exports --auto --max-edge 2048 --format webp
```

Useful flags:
```bash
python main.py --check-deps
python main.py --debug
```

## LLM Configuration (Optional)

Install Qwen2.5-1.5B-Instruct in the same environment as the editor. The download takes about 2.89 GiB. Inference needs several GiB more in memory.

```bash
python -m src.models --only qwen
python -m src.models --probe qwen --json
```

Select **Qwen** under **模型设置 → 文字调色** to use the verified model for the current session. Only the description goes to the local text model. Select **仅规则** to release it and use rules. **自动** handles explicit adjustment directions with rules and defaults to rules and optional MiniLM for other descriptions. To enable a language model in automatic mode, use [the configuration example](llm_config.example.json) in your [app data directory](docs/MODELS.md). See [the configuration guide](docs/LLM_CONFIG_GUIDE.md) for local model paths and CUDA options.

## Testing and Validation

The desktop test workflow runs on Ubuntu, macOS and Windows. Use these checks locally.
```bash
python -m pytest -q -W error::RuntimeWarning
python -m compileall -q main.py src scripts
python main.py --check-deps
```

## Build / Packaging Notes

- Python packaging metadata is defined in `pyproject.toml`.
- Installed commands include `ai-image-processor`, `ai-image-models` and `ai-image-batch`.
- For GitHub publication, do not commit:
  - virtual environments
  - model files under `models/`
  - local config files such as `llm_config.json`

## Documentation

Additional docs are available under `docs/`, including:
- LLM quickstart and configuration guides
- performance and optimization notes
- code review notes from previous iterations

## License

MIT License. See [LICENSE](./LICENSE).

For vendored third-party code notices, see [THIRD_PARTY_NOTICES.md](./THIRD_PARTY_NOTICES.md).

