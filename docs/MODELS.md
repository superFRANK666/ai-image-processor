# 离线模型与设备自检

打开 **帮助 → 离线模型与设备**。程序在后台核对本机文件并显示首选设备。选中一行可查看缺失的文件和依赖，或复制该模型的安装命令。复制命令不会启动下载。需要定位权重时点击「打开目录」。

**实测相机模型** 会重新检查权重，再各自加载 MobileSAM 和 Depth Anything，对内置的 640 × 480 合成图推理。计时包括导入和加载。测试不读取当前照片，不改动编辑历史、选区或正在使用的相机缓存。可以取消检查，已开始的单次推理会先运行完。

**实测搜图与调色** 会比较红球、蓝球与对应英文及中文描述的相似度，再用两对短语验证 MiniLM。检查包括向量维度、数值、实际设备和匹配排序。中文测试复用 CLIP 产生的两条图像向量。两个实测按钮可以依次使用，结果会在本次查看期间保留。实拍样本测试见[图库验证](LIBRARY.md)。

选中 **Qwen 2.5** 所在行，可用两条固定短语直接测试冷暖色温。自检会释放编辑器缓存的语言模型，再加载标准权重。关闭自检后，下次提交描述时会重新按需加载。自检不会读照片，也不会生成配置文件。详见[本地文字调色](LLM_QUICKSTART.md)。

## 从命令行使用

在运行编辑器的 Python 环境中执行。安装软件包后可用 `ai-image-models` 替代 `python -m src.models`。

| 目的 | 命令 |
| --- | --- |
| 查看所有模型状态 | `python -m src.models` |
| 检查相机文件，输出 JSON | `python -m src.models --status --camera --json` |
| 核对中文搜图文件 | `python -m src.models --status --only clip multilingual` |
| 实测相机，报告设备、耗时、选区交并比和深度范围 | `python -m src.models --probe-camera --json` |
| 实测三个编码器，报告向量维度、匹配数量和最小分差 | `python -m src.models --probe-encoders --json` |
| 单独实测 SAM 2 的图像分割 | `python -m src.models --probe sam2 --json` |
| 单独实测 Qwen 的冷暖判断 | `python -m src.models --probe qwen --json` |
| 安装或续传相机权重 | `python -m src.models --camera` |
| 安装或续传搜图和调色编码器 | `python -m src.models --only clip multilingual minilm` |
| 安装以上五个标准模型 | `python -m src.models --all` |
| 另装可选的 SAM 2 | `python -m src.models --only sam2` |
| 另装可选的 Qwen | `python -m src.models --only qwen` |

`--status` 或 `--json` 会禁止下载。默认状态报告只提供清单，缺少可选模型也返回 0。指定 `--only`、`--camera` 或 `--all` 检查时，文件不完整或与标准版不符会返回 1。文件检查会列出未找到的 Python 包，实际加载仍可能受驱动或依赖版本影响。JSON 包含本机路径，分享前可先移除路径信息。

实测只运行通过校验的标准模型。所选组内每项都在首选设备推理成功才返回 0。跳过、失败或换用 CPU 会返回 1，并在报告中给出原因。设备按 CUDA、Apple MPS、CPU 的顺序选择。若需 CPU 基准，可在启动进程前设置 `AIP_DEVICE=cpu`，另设 `AIP_LOW_MEMORY=1` 可测试低内存模式。合成图和固定短语只用于检查调用链。

## 轻量启动

`python main.py --low-memory --no-ai` 适用于想节省内存或排查模型依赖问题的场景。也可以先设置 `AIP_LOW_MEMORY=1`、`AIP_NO_AI=1`。再次常规启动前请移除这些环境变量。两个选项彼此独立。

- 低内存模式限制缓冲区、缩略图并发和 OpenCV 并行，保留 AI 推理。可加 `--cpu` 将模型放在 CPU 上。诊断 JSON 的 `opencv_threads` 和 `torch_threads` 是库报告的线程设置，进程仍有 Qt 和其他工作线程。
- 停用模型时，状态栏会提示当前模式。可用规则调色、查找文件名、按颜色和画面特征筛选、手绘与导入选区、GrabCut、传统深度估计和批量导出。依赖模型的语义指令、文本搜图和索引重建暂不可用。自检仍可校验文件，实测会跳过。
- 已有语义记录或旧版未标记的记录重复导入时只更新分组，保留原有特征。新照片使用传统特征。如果磁盘中的照片有变动，或想为新照片启用语义检索，请在恢复常规模式后重建索引。

## 选择与恢复

| 标识 | 用途 | 约占空间 |
| --- | --- | ---: |
| `mobile-sam` | 抠图和主体分割，也可使用手绘与 GrabCut | 39 MiB |
| `depth-anything-small` | 单图深度推理 | 95 MiB |
| `clip` | 图像特征及英文文本特征 | 579 MiB |
| `multilingual` | 多语言文本特征，中文搜图需同时安装 `clip` | 518 MiB |
| `minilm` | 调色风格的语义匹配，缺少时沿用规则 | 476 MiB |
| `sam2` | 可选，在「模型设置 → 主体识别」选择，仅用于静态照片 | 149 MiB |
| `qwen` | 可选，Qwen2.5-1.5B-Instruct 调色 | 2.89 GiB |

相机清单位于 [model_download.py](../src/utils/model_download.py)，三个编码器的 32 个文件记录在 [encoder_files.json](../src/utils/encoder_files.json)。两个可选模型的 12 个文件记录在 [optional_files.json](../src/utils/optional_files.json)。清单固定仓库版本、文件大小和 SHA-256。`--all` 保持原有的五模型范围，另外两个模型按需单独安装。

在设备自检中选择 SAM 2 所在行可单独实测。使用已验证的 Torch、torchvision 与 `transformers>=4.57,<5` 组合，操作见[主体抠图](CUTOUT.md)。安装可选权重不会改变编辑器的默认方式。选择 Qwen 即可使用标准模型。若希望「自动」模式也调用语言模型，请参考[配置说明](LLM_CONFIG_GUIDE.md)。

安装前请备份同名的自定义权重。安装器只在完整文件通过校验后替换目标。中断后再次运行同一条命令即可。大于 128 MiB 的文件会请求最多 32 MiB 的分段。服务器不支持断点时可能重新传输已接收的部分。安装器保留有效的 `.part` 进度，也会尝试复用旧版安装器中摘要相同的未完成文件。多个进程写同一文件时会排队，等待超时可稍后重试。目录中的隐藏锁文件可保留，进程结束时系统释放文件锁。

安装后重启应用。先前使用传统特征建库，或只装了多语言文本模型时，请从图库重建索引。文件检查只覆盖下方模型目录，外部 Hub 缓存中的副本可能仍可被部分加载器使用。

## 数据位置

源码和可编辑安装默认沿用项目目录。安装 wheel 时，应用工作目录随系统选择。

| 系统 | 默认工作目录 |
| --- | --- |
| macOS | `~/Library/Application Support/ai-image-processor` |
| Windows | `%LOCALAPPDATA%\ai-image-processor` |
| Linux | `$XDG_DATA_HOME/ai-image-processor`，未指定绝对路径时使用 `~/.local/share/ai-image-processor` |

工作目录下的 `models/` 存放模型，`data/image_index/` 存放图库索引，`llm_config.json` 为可选配置。配置中已存在的相对模型目录和卸载缓存目录按配置文件所在目录解析。编辑器启动时保留调用方的当前目录。

- 启动前设置 `AIP_HOME` 可覆盖工作目录，配方随之存入 `data/recipes/`。未设置时仍使用 Qt 应用数据目录下的 `recipes/`。
- `AIP_MODELS_DIR` 直接指定权重根目录，优先于 `AIP_HOME` 下的 `models/`。请为编辑器和安装命令使用相同的环境变量。
- 切换位置不会移动或删除旧文件。若旧版 wheel 的文件留在软件包目录，可把变量指向旧位置或自行复制到可写目录。
