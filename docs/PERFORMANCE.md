# 第二轮性能验证

后续新增的[批量导出实测与复测方法](BATCH_EXPORT.md)包含 JPEG 解码及落盘。新版本已将颗粒改为固定随机序列，以下结果记录第二轮测试时的实现。

本轮在 Apple M5、16 GB 统一内存、macOS arm64、Python 3.9.6 上执行。测试用本地生成的图像，未上传用户照片或模型权重。下面的数字是本机测量，不能用于预测其他设备的绝对耗时。

## 相机模型实测

安装相机依赖后运行以下命令。本轮使用 Torch 2.8.0、torchvision 0.23.0、Transformers 4.55.4 和 timm 1.0.30。仅测试相机时可以从轻量依赖环境开始。

```sh
python -m pip install torch torchvision transformers timm safetensors
python scripts/download_all_models.py --camera
python scripts/benchmark_camera.py --device cpu --output cpu.npz
python scripts/benchmark_camera.py --device mps --output mps.npz
AIP_LOW_MEMORY=1 python scripts/benchmark_camera.py --device cpu --threads 1
```

NVIDIA 设备使用 `--device cuda`。脚本检查模型类型、实际设备、输出形状及数值。退回传统算法或其他设备时会报错。首次推理计时不含导入和加载权重，预热后取 3 次中位数。每次分割都会改变背景中的一个像素，确保重新计算图像特征。

| 模式 | 深度首次 / 稳态，毫秒 | MobileSAM 首次 / 稳态，毫秒 |
| --- | ---: | ---: |
| CPU 默认线程 | 177.23 / 148.56 | 338.77 / 321.64 |
| Apple GPU，MPS | 1760.01 / 62.97 | 3689.04 / 108.12 |
| CPU 单线程，低内存 | 91.71 / 75.41 | 603.51 / 587.34 |

同一幅 640 × 480 合成场景，默认模式下 CPU 与 GPU 的归一化深度平均绝对误差为 1.36 × 10⁻⁷，分割掩码逐像素相同，掩码与目标圆形的交并比为 0.9935。MPS 首次推理明显更慢，连续处理才显示优势。单一场景仅用于验证连接和数值一致性，不能代表真实照片集精度。

通过主窗口后台任务另测了 6000 × 4000 输入。MPS 生成 43,520 个顶点，框选返回 4000 × 6000 掩码。该次 Qt 离屏进程峰值 RSS 约 1013 MiB。进程 RSS 不等于 GPU 内存总量。

## 大图调色

```sh
python scripts/benchmark_grading.py 6000 4000
python scripts/benchmark_grading.py 6000 4000 --low-memory
python scripts/benchmark_grading.py 12000 8000
```

用固定随机种子 57 和同一组曝光、色温、对比度、高光、阴影、饱和度、暗角参数，每次启动独立进程。OpenCV 使用单线程，统计调色调用耗时和进程峰值 RSS，未计入文件解码和 Qt 显示。基线为 d0f3164 的整图实现。表内为单次运行，速度会随系统负载波动。

| 分辨率 | 模式 | 耗时，秒 | 峰值 RSS，MiB |
| --- | --- | ---: | ---: |
| 6000 × 4000 | 基线 | 1.335 | 1797.2 |
| 6000 × 4000 | 默认分块 | 0.913 | 271.0 |
| 6000 × 4000 | 低内存分块 | 0.988 | 211.5 |
| 12000 × 8000 | 默认分块 | 3.327 | 681.8 |

前三项结果 SHA-256 均为 `678dd05747bee2f1a936af9a1073cdcf269b042536586363d50fe245240a6f4d`。清晰度使用重叠边缘，暗角用整图坐标，去雾先扫描全局直方图再处理，因此开启去雾会增加计算时间。随机颗粒不保证两次输出相同。

## 运行选项和取舍

- `python main.py --low-memory` 缩小缓冲区，限制 OpenCV 线程和缩略图并发，撤销与重做每栈上限从 192 MiB 降为 64 MiB。原图与调色输出保留完整尺寸。特征和建模中间图长边上限从 1536 降至 768，深度网络输入长边从 518 降至 336，动画帧从 800 × 600 降至 480 × 360。此设置也影响动画导出分辨率。低内存深度与默认 CPU 结果的平均绝对误差为 0.01988。
- `python main.py --cpu` 强制使用 CPU，可与低内存选项组合。未安装模型时仍可使用传统算法。相机按需分别加载深度和分割模型，状态栏会显示单图建模和分割实际使用的后端。
- 仍需为原图、结果、显示和动画帧预留内存。单线程和低内存模式是在同一台 M5 上模拟资源受限，未用独立低配电脑测试。未验证 CUDA、Open3D、真实 Qwen、CLIP 和 MiniLM 权重及各种平台的原生视频编码器。

## 弱网和集成测试

- 相机权重使用固定版本的官方文件，先写入 .part，通过字节数和 SHA-256 后再替换目标。重试采用指数退避，最多尝试四次。两处下载源均实测从第 65536 字节返回 HTTP 206。已有自定义相机权重请先备份，执行安装命令会把与固定校验值不同的文件替换为标准版本。
- 本地 HTTP 服务器模拟 503、传输一半断开、忽略 Range 和内容损坏。测试验证续传偏移、重试次数、原文件保留和已验证文件免下载。没有模拟真实移动网络拥塞。
- 其他模型使用 Hugging Face 的本地缓存和最多两个并发下载，运行期从本地加载。可用 `python scripts/download_all_models.py --only clip multilingual` 单独下载检索模型。Qwen 使用 `--only qwen`，仍需在配置中启用。可选 SAM2 仅供下载，当前相机使用 MobileSAM。
- `python -m pytest -q -W error::RuntimeWarning` 在本机通过 33 项测试。ChromaDB 1.0.21 验证了真实临时库写入、重复导入、分组、重开和查询。ONNX 1.17.0 与 ONNX Runtime 1.19.2 使用确定性非方形测试图验证接口，未使用生产 ONNX 权重。缺少相应依赖时这两项测试会跳过。
