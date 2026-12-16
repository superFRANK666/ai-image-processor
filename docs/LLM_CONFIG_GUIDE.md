# 自动模式的语言模型配置

直接在面板选择 **Qwen** 会使用已校验的标准模型，与本文件的设置无关。只有希望 **自动** 在处理场景描述时也尝试本地语言模型，才需要配置。

## 使用标准模型

按[快速开始](LLM_QUICKSTART.md)安装模型。将仓库中的 [llm_config.example.json](../llm_config.example.json) 复制为应用工作目录下的 `llm_config.json`。保留已有配置时可将下面字段合并进去。应用不自动创建或改写该文件。

```json
{
  "enabled": true,
  "model_name": "Qwen/Qwen2.5-1.5B-Instruct",
  "device": "auto"
}
```

使用 UTF-8 保存，重新启动或切换文字方式后返回「自动」。只有布尔值 `true` 才会启用语言模型。禁用时将其改为 `false`。从源码运行时工作目录默认是项目根目录。安装包用户可在[设备自检](MODELS.md)中查看位置，或通过 `AIP_HOME` 指定。

## 使用已有模型

| 字段 | 作用 |
| --- | --- |
| `model_name` | 已存在的模型目录或本机缓存中的模型名。相对目录优先从配置文件所在处查找。也可使用模型根目录下与名称末段相同的文件夹 |
| `device` | `auto` 依次检查 CUDA、MPS 和 CPU。也能指定 `cpu`、`cuda` 或 `mps`。启动选项 `--cpu` 优先 |
| `quantization` | 在支持的 CUDA 环境启用 4 位或 8 位加载。4 位计算精度可选 `float16`、`bfloat16`、`float32` |
| `max_memory` | 供自动分配模型层使用的设备内存预算。JSON 中的 `"0"` 对应第一张 GPU，兼容旧配置中的 `"gpu"`。不要用两个键指向同一张卡 |
| `offload_folder` | 自动分配时的磁盘缓存目录。相对路径按配置文件所在目录解析，需有足够的可用空间和写入权限 |

自定义模型须能通过 Transformers 的因果语言模型接口载入，分词器须支持对话模板，输出需符合[调色格式](LLM_COLOR_GUIDE.md)。只使用可信来源的本地权重。加载时禁止远程代码，缺少文件不会触发联网下载。标准模型的校验结果不能说明自定义模型可用。

## 可选 CUDA 配置

以下是一种配置写法。本次未在 NVIDIA 设备上实测。请先确认本机环境支持 Accelerate 和 bitsandbytes。预算需结合模型、系统占用和显卡调整。内存分配只针对权重，运行时的输入、缓存和照片还需额外空间。

```json
{
  "enabled": true,
  "model_name": "models/my-instruct-model",
  "device": "cuda",
  "quantization": {
    "enabled": true,
    "bits": 4,
    "compute_dtype": "float16"
  },
  "max_memory": {"0": "6GiB", "cpu": "8GiB"}
}
```

开启量化、设置内存预算或提供卸载目录后会使用自动分配。这些配置在 CPU 和 MPS 下会停止加载，以免意外载入整份未量化权重。改用 CPU 或 MPS 时请移除这三项。自动模式若无法获得有效的语言模型结果，会继续用本地匹配，状态栏会标记实际方式。

