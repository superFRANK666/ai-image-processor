# 本地文字调色

有些指令只需要规则。打开照片，在调色面板选择 **仅规则**，输入「提高曝光，降低对比度」，点击「应用」。状态栏会显示使用的方式。想用一句场景描述探索配色时，可试用下面的可选模型。

## 启用 Qwen

在编辑器使用的 Python 环境中操作。安装前先备份模型目录中同名的自定义文件。完整权重和分词器约 2.89 GiB，运行时还需数 GiB 可用内存。

```sh
python -m pip install torch "transformers>=4.57,<5" safetensors
python -m src.models --only qwen
python -m src.models --probe qwen --json
```

下载中断后重复第二条命令。自检只读本机文件，检查 SHA-256，通过后执行两次生成。查看结果中的 `probe.state`、`device`、`warm` 和 `cool`。也可以打开「帮助 → 离线模型与设备」，选中 Qwen 2.5，点击实测按钮。

1. 运行 `python main.py`，打开照片。在「模型设置 → 文字调色」选择 **Qwen**。这个选择只在当前会话生效，无需修改配置。
2. 输入「像被黄昏的阳光照亮一样温暖」，点击「应用」。第一次会校验并加载模型。可以点击「取消」。读入大文件或迁移设备时可能需要等当前步骤完成。
3. 查看状态栏中的方式与设备，对比画面并调整滑块。可以撤销，也可以把效果保存成[配方](BATCH_EXPORT.md)供多张照片使用。
4. 切换到 **仅规则** 可释放语言模型。CPU 推理时想减少内存占用可用 `python main.py --cpu --low-memory` 启动。完全停用模型可用 `python main.py --low-memory --no-ai`。

[三种方式和参数说明](LLM_COLOR_GUIDE.md) · [为自动模式启用本地模型](LLM_CONFIG_GUIDE.md) · [模型目录和离线检查](MODELS.md)
