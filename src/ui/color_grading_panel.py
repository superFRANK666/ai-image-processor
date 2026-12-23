"""
调色面板
支持自然语言输入和参数手动调整
"""

from PySide6.QtCore import (
    QEasingCurve,
    QPropertyAnimation,
    QSignalBlocker,
    Qt,
    QTimer,
    Signal,
)
from PySide6.QtWidgets import (
    QComboBox,
    QDoubleSpinBox,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLayout,
    QLineEdit,
    QMenu,
    QPushButton,
    QScrollArea,
    QSlider,
    QVBoxLayout,
    QWidget,
)

# 使用相对导入
from ..ai import ColorGradingParams
from ..core.recipes import RANGES, parse_clipboard
from ..core.runtime import models_enabled
from .recipe_bar import RecipeBar
from .style_sheet import role
from .tone_curve import ToneCurvePanel
from .ui_utils import ElidedLabel, WheelBlocker
from .visuals import icon, motion


class ParamSlider(QWidget):
    """参数滑块组件"""

    value_changed = Signal(float)

    def __init__(
        self,
        name: str,
        min_val: float,
        max_val: float,
        default: float = 0,
        decimals: int = 2,
        suffix: str = "",
    ):
        super().__init__()

        self.default = default
        self.min_val = min_val
        self.max_val = max_val
        self.decimals = decimals
        self.scale = 10**decimals

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 2, 0, 2)
        layout.setSpacing(8)  # 增加间距避免元素重叠

        # 标签
        self.label = QLabel(name)
        self.label.setMinimumWidth(80)  # 增大最小宽度以避免文字被截断
        self.label.setFixedWidth(80)  # 固定宽度确保对齐
        layout.addWidget(self.label)

        # 滑块
        self.slider = QSlider(Qt.Horizontal)
        self.slider.setRange(int(min_val * self.scale), int(max_val * self.scale))
        self.slider.setValue(int(default * self.scale))
        self.slider.valueChanged.connect(self._on_slider_changed)

        # 禁用滚轮
        self._wheel_blocker = WheelBlocker(self)
        self.slider.installEventFilter(self._wheel_blocker)

        layout.addWidget(self.slider)

        self.slider.setAccessibleName(name)
        self.label.setBuddy(self.slider)
        self.numeric = QDoubleSpinBox()
        self.numeric.setAccessibleName(name + "精确值")
        self.numeric.setObjectName("value")
        self.numeric.setFixedWidth(64)
        self.numeric.setButtonSymbols(QDoubleSpinBox.NoButtons)
        self.numeric.setAlignment(Qt.AlignCenter)
        self.numeric.setDecimals(decimals)
        self.numeric.setRange(min_val, max_val)
        self.numeric.setSingleStep(1 / self.scale)
        self.numeric.setValue(default)
        self.numeric.setSuffix(suffix)
        self.numeric.setKeyboardTracking(False)
        self.numeric.installEventFilter(self._wheel_blocker)
        self.numeric.valueChanged.connect(
            lambda v: self.slider.setValue(round(v * self.scale))
        )
        layout.addWidget(self.numeric)
        gradient = {
            "色温": "stop:0 #5198ff, stop:0.5 #b2adbb, stop:1 #ffb14a",
            "色调": "stop:0 #43c78a, stop:0.5 #b2adbb, stop:1 #ee72d0",
            "色相偏移": "stop:0 #ee7272,stop:.17 #ebce55,stop:.34 #43ca86,stop:.5 #56ccea,stop:.66 #6a7fff,stop:.83 #dd78ec,stop:1 #ee7272",
        }.get(name)
        if gradient:
            self.slider.setStyleSheet(
                "QSlider::groove:horizontal:enabled {background: qlineargradient(x1:0,y1:0,x2:1,y2:0,"
                + gradient
                + ");} QSlider::sub-page:horizontal:enabled {background: transparent;}"
            )

    def _on_slider_changed(self, value: int):
        """滑块值改变"""
        real_value = value / self.scale
        with QSignalBlocker(self.numeric):
            self.numeric.setValue(real_value)
        self.value_changed.emit(real_value)

    def get_value(self) -> float:
        """获取当前值"""
        return self.slider.value() / self.scale

    def set_value(self, value: float):
        """设置值"""
        self.slider.blockSignals(True)
        self.slider.setValue(round(value * self.scale))
        self.slider.blockSignals(False)
        with QSignalBlocker(self.numeric):
            self.numeric.setValue(self.get_value())

    def reset(self):
        """重置到默认值"""
        self.slider.setValue(round(self.default * self.scale))


class ColorGradingPanel(QWidget):
    """调色面板"""

    params_changed = Signal(object)  # ColorGradingParams
    text_input_submitted = Signal(str)
    find_similar_requested = Signal()
    upload_reference_requested = Signal()  # 请求选择参考图片

    def __init__(self):
        super().__init__()

        # 防抖定时器 - 优化滑块调节性能
        self._debounce_timer = QTimer(self)
        self._debounce_timer.setSingleShot(True)
        self._debounce_timer.setInterval(150)  # 150ms 防抖延迟
        self._debounce_timer.timeout.connect(self._emit_params_changed)

        self._setup_ui()
        self._connect_signals()

    def _setup_ui(self):
        """设置UI"""
        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(6)

        # 自然语言输入区域
        nlp_group = QGroupBox("一句话调色")
        nlp_group.setObjectName("prompt")
        nlp_layout = QVBoxLayout(nlp_group)

        # 输入框
        input_layout = QHBoxLayout()
        self.text_mode = QComboBox(self)
        self.text_mode.hide()
        self.text_mode.setAccessibleName("文字调色方式")
        self.text_mode.addItem("自动", "auto")
        self.text_mode.addItem("仅规则", "rules")
        self.text_mode.addItem("Qwen", "qwen")
        self.text_mode.setToolTip(
            "自动优先处理明确指令，其余描述按配置使用本地语言模型或 MiniLM。\n"
            "仅规则无需模型。Qwen 使用单独安装的标准 1.5B 模型，首次加载需要数 GB 内存。\n"
            "切换方式将释放上一种方式的解析器，本次选择不会写入配置。"
        )
        self._mode_wheel = WheelBlocker(self.text_mode)
        self.text_mode.installEventFilter(self._mode_wheel)
        if not models_enabled():
            self.text_mode.setCurrentIndex(self.text_mode.findData("rules"))
            self.text_mode.setEnabled(False)
            self.text_mode.setToolTip("本次启动已停用 AI 模型")

        self.text_input = QLineEdit()
        self.text_input.setPlaceholderText("例如：暖调，提高对比度")
        input_layout.addWidget(self.text_input, 1)

        self.apply_btn = QPushButton("应用")
        self.apply_btn.setMinimumWidth(60)
        self.apply_btn.setProperty("primary", True)
        self.apply_btn.setProperty("glyph", "spark")
        input_layout.addWidget(self.apply_btn)
        nlp_layout.addLayout(input_layout)

        self.recipes = RecipeBar(self.get_params)
        self.recipes.applied.connect(self._apply_params)
        self.recipes.message.connect(self.set_reference_status)
        layout.addWidget(nlp_group)
        style_group = QGroupBox("风格与配方")
        style_layout = QVBoxLayout(style_group)
        style_layout.addWidget(self.recipes)

        reference = QPushButton("参考图调色")
        reference.setProperty("glyph", "image")
        menu = QMenu(reference)
        menu.addAction("从本地或图库选择…", self.upload_reference_requested.emit)
        menu.addAction("在图库查找相似图片…", self.find_similar_requested.emit)
        reference.setMenu(menu)
        style_layout.addWidget(reference)

        # 参考图片状态标签
        self.reference_status_label = ElidedLabel()
        self.reference_status_label.hide()
        self.reference_status_label.setObjectName("hint")
        style_layout.addWidget(self.reference_status_label)
        layout.addWidget(style_group)

        # 参数调整区域 (可滚动)
        self.parameters = scroll_area = QScrollArea()
        scroll_area.setWidgetResizable(True)
        scroll_area.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)

        params_widget = QWidget()
        params_layout = QVBoxLayout(params_widget)
        params_layout.setContentsMargins(0, 2, 0, 2)
        params_layout.setSpacing(5)

        self.tone = ToneCurvePanel()
        self.tone.graph.edited.connect(self._on_param_changed)
        params_layout.addWidget(self.tone)

        # 基础调整
        basic_group = QGroupBox("基础调整")
        basic_layout = QVBoxLayout(basic_group)

        self.exposure_slider = ParamSlider("曝光", -2.0, 2.0, 0.0, 2)
        basic_layout.addWidget(self.exposure_slider)

        self.contrast_slider = ParamSlider("对比度", 0.5, 2.0, 1.0, 2)
        basic_layout.addWidget(self.contrast_slider)

        self.highlights_slider = ParamSlider("高光", -100, 100, 0, 0)
        basic_layout.addWidget(self.highlights_slider)

        self.shadows_slider = ParamSlider("阴影", -100, 100, 0, 0)
        basic_layout.addWidget(self.shadows_slider)

        self.whites_slider = ParamSlider("白色", -100, 100, 0, 0)
        basic_layout.addWidget(self.whites_slider)

        self.blacks_slider = ParamSlider("黑色", -100, 100, 0, 0)
        basic_layout.addWidget(self.blacks_slider)

        params_layout.addWidget(basic_group)

        # 颜色调整
        color_group = QGroupBox("颜色调整")
        color_layout = QVBoxLayout(color_group)

        self.temperature_slider = ParamSlider("色温", -100, 100, 0, 0)
        color_layout.addWidget(self.temperature_slider)

        self.tint_slider = ParamSlider("色调", -100, 100, 0, 0)
        color_layout.addWidget(self.tint_slider)

        self.vibrance_slider = ParamSlider("自然饱和度", -100, 100, 0, 0)
        color_layout.addWidget(self.vibrance_slider)

        self.saturation_slider = ParamSlider("饱和度", 0.0, 2.0, 1.0, 2)
        color_layout.addWidget(self.saturation_slider)

        self.hue_slider = ParamSlider("色相偏移", -180, 180, 0, 0, "°")
        color_layout.addWidget(self.hue_slider)

        params_layout.addWidget(color_group)

        # 效果
        effects_group = QGroupBox("效果")
        effects_layout = QVBoxLayout(effects_group)

        self.clarity_slider = ParamSlider("清晰度", -100, 100, 0, 0)
        effects_layout.addWidget(self.clarity_slider)

        self.dehaze_slider = ParamSlider("去雾", -100, 100, 0, 0)
        effects_layout.addWidget(self.dehaze_slider)

        self.vignette_slider = ParamSlider("暗角", 0, 100, 0, 0)
        effects_layout.addWidget(self.vignette_slider)

        self.grain_slider = ParamSlider("颗粒", 0, 100, 0, 0)
        effects_layout.addWidget(self.grain_slider)

        self.fade_slider = ParamSlider("褪色", 0, 1.0, 0, 2)
        effects_layout.addWidget(self.fade_slider)

        more = QPushButton("高级效果")
        more.setCheckable(True)
        self.more = more
        self.effects = effects_group
        # Animate a clipping viewport, keeping the controls at their natural height.
        self.effects_clip = QWidget()
        clip = QVBoxLayout(self.effects_clip)
        clip.setContentsMargins(0, 0, 0, 0)
        clip.setSizeConstraint(QLayout.SetNoConstraint)
        clip.addWidget(effects_group)
        self.reveal = QPropertyAnimation(self.effects_clip, b"maximumHeight", self)
        self.reveal.setDuration(170)
        self.reveal.setEasingCurve(QEasingCurve.OutCubic)
        self.reveal.finished.connect(self._finish_reveal)
        self.parameters.verticalScrollBar().rangeChanged.connect(self._follow_reveal)
        more.setProperty("glyph", "down")
        more.toggled.connect(self._expand)
        effects_group.hide()
        params_layout.addWidget(more)
        self.effects_clip.hide()
        params_layout.addWidget(self.effects_clip)

        params_layout.addStretch()
        scroll_area.setWidget(params_widget)
        layout.addWidget(scroll_area)

        for group in (basic_group, color_group, effects_group):
            reset = QPushButton("重置本组")
            reset.setObjectName("resetGroup")
            reset.setAccessibleName("重置" + group.title())
            reset.clicked.connect(
                lambda checked=False, box=group: self._reset_group(box)
            )
            group.layout().addWidget(reset, 0, Qt.AlignRight)

    def _expand(self, checked):
        self.reveal.stop()
        glyph = "up" if checked else "down"
        self.more.setProperty("glyph", glyph)
        self.more.setIcon(icon(glyph, bool(self.window().property("light"))))
        if not motion(self):
            self._finish_reveal()
            return
        start = 0 if self.effects.isHidden() else self.effects_clip.height()
        self.effects.show()
        height = self.effects.sizeHint().height()
        self.effects.setMinimumHeight(height)
        self.effects_clip.setMaximumHeight(start)
        self.effects_clip.show()
        self.reveal.setStartValue(start)
        self.reveal.setEndValue(height if checked else 0)
        self.reveal.start()

    def _follow_reveal(self):
        if self.more.isChecked() and self.reveal.state() == QPropertyAnimation.Running:
            self._show_effects()

    def _show_effects(self):
        # Follow the growing content but never scroll the collapse control away.
        bar = self.parameters.verticalScrollBar()
        if self.more.isChecked():
            bar.setValue(min(bar.maximum(), self.more.y()))

    def _finish_reveal(self):
        self.effects.setVisible(self.more.isChecked())
        self.effects_clip.setVisible(self.more.isChecked())
        self.effects.setMinimumHeight(0)
        self.effects_clip.setMaximumHeight(16777215)
        if self.more.isChecked():
            QTimer.singleShot(0, self, self._show_effects)

    def _reset_group(self, group):
        from dataclasses import replace

        defaults = ColorGradingParams()
        changes = {
            key: getattr(defaults, key)
            for key, slider in self._sliders.items()
            if group.isAncestorOf(slider)
        }
        self._apply_params(replace(self.get_params(), **changes))

    def _connect_signals(self):
        """连接信号"""
        # 文本输入
        self.text_input.returnPressed.connect(self._on_text_submitted)
        self.apply_btn.clicked.connect(self._on_text_submitted)

        self._sliders = {
            name: getattr(self, name.replace("hue_shift", "hue") + "_slider")
            for name in RANGES
            if name != "split_tone_balance"
        }
        for slider in self._sliders.values():
            slider.value_changed.connect(self._on_param_changed)

    def _on_text_submitted(self):
        """文本提交"""
        text = self.text_input.text().strip()
        if text:
            self.text_input_submitted.emit(text)

    def _apply_params(self, params):
        self._debounce_timer.stop()
        self.set_params(params)
        self.params_changed.emit(params)

    def _on_param_changed(self, value=None):
        """参数改变 - 使用防抖机制"""
        # 重启防抖定时器，只有在用户停止调节后才触发处理
        self._debounce_timer.start()

    def _emit_params_changed(self):
        """实际发送参数变化信号"""
        params = self.get_params()
        self.params_changed.emit(params)

    def get_params(self) -> ColorGradingParams:
        """获取当前参数"""
        from dataclasses import replace

        base = getattr(self, "_params", ColorGradingParams())
        # Keep exact values from a recipe or reference until that slider changes.
        edits = {
            field: slider.get_value()
            for field, slider in self._sliders.items()
            if slider.slider.value() != round(getattr(base, field) * slider.scale)
        }
        return replace(base, tone_curve=self.tone.graph.curve(), **edits)

    def set_params(self, params: ColorGradingParams):
        """设置参数，不触发二次调色。"""
        self._debounce_timer.stop()
        self._params = params
        for name, slider in self._sliders.items():
            slider.set_value(getattr(params, name))
        self.tone.graph.set_curve(params.tone_curve)

    def reset_params(self):
        """重置所有参数"""
        self.set_params(ColorGradingParams())

    def _paste_params(self):
        from PySide6.QtWidgets import QApplication

        try:
            params = parse_clipboard(QApplication.clipboard().text())
        except ValueError:
            self.set_reference_status("请复制本程序生成的有效调色参数", False)
            return
        self._apply_params(params)

    def _copy_params(self):
        """复制参数到剪贴板"""
        params = self.get_params()
        from PySide6.QtWidgets import QApplication

        clipboard = QApplication.clipboard()
        import json

        clipboard.setText(json.dumps(params.to_dict(), default=float, allow_nan=False))
        self.set_reference_status("参数已复制，可粘贴到其他图片")

    def set_reference_status(self, message: str, success: bool = True):
        """设置参考图片状态信息"""
        self.reference_status_label.setVisible(bool(message))
        role(self.reference_status_label, "success" if success else "hint")
        self.reference_status_label.setText(message)
