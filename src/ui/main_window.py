"""
主窗口
AI全模态影像处理软件主界面
"""

import sys
from pathlib import Path
from typing import TYPE_CHECKING, Optional

import numpy as np
from PySide6.QtCore import QSize, Qt, QThread, QTimer, Signal
from PySide6.QtGui import QAction, QActionGroup, QKeySequence
from PySide6.QtWidgets import (
    QApplication,
    QFileDialog,
    QLabel,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QStatusBar,
    QToolBar,
    QToolButton,
    QWidget,
)

# 导入配置 (使用相对导入)
from ..core.config import APP_VERSION, IMAGE_INDEX_DIR, SUPPORTED_FORMATS, UI_CONFIG
from ..core.history import EditStack, GradeStep
from ..core.model_manager import ModelManager
from ..core.runtime import low_memory, models_enabled

# 导入中文路径安全的图像IO函数 (使用相对导入)
from ..utils.image_io import imread as imread_safe
from ..utils.image_io import imwrite as imwrite_safe
from ..utils.pixels import checked_selection, output_pixels, read_pixels, read_selection
from .export_menu import ExportMenu
from .history_menu import fill_history_menu
from .image_picker_dialog import pick_images
from .style_sheet import get_dark_style, get_light_style
from .ui_utils import ElidedLabel
from .visuals import icon, mark
from .workspaces import Workspace, Workspaces

# 延迟导入 AI 模块（类型检查时导入,运行时延迟）
if TYPE_CHECKING:
    from ..ai import ImageIndexDatabase


class ProcessingThread(QThread):
    """后台处理线程"""

    progress = Signal(int)

    def __init__(self, func, callback, kind):
        super().__init__()
        self.func = func
        self.callback = callback
        self.kind = kind
        self.result = None
        self.error = None
        self.cancelled = False

    def run(self):
        try:
            self.result = self.func()
            self.cancelled = self.isInterruptionRequested()
        except InterruptedError:
            self.cancelled = True
        except Exception as exc:
            import logging

            logging.exception("后台任务失败")
            self.error = str(exc) or type(exc).__name__


class MainWindow(QMainWindow):
    """主窗口"""

    # 历史记录最大数量
    MAX_HISTORY = 20
    HISTORY_BYTES = (64 if low_memory() else 192) * 1024 * 1024

    def __init__(self):
        super().__init__()

        # 初始化组件
        self.current_image: Optional[np.ndarray] = None
        # The grading pipeline changes BGR only. Every history entry shares this plane.
        self.current_alpha: Optional[np.ndarray] = None
        self.original_image: Optional[np.ndarray] = None
        self.current_file_path: Optional[str] = None
        self.thread: Optional[ProcessingThread] = None

        # 历史记录栈（用于撤销功能）
        self._history_stack = EditStack(self.MAX_HISTORY, self.HISTORY_BYTES)
        self._redo_stack = EditStack(self.MAX_HISTORY, self.HISTORY_BYTES)
        self._saved_params = None
        self._pending_grade = None
        self._closing = False
        self._tool_dialog = None
        self.setAcceptDrops(True)
        self._current_params = None  # 当前调色参数

        # 使用 ModelManager 统一管理 AI 模型
        self.model_manager = ModelManager(self)
        self._register_models()

        self.image_db: Optional[ImageIndexDatabase] = None

        # 连接 ModelManager 信号
        self.model_manager.model_loaded.connect(self._on_model_loaded)
        self.model_manager.model_failed.connect(self._on_model_failed)
        self.model_manager.loading_started.connect(self._on_loading_started)

        # 设置UI
        self._setup_ui()
        self._setup_menu()
        self._setup_toolbar()
        self._setup_statusbar()
        self._connect_signals()
        self.color_panel.setEnabled(False)

        # 应用样式
        self._appearance(False)

        # 延迟加载图像数据库（在窗口显示后加载，避免阻塞启动）
        # 从100ms增加到1000ms，让窗口先显示，用户体验更好
        QTimer.singleShot(1000, self._deferred_init)

    def _register_models(self):
        """注册所有 AI 模型到 ModelManager"""
        # 注册调色引擎
        self.model_manager.register_model("color_engine", self._create_color_engine)

        # 注册 NLP 解析器
        self._text_mode = "auto" if models_enabled() else "rules"
        self.model_manager.register_model("nlp_parser", self._create_nlp_parser)

        # 注册 AGI 相机
        self.model_manager.register_model("agi_camera", self._create_agi_camera)

        # 注册图像数据库
        self.model_manager.register_model("image_db", self._create_image_db)

        # 注册风格分析器
        self.model_manager.register_model("style_analyzer", self._create_style_analyzer)

    def _create_color_engine(self):
        """创建调色引擎实例"""
        from ..ai import ColorGradingEngine

        return ColorGradingEngine()

    def _create_nlp_parser(self):
        """创建 NLP 解析器实例"""
        from ..ai import NLPColorParser
        from ..core.config_loader import load_llm_config

        if self._text_mode == "rules" or not models_enabled():
            return NLPColorParser(use_llm=False, use_semantic=False)
        if self._text_mode == "qwen":
            return NLPColorParser(use_llm=True, require_llm=True)
        llm_config = load_llm_config()

        if llm_config.get("enabled", False):
            # 使用LLM模式
            use_llm = True
            llm_params = {k: v for k, v in llm_config.items() if k != "enabled"}
            return NLPColorParser(use_llm=use_llm, llm_config=llm_params)
        else:
            # 传统模式
            return NLPColorParser(use_llm=False)

    def _release_parser(self):
        parser = self.model_manager.get_model("nlp_parser")
        if parser is not None:
            parser.unload()
        self.model_manager.unload_model("nlp_parser")

    def _change_text_mode(self):
        self._text_mode = self.color_panel.text_mode.currentData()
        self._release_parser()
        self.statusbar.showMessage(
            f"文字调色 · {self.color_panel.text_mode.currentText()}", 3000
        )

    def _create_agi_camera(self):
        """创建 AGI 相机实例"""
        from ..ai import AGICamera

        return AGICamera()

    def _create_image_db(self):
        """创建图像数据库实例"""
        from ..ai import ImageIndexDatabase

        return ImageIndexDatabase(IMAGE_INDEX_DIR)

    def _create_style_analyzer(self):
        """创建风格分析器实例"""
        from ..ai import StyleAnalyzer

        return StyleAnalyzer(self.image_db.feature_extractor)

    def _on_loading_started(self, model_name: str):
        """模型开始加载时的回调"""
        display_names = {
            "color_engine": "调色引擎",
            "nlp_parser": "语义理解模型",
            "agi_camera": "3D处理模块",
            "image_db": "图像数据库",
            "style_analyzer": "风格分析模型",
        }
        display_name = display_names.get(model_name, model_name)
        self.statusbar.showMessage(f"正在加载{display_name}...")

    def _on_model_loaded(self, model_name: str):
        """模型加载完成时的回调"""
        display_names = {
            "color_engine": "调色引擎",
            "nlp_parser": "语义模型",
            "agi_camera": "3D模块",
            "image_db": "图像数据库",
            "style_analyzer": "风格分析模型",
        }
        display_name = display_names.get(model_name, model_name)

        model = self.model_manager.get_model(model_name)
        if model_name == "image_db":
            self.image_db = model
            self.library_panel.set_database(model)
            self.agi_panel.set_database(model)

        if model_name == "image_db" and model.collection is None:
            self.statusbar.showMessage(
                "图库使用临时内存索引，关闭后不会保留。请检查 ChromaDB 安装", 8000
            )
        else:
            self.statusbar.showMessage(f"{display_name}已加载", 2000)

    def _on_model_failed(self, model_name: str, error_msg: str):
        """模型加载失败时的回调"""
        QMessageBox.warning(
            self, "模型加载失败", f"加载 {model_name} 时出错:\n{error_msg}"
        )
        self.statusbar.showMessage(f"加载 {model_name} 失败", 3000)

    def _model(self, name):
        # 除图库外，模型均由串行工作线程按需加载。
        model = self.model_manager.load_model_sync(name)
        if model is None:
            raise RuntimeError(f"无法加载 {name}，请检查依赖和模型文件")
        return model

    def _deferred_init(self):
        if not self._closing and self.image_db is None:
            self.model_manager.load_model_async("image_db")

    def _library_ready(self):
        if self.image_db is not None:
            return True
        self._deferred_init()
        self.statusbar.showMessage("图库正在加载，请稍后重试", 3000)
        return False

    def _setup_ui(self):
        """设置UI布局"""
        self.setWindowTitle(UI_CONFIG["window_title"] + "[*]")
        self.resize(*UI_CONFIG["default_size"])
        self.setMinimumSize(*UI_CONFIG["min_size"])

        self.workspaces = pages = Workspaces()
        self.setCentralWidget(pages)
        self.tabs = pages.tabs
        self.agi_panel = pages.agi_panel
        self.agi_scroll = pages.agi_scroll
        self.color_panel = pages.color_panel
        self.library_panel = pages.library_panel
        self.image_viewer = pages.image_viewer
        self.tabs.currentChanged.connect(self._workspace_changed)

    def _workspace_changed(self, index):
        if index != Workspace.GRADE and self.compare_btn.isChecked():
            self.compare_btn.setChecked(False)
            self.toggle_compare(False)
        self._update_actions()

    def _setup_menu(self):
        """设置菜单栏"""
        menubar = self.menuBar()

        # 文件菜单
        file_menu = menubar.addMenu("文件(&F)")

        self.open_action = open_action = QAction("打开(&O)", self)
        open_action.setShortcut(QKeySequence.Open)
        open_action.triggered.connect(self.open_image)
        file_menu.addAction(open_action)

        open_folder_action = QAction("打开文件夹...", self)
        open_folder_action.triggered.connect(self.open_folder)
        file_menu.addAction(open_folder_action)

        file_menu.addSeparator()

        self.save_action = save_action = QAction("保存(&S)", self)
        save_action.setShortcut(QKeySequence.Save)
        save_action.triggered.connect(self.save_image)
        file_menu.addAction(save_action)

        self.save_as_action = save_as_action = QAction("另存为...", self)
        save_as_action.setShortcut(QKeySequence.SaveAs)
        save_as_action.triggered.connect(self.save_image_as)
        file_menu.addAction(save_as_action)

        self.batch_action = QAction("批量导出…", self)
        self.batch_action.setIconText("批量导出")
        self.batch_action.setToolTip("将一组照片按配方导出为副本")
        self.batch_action.setShortcut("Ctrl+Shift+E")
        self.batch_action.triggered.connect(lambda: self.batch_export())
        file_menu.addAction(self.batch_action)

        file_menu.addSeparator()

        exit_action = QAction("退出(&X)", self)
        exit_action.setShortcut(QKeySequence.Quit)
        exit_action.triggered.connect(self.close)
        file_menu.addAction(exit_action)

        # 编辑菜单
        edit_menu = menubar.addMenu("编辑(&E)")

        undo_action = QAction("撤销(&Z)", self)
        undo_action.setShortcut(QKeySequence.Undo)
        undo_action.triggered.connect(self.undo)
        edit_menu.addAction(undo_action)
        self.undo_action = undo_action
        undo_action.setIconText("撤销")
        self.redo_action = QAction("重做", self)
        self.redo_action.setShortcut(QKeySequence.Redo)
        self.redo_action.triggered.connect(self.redo)
        edit_menu.addAction(self.redo_action)
        self.history_menu = edit_menu.addMenu("历史记录")
        self.history_menu.aboutToShow.connect(self._show_history)

        self.reset_action = reset_action = QAction("恢复原图", self)
        reset_action.setShortcut("Ctrl+R")
        reset_action.triggered.connect(self.reset_image)
        edit_menu.addAction(reset_action)

        edit_menu.addSeparator()
        self.copy_action = edit_menu.addAction(
            "复制调色参数", self.color_panel._copy_params
        )
        self.copy_action.setShortcut("Ctrl+Alt+C")
        self.paste_action = edit_menu.addAction(
            "粘贴调色参数", self.color_panel._paste_params
        )
        self.paste_action.setShortcut("Ctrl+Alt+V")

        # 视图菜单
        view_menu = menubar.addMenu("视图(&V)")

        zoom_in_action = QAction("放大", self)
        zoom_in_action.setShortcut(QKeySequence.ZoomIn)
        zoom_in_action.triggered.connect(self.image_viewer.zoom_in)
        view_menu.addAction(zoom_in_action)

        zoom_out_action = QAction("缩小", self)
        zoom_out_action.setShortcut(QKeySequence.ZoomOut)
        zoom_out_action.triggered.connect(self.image_viewer.zoom_out)
        view_menu.addAction(zoom_out_action)

        fit_action = QAction("适应窗口", self)
        fit_action.setShortcut("Ctrl+0")
        fit_action.triggered.connect(self.image_viewer.fit_to_view)
        view_menu.addAction(fit_action)

        view_menu.addSeparator()

        view_menu.addAction(
            "切换导航栏",
            lambda: self.workspaces.navigation.setVisible(
                self.workspaces.navigation.isHidden()
            ),
        ).setShortcut("Ctrl+Alt+1")
        self.panel_action = view_menu.addAction(
            "切换参数面板", lambda: self.tabs.setVisible(self.tabs.isHidden())
        )
        self.panel_action.setShortcut("Ctrl+Alt+2")
        self.workspaces.collapse_button.clicked.connect(self.panel_action.trigger)
        self.light_action = view_menu.addAction("浅色主题")
        self.light_action.setCheckable(True)
        self.light_action.toggled.connect(self._appearance)
        self.workspaces.theme_button.clicked.connect(self.light_action.trigger)
        self.reduce_motion = view_menu.addAction("减少动效")
        self.reduce_motion.setCheckable(True)
        self.reduce_motion.toggled.connect(
            lambda value: self.setProperty("reduceMotion", value)
        )
        self.reduce_motion.toggled.connect(self.agi_panel.preview._sync_motion)
        if low_memory():
            self.reduce_motion.setChecked(True)
            self.reduce_motion.setEnabled(False)
        manage_library_action = QAction("图库", self)
        manage_library_action.triggered.connect(self.open_library_manager)
        view_menu.addAction(manage_library_action)

        self.settings_menu = menubar.addMenu("模型设置")
        # Keep the QAction wrappers alive when accessing native submenus through PySide.
        self.model_actions = []
        for title, combo in (
            ("文字调色", self.color_panel.text_mode),
            ("主体识别", self.agi_panel.segment_backend),
        ):
            menu = self.settings_menu.addMenu(title)
            self.model_actions.append(menu.menuAction())
            group = QActionGroup(menu)
            menu.setEnabled(combo.isEnabled())
            for index in range(combo.count()):
                action = menu.addAction(combo.itemText(index))
                action.setCheckable(True)
                action.setToolTip(combo.toolTip())
                action.setChecked(index == combo.currentIndex())
                action.triggered.connect(
                    lambda checked, i=index, box=combo: box.setCurrentIndex(i)
                )
                group.addAction(action)
            combo.currentIndexChanged.connect(
                lambda i, items=group: items.actions()[i].setChecked(True)
            )

        # 帮助菜单
        help_menu = menubar.addMenu("帮助(&H)")
        self.model_status_action = help_menu.addAction("离线模型与设备…")
        self.model_status_action.triggered.connect(lambda: self.check_models())

        about_action = QAction("关于", self)
        about_action.triggered.connect(self.show_about)
        help_menu.addAction(about_action)

    def bind_preferences(self, settings):
        """Persist explicit UI choices only in the desktop entry point."""
        for key, action in (
            ("light", self.light_action),
            ("reducedMotion", self.reduce_motion),
        ):
            if action.isEnabled():
                action.setChecked(settings.value(key, False, type=bool))
                action.toggled.connect(lambda value, k=key: settings.setValue(k, value))
        density = self.library_panel.density
        density.setValue(settings.value("tileSize", 1, type=int))
        density.valueChanged.connect(lambda v: settings.setValue("tileSize", v))

    def _appearance(self, light):
        self.setProperty("light", light)
        self.setStyleSheet(get_light_style() if light else get_dark_style())
        toggle = self.workspaces.theme_button
        toggle.setProperty("glyph", "moon" if light else "sun")
        toggle.setToolTip("切换深色主题" if light else "切换浅色主题")
        toggle.setAccessibleName(toggle.toolTip())
        for button in self.findChildren(QToolButton) + self.findChildren(QPushButton):
            glyph = button.property("glyph")
            if glyph:
                button.setIcon(
                    icon(
                        glyph,
                        light,
                        button.objectName() == "export"
                        or bool(button.property("primary")),
                    )
                )
        for action, name in (
            (self.open_action, "open"),
            (self.save_action, "save"),
            (self.undo_action, "undo"),
            (self.redo_action, "redo"),
            (self.reset_action, "reset"),
            (self.batch_action, "batch"),
            (self.compare_btn, "compare"),
        ):
            action.setIcon(icon(name, light))
        # Re-polishing can change native size hints after the current event.
        QTimer.singleShot(0, self.workspaces, self.workspaces.sync_panel_width)
        self.update()

    def _setup_toolbar(self):
        """设置工具栏"""
        toolbar = QToolBar("主工具栏")
        toolbar.setIconSize(QSize(18, 18))
        toolbar.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        logo = QLabel()
        logo.setPixmap(mark())
        logo.setToolTip("AI Image Processor")
        logo.setFixedWidth(44)
        logo.setAlignment(Qt.AlignCenter)
        toolbar.addWidget(logo)
        toolbar.addSeparator()
        toolbar.setMovable(False)
        self.addToolBar(toolbar)

        self.open_action.setIconText("打开")
        self.save_action.setIconText("保存")
        toolbar.addAction(self.open_action)
        toolbar.addAction(self.save_action)
        toolbar.addAction(self.batch_action)

        toolbar.addSeparator()

        # 撤销
        toolbar.addAction(self.undo_action)
        toolbar.addAction(self.redo_action)
        self.history_btn = QToolButton()
        for action in (self.undo_action, self.redo_action):
            toolbar.widgetForAction(action).setToolButtonStyle(Qt.ToolButtonIconOnly)
        self.history_btn.setText("历史")
        self.history_btn.setObjectName("history")
        self.history_btn.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        self.history_btn.setProperty("glyph", "history")
        self.history_btn.setToolTip("跳到任意调色步骤，勾选项为当前画面")
        self.history_btn.setPopupMode(QToolButton.InstantPopup)
        self.history_btn.setMenu(self.history_menu)
        toolbar.addWidget(self.history_btn)

        toolbar.addAction(self.reset_action)
        spacer = QWidget()
        spacer.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        toolbar.addWidget(spacer)
        compare_btn = QAction("对比", self)
        compare_btn.setCheckable(True)
        compare_btn.setToolTip(
            "拖动分界线对比原图与效果。左右键微调，Shift 加速，Home 居中"
        )
        compare_btn.triggered.connect(self.toggle_compare)
        toolbar.addAction(compare_btn)
        self.compare_btn = compare_btn
        self.export_menu = menu = ExportMenu(self)
        self.export_button = export = QToolButton()
        export.setText("导出")
        export.setObjectName("export")
        export.setProperty("glyph", "export")
        export.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        export.setPopupMode(QToolButton.InstantPopup)
        export.setMenu(menu)
        toolbar.addWidget(export)
        menu.aboutToShow.connect(self._update_actions)
        self.image_actions = [
            self.save_action,
            self.save_as_action,
            self.reset_action,
            self.copy_action,
            self.paste_action,
        ]
        self.image_viewer.image_label.open_btn.clicked.connect(self.open_action.trigger)
        self._update_actions()

    def _setup_statusbar(self):
        """设置状态栏"""
        self.statusbar = QStatusBar()
        self.setStatusBar(self.statusbar)

        # 图像信息标签
        self.image_info_label = ElidedLabel("未加载图像")
        self.statusbar.addWidget(self.image_info_label, 1)
        self.statusbar.messageChanged.connect(
            lambda message: self.image_info_label.setVisible(not message)
        )
        if not models_enabled():
            badge = QLabel("AI 模型已停用")
            badge.setToolTip(
                "本次使用规则调色、传统分割和画面筛选。常规启动即可恢复模型。"
            )
            self.statusbar.addPermanentWidget(badge)

        # 进度条
        self.progress_bar = QProgressBar()
        self.progress_bar.setMaximumWidth(200)
        self.progress_bar.hide()
        self.statusbar.addPermanentWidget(self.progress_bar)
        self.cancel_btn = QPushButton("取消")
        self.cancel_btn.clicked.connect(self._cancel)
        self.cancel_btn.hide()
        self.statusbar.addPermanentWidget(self.cancel_btn)

    def _connect_signals(self):
        """连接信号"""
        # 调色面板信号
        self.color_panel.params_changed.connect(self.apply_color_grading)
        self.color_panel.text_input_submitted.connect(self.process_text_command)
        self.color_panel.text_mode.currentIndexChanged.connect(self._change_text_mode)
        self.color_panel.find_similar_requested.connect(self.find_similar_images)
        self.color_panel.upload_reference_requested.connect(
            self.upload_and_apply_reference
        )

        # AGI相机信号
        self.agi_panel.export_animation_requested.connect(self.export_animation)
        self.agi_panel.generate_3d_requested.connect(self.generate_3d)
        self.agi_panel.generate_animation_requested.connect(self.generate_animation)
        self.agi_panel.object_selected.connect(self._on_object_selected)
        self.agi_panel.object_box_selected.connect(self._on_object_box_selected)
        self.agi_panel.object_path_selected.connect(self._on_object_path_selected)
        self.agi_panel.candidate_requested.connect(self._switch_candidate)
        self.agi_panel.cutout_requested.connect(
            lambda: self.open_cutout(mode=self.agi_panel.effect.currentData())
        )
        self.agi_panel.import_mask_requested.connect(self._import_mask)
        self.agi_panel.alpha_requested.connect(self._select_alpha)
        self.agi_panel.selection_cleared.connect(self._clear_selection)
        self.agi_panel.pixels_changed.connect(self._release_camera_input)
        self.agi_panel.selection_changed.connect(self._update_actions)
        self.agi_panel.generate_object_3d_requested.connect(self._on_generate_object_3d)
        self.agi_panel.generate_multiview_3d_requested.connect(
            self._on_generate_multiview_3d
        )
        self.agi_panel.export_3d_model_requested.connect(self.export_3d_model)
        self.agi_panel.export_rotation_requested.connect(self.export_3d_model)

        self.library_panel.search_requested.connect(self.search_library)
        self.library_panel.rebuild_requested.connect(self.rebuild_library)
        self.library_panel.image_selected.connect(self.load_image)
        self.library_panel.reference_requested.connect(self.apply_library_reference)
        self.library_panel.batch_requested.connect(self.batch_export)
        self.library_panel.import_requested.connect(self.import_images)

    def open_image(self):
        """打开图像文件"""
        # 使用统一的图像选择对话框
        if not self._idle():
            return
        paths = pick_images(self.image_db, multi_select=False, parent=self)

        if paths and len(paths) > 0:
            self.load_image(paths[0])

    def open_folder(self):
        """打开文件夹并索引图像"""
        folder_path = QFileDialog.getExistingDirectory(self, "选择图像文件夹")

        if folder_path:
            self.index_folder(folder_path)

    def dragEnterEvent(self, event):
        urls = event.mimeData().urls()
        if urls and all(u.isLocalFile() for u in urls):
            event.acceptProposedAction()
            self.image_viewer.image_label.drop_hint(True)

    def dragLeaveEvent(self, event):
        self.image_viewer.image_label.drop_hint(False)
        super().dragLeaveEvent(event)

    def dropEvent(self, event):
        self.image_viewer.image_label.drop_hint(False)
        paths = [u.toLocalFile() for u in event.mimeData().urls() if u.isLocalFile()]
        if not paths:
            return
        event.acceptProposedAction()
        if len(paths) == 1 and Path(paths[0]).suffix.lower() in SUPPORTED_FORMATS:
            self.load_image(paths[0])
        else:
            self.batch_export(paths)

    def batch_export(self, paths=()):
        from .batch_dialog import BatchDialog

        if not self._idle():
            return
        if self.color_panel._debounce_timer.isActive():
            self.statusbar.showMessage("正在更新调色预览，请完成后重试", 2500)
            return
        self._run_tool(BatchDialog(self, paths))

    def _run_tool(self, dialog):
        self._tool_dialog = dialog
        try:
            return dialog.exec()
        finally:
            # Application shutdown can unwind a nested event loop directly.
            if getattr(dialog, "worker", None) is not None:
                dialog.worker.requestInterruption()
                dialog.worker.wait()
            self._tool_dialog = None
            dialog.deleteLater()

    def _may_discard(self):
        if (
            not self.isWindowModified()
            and not self.color_panel._debounce_timer.isActive()
        ):
            return True
        return (
            QMessageBox.question(
                self,
                "尚未保存",
                "当前图片有未保存的调整。要放弃这些调整吗？",
                QMessageBox.Discard | QMessageBox.Cancel,
                QMessageBox.Cancel,
            )
            == QMessageBox.Discard
        )

    def load_image(self, file_path):
        if not self._idle() or not self._may_discard():
            return
        self.color_panel._debounce_timer.stop()
        self._start(
            lambda: read_pixels(file_path),
            lambda pixels: self._opened(pixels[0], file_path, pixels[1]),
            "打开图片",
        )

    def _opened(self, image, path, alpha=None):
        if image is None:
            QMessageBox.warning(self, "打开失败", "无法读取图片，请检查文件格式和权限")
            return
        self.compare_btn.setChecked(False)
        self.toggle_compare(False)
        self.current_file_path = path
        self.current_alpha = alpha
        self.original_image = image
        self._saved_params = None
        self._history_stack.clear()
        self._redo_stack.clear()
        self.tabs.setCurrentIndex(Workspace.GRADE)
        self._display(image, None, new_document=True)
        self.image_viewer.fit_to_view()
        self.color_panel.set_reference_status("", True)
        self._update_info()

    def _update_info(self):
        h, w = self.current_image.shape[:2]
        suffix = " · 透明通道" if self.current_alpha is not None else ""
        self.image_info_label.setText(
            f"{Path(self.current_file_path).name} | {w}×{h}{suffix}"
        )

    def _display(self, image, params, *, new_document=False):
        self.current_image = image
        self.setWindowModified(self._saved_params != params)
        self.color_panel.setEnabled(True)
        self._current_params = params
        self.image_viewer.set_image(image, self.current_alpha)
        self.color_panel.tone.set_image(
            image, original=image is self.original_image, alpha=self.current_alpha
        )
        if new_document:
            self.agi_panel.set_image(image, self.current_alpha)
        else:
            self.agi_panel.refresh_pixels(image)
        if params is None:
            self.color_panel.reset_params()
        else:
            self.color_panel.set_params(params)
        self._update_actions()

    def save_image(self):
        if self.current_file_path:
            self._save(self.current_file_path)
        else:
            self.save_image_as()

    def save_image_as(self, *, copy=False):
        if self.current_image is None:
            return
        jpeg = "JPEG 白底" if self.current_alpha is not None else "JPEG"
        path, selected = QFileDialog.getSaveFileName(
            self,
            "导出图片副本" if copy else "另存为",
            "",
            f"PNG (*.png);;{jpeg} (*.jpg *.jpeg);;WebP (*.webp);;TIFF (*.tiff)",
        )
        if path:
            if not Path(path).suffix:
                path += selected.split("*")[1].split()[0].rstrip(")")
                if (
                    Path(path).exists()
                    and QMessageBox.question(
                        self, "覆盖文件", f"{path} 已存在，是否覆盖？"
                    )
                    != QMessageBox.Yes
                ):
                    return
            if copy and Path(path).resolve() == Path(self.current_file_path).resolve():
                QMessageBox.warning(self, "导出副本", "请使用与当前图片不同的文件名")
                return
            self._save(path, copy=copy)

    def _save(self, path, *, copy=False):
        image = self.current_image
        alpha = self.current_alpha
        ext = Path(path).suffix.lower()

        def saved(ok):
            if not ok:
                QMessageBox.warning(
                    self, "保存失败", "请检查文件格式、写入权限和磁盘空间"
                )
                return
            if copy:
                self.statusbar.showMessage(f"已导出副本 {path}", 4000)
                return
            self.current_file_path = path
            self._saved_params = self._current_params
            self.setWindowModified(False)
            self._update_info()
            flattened = alpha is not None and ext in (".jpg", ".jpeg", ".bmp")
            message = "已合成白底并保存到" if flattened else "已保存到"
            self.statusbar.showMessage(f"{message} {path}", 3000)

        self._start(
            lambda: imwrite_safe(path, output_pixels(image, alpha, ext)),
            saved,
            "保存图片",
        )

    def _update_actions(self):
        idle = self.thread is None
        self.batch_action.setEnabled(idle)
        active = idle and self.current_image is not None
        self.settings_menu.setEnabled(idle)
        self.export_menu.setEnabled(idle)
        self.export_button.setEnabled(idle)
        self.export_menu.sync(active, self.agi_panel)
        self.panel_action.setEnabled(self.tabs.currentIndex() != Workspace.LIBRARY)
        self.open_action.setEnabled(idle)
        for action in self.image_actions:
            action.setEnabled(active)
        self.compare_btn.setEnabled(
            active and self.tabs.currentIndex() == Workspace.GRADE
        )
        self.undo_action.setEnabled(idle and bool(self._history_stack))
        self.redo_action.setEnabled(idle and bool(self._redo_stack))
        available = idle and bool(self._history_stack or self._redo_stack)
        self.history_menu.setEnabled(available)
        self.history_btn.setEnabled(available)

    def _show_history(self):
        fill_history_menu(
            self.history_menu,
            self._history_stack,
            self._redo_stack,
            self._current_params,
            self._saved_params,
            self._jump_history,
            self._restore_saved,
        )

    def _restore_saved(self):
        if self._saved_params is None:
            self.reset_image()
        else:
            self.apply_color_grading(self._saved_params)

    def _remember(self):
        self._history_stack.push(GradeStep(self.current_image, self._current_params))
        self._redo_stack.clear()

    def _jump_history(self, distance):
        source, target = self._history_stack, self._redo_stack
        if distance > 0:
            source, target = target, source
        count = abs(distance)
        if not 1 <= count <= len(source) or not self._idle():
            return
        if self.color_panel._debounce_timer.isActive():
            self.statusbar.showMessage("正在更新调色预览，请完成后重试", 2500)
            return
        step = source[-count]
        current = GradeStep(self.current_image, self._current_params)

        def restore(image):
            # Keep both stacks unchanged if the background render fails.
            source.transfer(target, current, count)
            self._display(image, step.params)

        if step.image is not None:
            restore(step.image)
        else:
            original = self.original_image
            self._start(
                lambda: self._model("color_engine").apply_grading(
                    original, step.params
                ),
                restore,
                "恢复调色记录",
            )

    def undo(self):
        self._jump_history(-1)

    def redo(self):
        self._jump_history(1)

    def reset_image(self):
        if self.original_image is not None and self._idle():
            if self.current_image is not self.original_image:
                self._remember()
            self._display(self.original_image, None)

    def toggle_compare(self, checked: bool):
        """切换对比视图"""
        if checked and self.original_image is not None:
            # The viewer already owns the current side of the comparison.
            self.image_viewer.set_compare_mode(
                self.original_image, None, self.current_alpha
            )
        else:
            self.image_viewer.set_compare_mode(None, None)

    def _idle(self):
        if self.thread is not None or self._closing or self._tool_dialog is not None:
            self.statusbar.showMessage("当前任务仍在处理，请稍后重试", 2500)
            return False
        return True

    def _cancel(self):
        if self.thread:
            self.thread.requestInterruption()
            self.cancel_btn.setEnabled(False)
            self.statusbar.showMessage("将在当前处理步骤结束后停止…")

    def _start(self, func, callback, kind, total=0, *, rendering=False):
        if not self._idle():
            return
        if kind != "调色" and self.color_panel._debounce_timer.isActive():
            self.statusbar.showMessage("正在更新调色预览，请完成后重试", 2500)
            return
        self.color_panel._debounce_timer.stop()
        self.color_panel.setEnabled(kind == "调色")
        self.agi_panel.setEnabled(False)
        self.agi_panel.subject.setEnabled(False)
        self.agi_panel.image_view.setEnabled(False)
        self.library_panel.setEnabled(False)
        self.statusbar.showMessage(f"正在{kind}…")
        self.cancel_btn.setEnabled(True)
        self.cancel_btn.setVisible(total > 0 or kind == "分析调色指令")
        self.progress_bar.setRange(0, total)
        self.progress_bar.setValue(0)
        self.progress_bar.show()
        self.thread = ProcessingThread(func, callback, kind)
        self.thread.progress.connect(self.progress_bar.setValue)
        self.thread.finished.connect(self._finished)
        self._update_actions()
        if rendering:
            self.agi_panel.preview.set_busy(True)
        self.thread.start()

    def _finished(self):
        worker, self.thread = self.thread, None
        if self.agi_panel.preview.busy:
            self.agi_panel.preview.set_busy(False)
        worker.deleteLater()
        self._update_actions()
        self.progress_bar.hide()
        self.cancel_btn.hide()
        self.statusbar.clearMessage()
        for panel in (
            self.color_panel,
            self.agi_panel,
            self.agi_panel.subject,
            self.agi_panel.image_view,
            self.library_panel,
        ):
            panel.setEnabled(True)
        self.color_panel.setEnabled(self.current_image is not None)
        if self._closing:
            return
        if worker.cancelled:
            if worker.kind in ("导入图片", "重建索引"):
                self.library_panel.refresh()
                self.statusbar.showMessage(
                    "任务已取消，已处理的图片仍保留在图库中", 5000
                )
            else:
                self.statusbar.showMessage("任务已取消", 3000)
            return
        if worker.kind == "调色" and self.color_panel._debounce_timer.isActive():
            self.color_panel._debounce_timer.stop()
            self._pending_grade = self.color_panel.get_params()
        if self._pending_grade is not None:
            params, self._pending_grade = self._pending_grade, None
            self.apply_color_grading(params)
        elif worker.error:
            if worker.kind == "调色":
                if self._current_params is None:
                    self.color_panel.reset_params()
                else:
                    self.color_panel.set_params(self._current_params)
            if worker.kind == "分割物体":
                self._on_segment_error(worker.error)
            else:
                QMessageBox.warning(self, f"{worker.kind}失败", worker.error)
        else:
            worker.callback(worker.result)

    def apply_color_grading(self, params):
        if self.original_image is None:
            return
        if self.thread and self.thread.kind == "调色":
            self._pending_grade = params
            return
        self._grade(lambda: params, "调色")

    def _grade(self, resolve, kind, *, source=None):
        original = self.original_image

        def process():
            from ..core.recipes import validate_params

            requested = resolve()
            cancelled = QThread.currentThread().isInterruptionRequested
            if cancelled():
                raise InterruptedError()
            if requested is None:
                return None
            params = validate_params(requested.to_dict())
            engine = self._model("color_engine")
            return engine.apply_grading(original, params, cancelled=cancelled), params

        def done(result):
            note = f" · {source()}" if source is not None else ""
            if result is None:
                self.statusbar.showMessage(
                    f"未识别到调色调整，保留当前效果{note}", 5000
                )
                return
            self._remember()
            self._display(*result)
            self.statusbar.showMessage(f"调色完成{note}", 5000 if note else 2000)

        self._start(process, done, kind)

    def process_text_command(self, text):
        if self.original_image is None:
            QMessageBox.warning(self, "提示", "请先加载图像")
            return

        source = "参考图"

        def parse():
            nonlocal source
            if "复刻" in text or "参考" in text:
                query = text.replace("复刻", "").replace("参考", "").strip()
                results = (
                    self.image_db.search_by_text(query, top_k=1)
                    if self.image_db and query
                    else []
                )
                if not results:
                    raise ValueError("图库中没有找到参考图片，请直接选择参考图")
                return self._reference_params(results[0]["path"])
            from ..ai import ColorGradingParams

            parser = self._model("nlp_parser")
            params = parser.parse(
                text, cancelled=QThread.currentThread().isInterruptionRequested
            )
            source = parser.last_backend
            return None if params == ColorGradingParams() else params

        self._grade(parse, "分析调色指令", source=lambda: source)

    def _reference_params(self, path):
        image = imread_safe(path)
        if image is None:
            raise ValueError("无法读取参考图片")
        return self._model("color_engine").extract_color_params(image)

    def upload_and_apply_reference(self):
        if self.original_image is None:
            QMessageBox.warning(self, "提示", "请先加载要调整的图片")
            return
        if not self._idle():
            return
        paths = pick_images(self.image_db, multi_select=False, parent=self)
        if paths:
            self._grade(lambda: self._reference_params(paths[0]), "提取参考色调")

    def import_images(self, file_paths, group="默认"):
        if not file_paths or not self._library_ready():
            return
        paths = list(dict.fromkeys(file_paths))

        def run():
            worker = QThread.currentThread()
            failed = []
            for i, path in enumerate(paths, 1):
                if worker.isInterruptionRequested():
                    break
                try:
                    self.image_db.add_image(path, group=group)
                except Exception as exc:
                    failed.append(f"{Path(path).name} — {exc}")
                worker.progress.emit(i)
            return failed

        def done(failed):
            self.library_panel.refresh()
            msg = f"成功 {len(paths) - len(failed)} 张，失败 {len(failed)} 张"
            if failed:
                QMessageBox.warning(self, "导入结果", "\n".join([msg] + failed[:5]))
            self.statusbar.showMessage(msg, 5000)

        self._start(run, done, "导入图片", len(paths))

    def index_folder(self, folder_path):
        try:
            paths = sorted(
                str(p)
                for p in Path(folder_path).iterdir()
                if p.suffix.lower() in SUPPORTED_FORMATS and p.is_file()
            )
        except OSError as exc:
            QMessageBox.warning(self, "无法打开文件夹", str(exc))
            return
        if paths:
            self.import_images(paths)
        else:
            QMessageBox.information(self, "提示", "文件夹中没有支持的图像文件")

    def open_library_manager(self):
        self.tabs.setCurrentWidget(self.library_panel)
        self._deferred_init()

    def apply_library_reference(self, path):
        if self.original_image is None:
            self.statusbar.showMessage("请先打开要调色的图片", 4000)
            return
        if self._idle():
            self.tabs.setCurrentIndex(Workspace.GRADE)
            self._grade(lambda: self._reference_params(path), "提取参考色调")

    def search_library(self, text):
        if self._library_ready():
            group = self.library_panel.group_combo.currentText()
            self._start(
                lambda: self.image_db.search_by_text(text, top_k=20, group=group),
                self.library_panel.show_search_results,
                "搜索图库",
            )

    def rebuild_library(self):
        def run():
            worker = QThread.currentThread()

            def progress(current, total):
                if worker.isInterruptionRequested():
                    raise InterruptedError()
                worker.progress.emit(current)

            return self.image_db.rebuild_all_indexes(progress)

        def done(count):
            self.library_panel.refresh()
            self.statusbar.showMessage(f"已重建 {count} 张图片的索引", 5000)

        self._start(run, done, "重建索引", self.image_db.get_image_count())

    def find_similar_images(self):
        image = self.current_image
        if image is None or not self._library_ready():
            return

        def run():
            return self._model("style_analyzer").analyze(
                image
            ), self.image_db.search_similar(image, top_k=10)

        def done(result):
            from html import escape
            from urllib.parse import quote

            summary, matches = result
            self.library_panel.show_search_results(matches)
            self.tabs.setCurrentWidget(self.library_panel)
            tags = (
                " ".join(summary.style_tags + summary.content_tags)
                or summary.structure["orientation"]
            )
            url = "https://unsplash.com/s/photos/" + quote(tags, safe="")
            QMessageBox.information(
                self,
                "相似风格",
                f"{escape(tags)}<br>本地匹配 {len(matches)} 张<br>"
                f'<a href="{url}">在 Unsplash 搜索这些标签</a>',
            )

        self._start(run, done, "查找相似图片")

    def generate_3d(self, params):
        image = self.current_image
        if image is None:
            QMessageBox.information(self, "提示", "请先打开图片")
            return

        def run():
            camera = self._model("agi_camera")
            mesh = camera.capture_to_3d(
                image, params.get("depth_scale", 0.5), params.get("resolution", 256)
            )
            worker = QThread.currentThread()
            (frame,) = camera.renderer.render_rotation_frames(
                mesh, 1, cancelled=worker.isInterruptionRequested
            )
            return mesh, frame

        def done(result):
            self.agi_panel.set_mesh(*result)
            self.tabs.setCurrentIndex(Workspace.STUDIO)
            self.agi_scroll.ensureWidgetVisible(self.agi_panel.preview_group, 0, 6)
            depth = self.model_manager.get_model("agi_camera").generator.depth_estimator
            self.statusbar.showMessage(
                f"3D 模型已生成 · {depth.backend} / {depth.device.upper()}", 5000
            )

        self._start(run, done, "生成 3D 模型", 1, rendering=True)

    def generate_animation(self, params):
        if self.current_image is None:
            QMessageBox.information(self, "提示", "请先打开图片")
            return
        self._render_turntable(params, "生成动画")

    def _render_turntable(self, params, kind, *, mask=None, paths=None):
        image = self.current_image
        count, axis = params.get("frames", 60), params.get("axis", "y")
        depth, resolution = (
            params.get("depth_scale", 0.7),
            params.get("resolution", 256),
        )

        def run():
            camera = self._model("agi_camera")
            worker = QThread.currentThread()
            options = {
                "num_frames": count,
                "rotation_axis": axis,
                "progress": worker.progress.emit,
                "cancelled": worker.isInterruptionRequested,
            }
            if paths:
                return camera.generate_multiview_3d(paths, depth, resolution, **options)
            if mask is not None:
                if camera.current_image is not image or camera.current_mask is not mask:
                    camera.use_selection(image, mask)
                mesh = camera.capture_object_3d(depth, resolution)
            else:
                mesh = camera.capture_to_3d(image, depth, resolution)
            return mesh, camera.renderer.render_rotation_frames(mesh, **options)

        def done(result):
            mesh, frames = result
            if not frames:
                QMessageBox.warning(self, "动画生成失败", "请重新选择物体并重试")
                return
            self.agi_panel.set_animation(frames, mesh=mesh, axis=axis)
            self.tabs.setCurrentIndex(Workspace.STUDIO)
            self.agi_scroll.ensureWidgetVisible(self.agi_panel.preview_group, 0, 6)
            h, w = frames[0].shape[:2]
            self.statusbar.showMessage(
                f"已生成 {len(frames)} 帧 · {w} × {h} · {axis.upper()} 轴，可导出旋转模型",
                5000,
            )

        self._start(run, done, kind, count, rendering=True)

    def export_animation(self, frames, path, fps):
        suffix = Path(path).suffix.lower()

        def run():
            if suffix == ".png":
                if len(frames) != 1 or not imwrite_safe(path, frames[0]):
                    raise OSError("无法保存预览帧")
                return
            from ..utils.animation_io import save_gif, save_video

            worker = QThread.currentThread()
            save = save_gif if suffix == ".gif" else save_video
            save(
                frames,
                path,
                fps,
                progress=worker.progress.emit,
                cancelled=worker.isInterruptionRequested,
            )

        self._start(
            run,
            lambda _: self.statusbar.showMessage(f"已导出 {path}", 3000),
            "保存此帧" if suffix == ".png" else "导出动画",
            0 if suffix == ".png" else len(frames),
        )

    def export_3d_model(self, rotation=None):
        mesh = self.agi_panel.get_current_mesh()
        if mesh is None:
            QMessageBox.warning(self, "提示", "请先生成3D模型")
            return
        title = "导出旋转模型" if rotation else "导出静态模型"
        formats = "GLB (*.glb);;glTF (*.gltf)"
        if not rotation:
            formats = f"OBJ (*.obj);;{formats};;STL (*.stl)"
        path, selected = QFileDialog.getSaveFileName(self, title, "", formats)
        if not path:
            return
        if not Path(path).suffix:
            path += selected.split("*")[1].rstrip(")")
            if (
                Path(path).exists()
                and QMessageBox.question(self, "覆盖文件", f"{path} 已存在，是否覆盖？")
                != QMessageBox.Yes
            ):
                return
        ext = Path(path).suffix.lower()[1:]
        if f"(*.{ext})" not in formats:
            QMessageBox.warning(self, title, f"请选择支持的格式 {formats}")
            return

        def run():
            self._model("agi_camera").export_3d_model(
                mesh,
                path,
                ext,
                rotation=rotation,
                cancelled=QThread.currentThread().isInterruptionRequested,
            )

        self._start(
            run, lambda _: self.statusbar.showMessage(f"已导出 {path}", 3000), title
        )

    def _segment(self, method, *args):
        image = self.current_image
        backend = self.agi_panel.segment_backend.currentData()

        def run():
            camera = self._model("agi_camera")
            camera.set_segmentation_backend(backend)
            # Published editor buffers are immutable. Reuse the encoding when
            # refining a selection, without hashing the original again.
            if camera.current_image is not image:
                camera.set_image(image)
            else:
                camera.clear_selection()
            mask = getattr(camera, method)(*args)
            if mask is None or not mask.any():
                return None
            return mask

        if image is not None:
            self._start(run, self._on_segment_finished, "分割物体")

    def _release_camera_input(self):
        camera = self.model_manager.get_model("agi_camera")
        if camera is not None:
            camera.release_image()

    def _clear_selection(self):
        camera = self.model_manager.get_model("agi_camera")
        if camera is not None:
            if camera.current_image is self.current_image:
                camera.clear_selection()
            else:
                camera.release_image()

    def _import_mask(self):
        if self.current_image is None or not self._idle():
            return
        path, _ = QFileDialog.getOpenFileName(
            self,
            "导入同尺寸蒙版",
            str(Path(self.current_file_path).parent),
            "图片 (*.png *.webp *.tiff *.tif *.bmp *.jpg *.jpeg)",
        )
        if path:
            shape = self.current_image.shape[:2]
            self._start(
                lambda: read_selection(path, shape), self._use_selection, "导入蒙版"
            )

    def _select_alpha(self):
        alpha = self.current_alpha
        if alpha is not None:
            self._start(
                lambda: checked_selection(alpha), self._use_selection, "读取透明通道"
            )

    def _use_selection(self, mask):
        camera = self.model_manager.get_model("agi_camera")
        if camera is not None:
            camera.use_selection(self.current_image, mask)
        self.agi_panel.update_selection_preview(mask, preserve=True)
        self.agi_panel.set_selection_result(True)
        self.statusbar.showMessage("已更新选区，可局部调色、抠图或生成 3D", 4000)

    def open_cutout(self, *, local=False, mode=None):
        from .cutout_dialog import CutoutDialog

        if not self._idle():
            return
        mask = self.agi_panel.selection
        if self.current_image is None or mask is None:
            self.statusbar.showMessage("请先在「主体与背景」中选择主体", 3000)
            return
        dialog = CutoutDialog(
            self.current_image,
            mask,
            self.current_file_path,
            self,
            preserve_mask=self.agi_panel.preserve_mask,
            source_alpha=self.current_alpha,
            local=local,
            recipes=self.color_panel.recipes.store.load(),
        )
        if mode is not None:
            dialog.mode.setCurrentIndex(dialog.mode.findData(mode))
        if self._run_tool(dialog) and dialog.selection is not None:
            self._use_selection(dialog.selection)

    def _on_object_selected(self, x, y):
        self._segment("select_object_at_point", x, y)

    def _on_object_box_selected(self, *coords):
        self._segment("select_object_with_box", *coords)

    def _on_object_path_selected(self, points):
        self._segment("select_object_with_path", points)

    def _switch_candidate(self, index):
        camera = self.model_manager.get_model("agi_camera")
        if camera is not None and self.agi_panel.selection is not None:
            self._start(
                lambda: camera.choose_candidate(index),
                lambda mask: self._on_segment_finished(mask, index),
                "切换轮廓",
            )

    def _on_segment_finished(self, mask, index=0):
        if mask is not None:
            self.agi_panel.update_selection_preview(mask)
            segmenter = self.model_manager.get_model("agi_camera").segmenter
            self.agi_panel.set_selection_result(
                True, count=segmenter.candidate_count, index=index
            )
            backend = segmenter.last_backend
            device = segmenter.device if backend != "traditional" else "cpu"
            if backend == "traditional":
                backend = "传统分割"
            self.statusbar.showMessage(
                f"物体分割完成 · {backend} / {device.upper()}", 5000
            )
        else:
            self._on_segment_error("未找到主体，请在主体周围重新框选")

    def _on_segment_error(self, error_msg: str):
        """分割错误回调"""
        print(f"[MainWindow] 分割错误: {error_msg}")
        previous = self.agi_panel.selection
        if previous is not None:
            self._use_selection(previous)
            self.agi_panel.selection_status.setText("已保留原选区")
            self.statusbar.showMessage(f"分割失败，已保留原选区 · {error_msg}", 9000)
        else:
            self._clear_selection()
            self.agi_panel.set_selection_result(False, f"分割失败：{error_msg}")
            self.statusbar.showMessage("物体分割失败", 3000)

    def _on_generate_object_3d(self, params):
        mask = self.agi_panel.selection
        if self.current_image is None or mask is None:
            self.statusbar.showMessage("请先在「主体与背景」中选择主体", 3000)
            return
        self._render_turntable(params, "生成物体动画", mask=mask)

    def _on_generate_multiview_3d(self, params):
        paths = list(dict.fromkeys(params.get("image_paths", [])))
        if len(paths) < 2:
            QMessageBox.warning(self, "提示", "请至少选择两张不同图片")
            return
        self._render_turntable(params, "多视角重建", paths=paths)

    def check_models(
        self, *, probe=False, encoders=False, optional=None, previous=None
    ):
        from ..core.model_status import ENCODERS, MODELS, report
        from ..utils.model_download import FILES
        from .model_status_dialog import ModelStatusDialog

        def inspect():
            worker = QThread.currentThread()
            if optional == "qwen":
                # Avoid holding two copies of the language model during a probe.
                self._release_parser()
            return report(
                probe_camera=probe,
                probe_encoders=encoders,
                probe_optional=optional,
                cancelled=worker.isInterruptionRequested,
                progress=worker.progress.emit,
            )

        def present(result):
            # Keep both sets of results for this visit while the files still match.
            for row in result["models"]:
                if row["state"] == "verified" and row["key"] in (previous or {}):
                    row.setdefault("probe", previous[row["key"]])
            action = self._run_tool(ModelStatusDialog(result, self, focus=optional))
            if action:
                saved = {r["key"]: r["probe"] for r in result["models"] if "probe" in r}
                self.check_models(
                    probe=action == ModelStatusDialog.Accepted,
                    encoders=action == ModelStatusDialog.PROBE_ENCODERS,
                    optional=ModelStatusDialog.PROBE_OPTIONAL.get(action),
                    previous=saved,
                )

        label, steps = "检查本地模型", 0
        if probe:
            label, steps = "实测相机模型", len(FILES)
        elif encoders:
            label, steps = "实测搜图与调色", len(ENCODERS)
        elif optional:
            label, steps = f"实测 {MODELS[optional][0]}", 1
        self._start(inspect, present, label, len(MODELS) + steps)

    def show_about(self):
        """显示关于对话框"""
        QMessageBox.about(
            self,
            "关于 AI全模态影像处理",
            f"""<h3>AI全模态影像处理 v{APP_VERSION}</h3>
            <p>一款基于AI的智能图像处理软件</p>
            <p><b>核心功能:</b></p>
            <ul>
                <li>一句话调色 - 自然语言智能调色</li>
                <li>曲线与配方 - 保存效果，批量导出照片副本</li>
                <li>图像特征检索 - 相似风格匹配</li>
                <li>主体与背景 · 抠图、局部调色与换背景</li>
                <li>3D 创作 · 模型与旋转动画</li>
            </ul>
            <p>有本地模型时可使用语义检索和 AI 深度估计。</p>
            """,
        )

    def closeEvent(self, event):
        if self._tool_dialog is not None:
            self._tool_dialog.reject()
            event.ignore()
            return
        if not self._closing and not self._may_discard():
            event.ignore()
            return
        self.color_panel._debounce_timer.stop()
        self._closing = True
        if self.thread is not None or self.model_manager.has_workers():
            event.ignore()
            self.setEnabled(False)
            if self.thread:
                self.thread.requestInterruption()
            self.statusbar.showMessage("正在等待后台任务安全结束…")
            QTimer.singleShot(100, self.close)
            return
        event.accept()


def main(*, on_ready=None):
    """主函数"""
    app = QApplication(sys.argv)
    app.setApplicationName("AI全模态影像处理")

    from PySide6.QtCore import QSettings

    window = MainWindow()
    window.bind_preferences(QSettings("AI Image Processor", "Desktop"))
    window.showMaximized()
    if on_ready is not None:
        QTimer.singleShot(0, lambda: on_ready(window))

    sys.exit(app.exec())


if __name__ == "__main__":
    main()
