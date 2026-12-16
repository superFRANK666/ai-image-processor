"""One menu for the document, matte, render and batch export actions."""

from PySide6.QtWidgets import QMenu


class ExportMenu(QMenu):
    def __init__(self, editor):
        super().__init__("导出", editor)
        self.setToolTipsVisible(True)
        self.export_copy = self.addAction(
            "图片副本…", lambda: editor.save_image_as(copy=True)
        )
        self.subject_exports = []
        for label, mode in (("透明图片…", "transparent"), ("黑白蒙版…", "mask")):
            action = self.addAction(
                label, lambda checked=False, value=mode: editor.open_cutout(mode=value)
            )
            action.setToolTip("请先选择主体，然后在效果窗口确认导出")
            self.subject_exports.append(action)
        camera = editor.agi_panel
        self.addSeparator()
        for action in (
            camera.save_frame_btn,
            camera.export_gif_btn,
            camera.export_video_btn,
            camera.export_model_btn,
            camera.export_rotation_btn,
        ):
            self.addAction(action)
        self.addSeparator()
        self.addAction(editor.batch_action)
        for action in (camera.export_model_btn, camera.export_rotation_btn):
            action.setToolTip("在「3D 创作」中生成模型后可用")
        for action in (camera.export_gif_btn, camera.export_video_btn):
            action.setToolTip("在「3D 创作」中生成旋转动画后可用")
        camera.save_frame_btn.setToolTip("请先生成模型或动画")
        self.export_warning = self.insertSection(
            camera.save_frame_btn, "上次生成的结果 · 输入已更改"
        )
        self.export_warning.setVisible(False)

    def sync(self, active, camera):
        self.export_copy.setEnabled(active)
        self.export_warning.setVisible(not camera.stale.isHidden())
        for action in self.subject_exports:
            action.setEnabled(active and camera.selection is not None)
