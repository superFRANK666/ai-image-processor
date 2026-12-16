"""A shared, editable filter menu for the library, picker and manager."""

from PySide6.QtGui import QColor
from PySide6.QtWidgets import QColorDialog, QMenu, QToolButton

from ..ai.library_filters import SHAPES, TONES, LibraryQuery
from ..core.runtime import models_enabled


class LibraryFilterButton(QToolButton):
    def __init__(self, field, search):
        super().__init__()
        self.field = field
        self.search = search
        self.setMinimumWidth(82)
        self.setAccessibleName("筛选图库")
        self.setToolTip("按主色、画幅或明暗筛选。可与名称和搜图描述组合")
        self.setPopupMode(QToolButton.InstantPopup)
        menu = QMenu(self)
        menu.aboutToShow.connect(self._populate)
        self.setMenu(menu)
        field.setClearButtonEnabled(True)
        field.setPlaceholderText(
            "名称、场景或 #色值" if models_enabled() else "名称、路径或 #色值"
        )
        field.textChanged.connect(self._refresh)
        field.textEdited.connect(self._on_edit)
        self._refresh()

    def _on_edit(self, value):
        if not value:
            self.search()

    def _refresh(self):
        query = LibraryQuery.parse(self.field.text())
        count = sum(bool(v) for v in (query.shape, query.tone, query.color))
        self.setText(f"筛选 {count}" if count else "筛选")

    def _populate(self):
        menu = self.menu()
        menu.clear()
        query = LibraryQuery.parse(self.field.text())
        menu.addAction("选择主色…", self._pick)
        if query.color:
            menu.addAction(f"移除 {query.color}", lambda: self._set("color", ""))
        for key, choices in (("shape", SHAPES), ("tone", TONES)):
            menu.addSeparator()
            for name in choices:
                action = menu.addAction(name)
                action.setCheckable(True)
                action.setChecked(name == getattr(query, key))
                action.triggered.connect(
                    lambda checked, k=key, n=name: self._set(k, n if checked else "")
                )
        menu.addSeparator()
        action = menu.addAction("清除筛选", self._reset)
        action.setEnabled(query.filtered)

    def _pick(self):
        current = LibraryQuery.parse(self.field.text())
        color = QColorDialog.getColor(
            QColor(current.color or "#4285F4"), self, "查找主色接近的照片"
        )
        if color.isValid():
            self._set("color", color.name().upper())

    def _set(self, key, value):
        query = LibraryQuery.parse(self.field.text())
        self.field.setText(query.with_option(key, value))
        self.search()

    def _reset(self):
        self.field.setText(LibraryQuery.parse(self.field.text()).text)
        self.search()
