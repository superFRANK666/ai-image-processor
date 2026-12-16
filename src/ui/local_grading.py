"""Two independent recipe selectors for masked colour grading."""

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QComboBox,
    QFormLayout,
    QPushButton,
    QSizePolicy,
    QSpinBox,
    QWidget,
)

from ..ai.local_grading import LocalGrade
from .recipe_bar import add_recipes
from .ui_utils import WheelBlocker


class LocalGradeControls(QWidget):
    changed = Signal()

    def __init__(self, saved):
        super().__init__()
        self._blocker = WheelBlocker(self)
        form = QFormLayout(self)
        form.setContentsMargins(0, 0, 0, 0)
        form.setFieldGrowthPolicy(QFormLayout.AllNonFixedFieldsGrow)
        self.subject, self.subject_amount = self._row(form, "主体", saved)
        self.background, self.background_amount = self._row(form, "背景", saved)
        self.background.setCurrentIndex(self.background.findText("黑白"))
        self.swap = QPushButton("交换两组配方与强度")
        self.swap.clicked.connect(self._swap)
        form.addRow(self.swap)

    def _row(self, form, name, saved):
        recipe = QComboBox()
        recipe.setAccessibleName(f"{name}配方")
        recipe.setMinimumContentsLength(6)
        recipe.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        recipe.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        recipe.installEventFilter(self._blocker)
        recipe.addItem("保持当前颜色")
        add_recipes(recipe, saved)
        form.addRow(f"{name}配方", recipe)
        strength = QSpinBox()
        strength.setAccessibleName(f"{name}强度")
        strength.setRange(0, 100)
        strength.setSuffix(" %")
        strength.setValue(100)
        strength.setEnabled(False)
        strength.installEventFilter(self._blocker)
        form.addRow(f"{name}强度", strength)

        def selected():
            strength.setEnabled(recipe.currentData() is not None)
            recipe.setToolTip(recipe.currentText())
            self.changed.emit()

        recipe.currentIndexChanged.connect(selected)
        strength.valueChanged.connect(lambda: self.changed.emit())
        return recipe, strength

    def _swap(self):
        fg, bg = self.subject.currentIndex(), self.background.currentIndex()
        a, b = self.subject_amount.value(), self.background_amount.value()
        self.subject.setCurrentIndex(bg)
        self.background.setCurrentIndex(fg)
        self.subject_amount.setValue(b)
        self.background_amount.setValue(a)

    def settings(self):
        return LocalGrade(
            self.subject.currentData(),
            self.background.currentData(),
            self.subject_amount.value(),
            self.background_amount.value(),
        )
