"""Undo and redo keep recipes even when full-resolution frames are evicted."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np

    from ..ai.nlp_color_parser import ColorGradingParams


@dataclass(frozen=True, eq=False)
class GradeStep:
    # The editor publishes immutable images and validated grading parameters.
    # Only the original has no parameters. An evicted step has no image.
    image: np.ndarray | None
    params: ColorGradingParams | None


class EditStack:
    def __init__(self, max_steps, max_bytes):
        self._steps = []
        self.max_steps = max_steps
        self.max_bytes = max_bytes

    def __len__(self):
        return len(self._steps)

    def __getitem__(self, index):
        return self._steps[index]

    def clear(self):
        self._steps.clear()

    def push(self, step):
        self._steps.append(step)
        if len(self._steps) > self.max_steps:
            self._steps.pop(0)
        budget = self.max_bytes
        for index in range(len(self._steps) - 1, -1, -1):
            item = self._steps[index]
            if item.params is None or item.image is None:
                # The original buffer stays in the editor regardless of history.
                continue
            if item.image.nbytes <= budget:
                budget -= item.image.nbytes
            else:
                self._steps[index] = replace(item, image=None)

    def transfer(self, other, current, count):
        """Commit a successful jump, skipping intermediate renders."""
        if not 1 <= count <= len(self):
            raise ValueError("无效的历史记录位置")
        other.push(current)
        for _ in range(count - 1):
            other.push(self._steps.pop())
        self._steps.pop()
