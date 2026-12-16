"""Compact descriptions of changes between two sets of grading parameters."""

from ..ai.nlp_color_parser import ColorGradingParams

_LABELS = {
    "exposure": "曝光",
    "contrast": "对比度",
    "highlights": "高光",
    "shadows": "阴影",
    "whites": "白色",
    "blacks": "黑色",
    "temperature": "色温",
    "tint": "色调",
    "vibrance": "自然饱和度",
    "saturation": "饱和度",
    "hue_shift": "色相",
    "split_tone_shadows": "阴影色",
    "split_tone_highlights": "高光色",
    "split_tone_balance": "分离色调平衡",
    "clarity": "清晰度",
    "dehaze": "去雾",
    "vignette": "暗角",
    "grain": "颗粒",
    "fade": "褪色",
    "tone_curve": "曲线",
}


def describe_step(params, previous):
    if params is None:
        return "原图"
    defaults = ColorGradingParams().to_dict()
    before = previous.to_dict() if previous else defaults
    after = params.to_dict()
    changes, resets = [], []
    for key, name in _LABELS.items():
        value = after[key]
        if before[key] == value:
            continue
        # A fresh preset often resets many sliders. Prefer naming its new
        # effects over listing controls which simply returned to neutral.
        labels = resets if value == defaults[key] else changes
        if key == "tone_curve":
            labels.append(f"曲线 {len(value)} 点" if value else "清除曲线")
        elif isinstance(value, list):
            labels.append(name)
        else:
            labels.append(f"{name} {value:.4g}")
    changes.extend(resets)
    if not changes:
        return "应用调色参数"
    summary = " · ".join(changes[:2])
    return summary if len(changes) <= 2 else f"{summary} 等 {len(changes)} 项"


def fill_history_menu(menu, undo, redo, current, saved, jump, restore):
    """Keep callbacks free of references to cached pixel arrays."""
    menu.clear()
    entries = [step.params for step in undo] + [current]
    entries.extend(step.params for step in reversed(redo))
    for index, params in enumerate(entries):
        distance = index - len(undo)
        previous = entries[index - 1] if index else None
        title = describe_step(params, previous)
        if params == saved:
            title += "  ·  已保存"
        action = menu.addAction(f"{index + 1:02d}   {title}")
        if distance:
            action.triggered.connect(lambda checked=False, n=distance: jump(n))
        else:
            action.setCheckable(True)
            action.setChecked(True)
            action.setEnabled(False)
    if current != saved and saved not in entries:
        menu.addSeparator()
        menu.addAction("恢复上次保存的调整", restore)
