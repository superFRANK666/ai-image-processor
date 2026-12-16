import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event
from unittest.mock import Mock

import pytest
from PySide6.QtWidgets import QMessageBox

from src import models
from src.ai import ColorGradingParams, NLPColorParser, local_llm_analyzer
from src.ai.local_llm_analyzer import (
    QWEN_REPO,
    LocalLLMColorAnalyzer,
    _cuda_limits,
    _precision,
    checked_result,
    decode_result,
)
from src.core import model_status
from src.core.config_loader import load_llm_config
from src.core.language_probe import probe_language
from src.utils.model_download import model_spec

from .gui import until


def decision(temperature):
    return {"is_color_related": True, "parameters": {"temperature": temperature}}


def test_accept_only_one_valid_structured_decision():
    text = json.dumps(decision(20))
    assert decode_result(f"```json\n{text}\n```")["parameters"] == {"temperature": 20}
    assert decode_result(text)["is_color_related"]
    assert (
        checked_result({"is_color_related": False, "parameters": ""})["parameters"]
        == {}
    )
    assert (
        checked_result({**decision(20), "is_color_related": False})["parameters"] == {}
    )
    for data in (
        "no JSON",
        text[:-1],
        text + text,
        f"[{text}]",
        '{"is_color_related":false,"is_color_related":true}',
        '{"is_color_related":true,"parameters":{"exposure":1,"exposure":0}}',
        '{"is_color_related":true,"parameters":{"exposure":NaN}}',
        '{"is_color_related":true,"parameters":{"exposure":1e400}}',
    ):
        with pytest.raises(ValueError):
            decode_result(data)


@pytest.mark.parametrize(
    "data",
    [
        {},
        {"is_color_related": 1},
        {"is_color_related": "false"},
        {"is_color_related": True, "parameters": []},
        {"is_color_related": True, "parameters": {}},
        {"is_color_related": True, "parameters": {"unknown": 4}},
        decision(101),
        decision("-3"),
        decision(True),
    ],
)
def test_invalid_language_model_decisions_cannot_enter_history(data):
    with pytest.raises((ValueError, TypeError)):
        checked_result(data)


def test_input_limits_cancellation_and_single_flight(monkeypatch):
    analyzer = LocalLLMColorAnalyzer(lazy=True)
    loader = Mock()
    monkeypatch.setattr(analyzer, "_load_model", loader)
    for text in (" ", "a" * 513, None):
        with pytest.raises(ValueError):
            analyzer.analyze(text)
    with pytest.raises(InterruptedError):
        analyzer.analyze("稍微暖一点", cancelled=lambda: True)
    loader.assert_not_called()
    entered, finish = Event(), Event()
    analyzer.model = object()

    def generate(text, cancelled):
        entered.set()
        assert finish.wait(4)
        return decision(30)

    monkeypatch.setattr(analyzer, "_generate", generate)
    with ThreadPoolExecutor(1) as pool:
        task = pool.submit(analyzer.analyze, "金色的落日")
        try:
            assert entered.wait(3)
            with pytest.raises(RuntimeError, match="正在分析"):
                analyzer.analyze("更冷")
        finally:
            finish.set()
        assert task.result() == decision(30)
    assert analyzer.analyze("可以再提交") == decision(30)
    analyzer.unload()
    assert analyzer.model is None


def test_unverified_strict_model_never_loads_or_falls_back(tmp_path, monkeypatch):
    monkeypatch.setattr(local_llm_analyzer, "MODELS_DIR", tmp_path)
    strict = NLPColorParser(require_llm=True)
    with pytest.raises(RuntimeError, match="--only qwen"):
        strict.parse("提高曝光")
    assert not list(tmp_path.iterdir())
    monkeypatch.setenv("AIP_NO_AI", "1")
    with pytest.raises(RuntimeError, match="已停用"):
        NLPColorParser(require_llm=True)


def test_qwen_precision_is_scoped_to_the_selected_backend(tmp_path, monkeypatch):
    monkeypatch.delenv("AIP_LOW_MEMORY", raising=False)
    torch = Mock()
    local = tmp_path / Path(QWEN_REPO).name
    assert _precision(torch, "mps", local) == (
        torch.bfloat16,
        {"attn_implementation": "eager"},
    )
    torch.empty.assert_called_once_with(1, dtype=torch.bfloat16, device="mps")
    assert _precision(torch, "mps", tmp_path / "custom") == (torch.float16, {})
    assert _precision(torch, "cpu", local) == (torch.float32, {})
    monkeypatch.setenv("AIP_LOW_MEMORY", "1")
    assert _precision(torch, "cpu", local) == (torch.bfloat16, {})
    assert _precision(torch, "cpu", "custom") == (torch.float32, {})
    torch.cuda.is_bf16_supported.return_value = True
    assert _precision(torch, "cuda", local) == (torch.bfloat16, {})
    torch.cuda.is_bf16_supported.return_value = False
    assert _precision(torch, "cuda", local) == (torch.float16, {})
    torch.empty.side_effect = TypeError("unsupported")
    with pytest.raises(RuntimeError, match="--cpu"):
        _precision(torch, "mps", local)


def test_cuda_keys_from_json_and_invalid_config(tmp_path):
    example = Path(__file__).resolve().parents[1] / "llm_config.example.json"
    assert load_llm_config(example)["enabled"]
    assert _cuda_limits({"0": "2GiB", "cpu": "4GiB"}) == {0: "2GiB", "cpu": "4GiB"}
    assert _cuda_limits({"gpu": 2048}) == {0: 2048}
    for invalid in ({"gpu": 2, "0": 4}, {"0.1": 3}, {-1: 9}, {"cuda:7": 4}, 10):
        with pytest.raises((ValueError, TypeError)):
            _cuda_limits(invalid)
    path = tmp_path / "llm_config.json"
    for invalid in (
        {"enabled": "false"},
        {"device": "unknown"},
        {"model_name": ""},
        {"quantization": {"enabled": "false"}},
        {"max_memory": "4GB"},
    ):
        path.write_text(json.dumps({"enabled": True, **invalid}), encoding="utf8")
        assert load_llm_config(path) == {"enabled": False}


def test_low_memory_qwen_shares_weights_and_limits_each_conversion(monkeypatch):
    torch = pytest.importorskip("torch")
    from src.ai import cpu_llm

    class Tiny(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.embedding = torch.nn.Embedding(13, 4, dtype=torch.bfloat16)
            self.head = torch.nn.Linear(4, 13, bias=True, dtype=torch.bfloat16)
            self.head.weight = self.embedding.weight
            self.inner = torch.nn.Linear(4, 4, bias=False, dtype=torch.bfloat16)

        def get_input_embeddings(self):
            return self.embedding

    model = Tiny()
    monkeypatch.setattr(cpu_llm, "MAX_FLOAT_WEIGHTS", 16)
    original = model.embedding.weight
    cpu_llm.compact_qwen(model)
    assert model.head.weight is original and model.embedding.weight is original
    with torch.inference_mode():
        x = model.embedding(torch.tensor([0, 4, 8]))
        assert x.dtype == torch.float32
        hidden = model.inner(x)
        expected = torch.nn.functional.linear(
            hidden, original.float(), model.head.bias.float()
        )
        linear = Mock(wraps=torch.nn.functional.linear)
        monkeypatch.setattr(cpu_llm.F, "linear", linear)
        actual = model.head(hidden)
        assert linear.call_count == 4
        assert all(call.args[1].numel() <= 16 for call in linear.call_args_list)
        torch.testing.assert_close(actual, expected)


def test_model_free_panel_locks_text_mode(app, monkeypatch):
    from src.ui.color_grading_panel import ColorGradingPanel

    monkeypatch.setenv("AIP_NO_AI", "1")
    panel = ColorGradingPanel()
    assert panel.text_mode.currentData() == "rules"
    assert not panel.text_mode.isEnabled()
    panel.deleteLater()


def test_auto_mode_skips_named_adjustments_and_falls_back(app, monkeypatch):
    analyze = Mock(side_effect=ValueError("bad output"))
    monkeypatch.setattr(LocalLLMColorAnalyzer, "analyze", analyze)
    parser = NLPColorParser(use_llm=True, use_semantic=False)
    assert parser.parse("提高曝光").exposure == 0.3
    analyze.assert_not_called()
    assert parser.parse("暖调").temperature > 0
    assert "规则" in parser.last_backend and "不可用" in parser.last_backend
    success, errors = [], []
    thread = parser.parse_async("暖调", success.append, errors.append)
    until(app, lambda: success and not thread.isRunning())
    assert success[0].temperature > 0 and not errors

    strict = NLPColorParser(require_llm=True)
    thread = strict.parse_async("提高曝光", success.append, errors.append)
    until(app, lambda: errors and not thread.isRunning())
    assert len(success) == 1 and errors == ["bad output"]
    with pytest.raises(ValueError, match="bad output"):
        strict.parse("提高曝光")


def test_probe_checks_files_direction_device_and_cancellation(
    monkeypatch, tmp_path, capsys
):
    monkeypatch.setattr(model_status, "MODELS_DIR", tmp_path)
    folder = model_spec(tmp_path, "qwen")[0]
    folder.mkdir()
    monkeypatch.setitem(
        model_status.OPTIONAL_FILES["qwen"],
        "files",
        {"config.json": (2, hashlib.sha256(b"{}").hexdigest())},
    )
    analyze = Mock(
        side_effect=[decision(20), decision(-20), decision(10), decision(10)]
    )
    monkeypatch.setattr(LocalLLMColorAnalyzer, "analyze", analyze)
    command = ["--probe", "qwen", "--json"]
    assert models.main(command) == 1
    assert (
        json.loads(capsys.readouterr().out)["models"][0]["probe"]["state"] == "skipped"
    )
    analyze.assert_not_called()
    (folder / "config.json").write_bytes(b"{}")
    assert models.main(command) == 0
    result = json.loads(capsys.readouterr().out)
    probe = result["models"][0]["probe"]
    assert probe["device"] == result["preferred_device"]
    assert (probe["warm"], probe["cool"]) == (20, -20)
    assert models.main(command) == 1
    assert (
        json.loads(capsys.readouterr().out)["models"][0]["probe"]["state"] == "failed"
    )
    analyze.side_effect = InterruptedError()
    with pytest.raises(InterruptedError):
        probe_language(folder, "cpu")


def test_editor_cancel_failure_noop_and_mode_switch(editor, app, monkeypatch):
    panel = editor.color_panel
    panel.text_mode.setCurrentIndex(panel.text_mode.findData("qwen"))
    panel.text_input.setText("提高色温")
    warnings = Mock()
    monkeypatch.setattr(QMessageBox, "warning", warnings)
    started = Event()
    results = iter([decision(18), {"is_color_related": False}, decision(102)])

    def analyze(self, text, *, cancelled):
        assert self.standard_only
        self.device = "cpu"
        result = next(results, None)
        if result is not None:
            return result
        started.set()
        deadline = time.monotonic() + 4
        while not cancelled():
            assert time.monotonic() < deadline
            time.sleep(0.005)
        raise InterruptedError()

    monkeypatch.setattr(LocalLLMColorAnalyzer, "analyze", analyze)
    panel.apply_btn.click()
    until(app, lambda: editor.thread is None)
    assert editor._current_params == ColorGradingParams(temperature=18)
    assert "Qwen 2.5 / CPU" in editor.statusbar.currentMessage()
    before = editor.current_image
    count = len(editor._history_stack)
    for step in ("noop", "invalid", "cancel"):
        panel.apply_btn.click()
        if step == "cancel":
            until(app, started.is_set)
            assert editor.cancel_btn.isVisible() and not panel.text_mode.isEnabled()
            editor.cancel_btn.click()
        until(app, lambda: editor.thread is None)
        assert editor.current_image is before and len(editor._history_stack) == count
    warnings.assert_called_once()
    assert "取消" in editor.statusbar.currentMessage()
    release = Mock()
    monkeypatch.setattr(LocalLLMColorAnalyzer, "unload", release)
    panel.text_mode.setCurrentIndex(panel.text_mode.findData("rules"))
    release.assert_called_once()
    assert editor.model_manager.get_model("nlp_parser") is None
    parser = editor._model("nlp_parser")
    assert not parser.use_llm and parser.text_encoder is None
    panel.apply_btn.click()
    until(app, lambda: editor.thread is None)
    assert editor._current_params.temperature == 25
    assert "规则" in editor.statusbar.currentMessage()
