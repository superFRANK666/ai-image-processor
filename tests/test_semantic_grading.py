from concurrent.futures import ThreadPoolExecutor
from unittest.mock import Mock

import numpy as np
import pytest

from src.ai import ColorGradingParams, NLPColorParser


@pytest.mark.parametrize(
    "command,expected",
    [
        ("提高曝光，降低对比度", {"exposure": 0.3, "contrast": 0.8}),
        ("调低饱和度提高曝光", {"saturation": 0.8, "exposure": 0.3}),
        ("曝光降低，对比度提升", {"exposure": -0.3, "contrast": 1.2}),
        ("提高自然饱和度", {"vibrance": 25}),
        ("黑白照片", {"saturation": 0.0}),
        ("提高曝光、清晰度和高光", {"exposure": 0.3, "clarity": 25, "highlights": 25}),
        ("不要提高对比度，降低色温", {"temperature": -25}),
        ("增加暗角并去除颗粒", {"vignette": 20}),
        ("降低对比度，稍微提高曝光", {"contrast": 0.8, "exposure": 0.15}),
    ],
)
def test_rules_do_not_load_encoder_or_leak_actions(monkeypatch, command, expected):
    init = Mock(side_effect=AssertionError("unexpected model load"))
    monkeypatch.setattr(NLPColorParser, "_init_text_encoder", init)
    parser = NLPColorParser(use_llm=False)
    assert parser.parse(command) == ColorGradingParams(**expected)
    output = []
    parser.parse_async(command, output.append)
    assert output == [ColorGradingParams(**expected)]
    init.assert_not_called()


def test_normalized_style_ranking_reuses_only_style_vectors():
    parser = NLPColorParser(use_llm=False)
    parser.COLOR_KEYWORDS = {"冷色": {"temperature": -15}, "暖色": {"temperature": 20}}
    # A much larger off-axis vector wins a raw dot product but loses on cosine.
    lookup = {"冷色": [10, 100], "暖色": [1, 0], "阳光": [2, 0], "其他": [-2, -2]}
    encoder = Mock()
    encoder.encode.side_effect = lambda words: [lookup[word] for word in words]
    parser.text_encoder = encoder
    result = parser._semantic_style_match("阳光")
    assert result == {"temperature": 20}
    result.clear()
    assert parser.get_style_suggestions("阳光") == ["暖色"]
    assert parser._semantic_style_match("其他") == {}
    assert parser._style_scores("阳光")[0] == ("暖色", 1.0)
    assert encoder.encode.call_count == 5
    assert parser.COLOR_KEYWORDS["暖色"] == {"temperature": 20}
    del parser.COLOR_KEYWORDS["冷色"]
    assert parser._semantic_style_match("阳光") == {"temperature": 20}
    assert encoder.encode.call_count == 7
    new = Mock()
    new.encode.side_effect = encoder.encode.side_effect
    parser.text_encoder = new
    assert parser._semantic_style_match("阳光") == {"temperature": 20}
    assert new.encode.call_count == 2


def test_multiple_first_requests_encode_vocabulary_once(monkeypatch):
    encoder = Mock()
    encoder.encode.side_effect = lambda words: np.ones((len(words), 4))
    parser = NLPColorParser(use_llm=False)
    init = Mock(side_effect=lambda: setattr(parser, "text_encoder", encoder))
    monkeypatch.setattr(parser, "_init_text_encoder", init)
    with ThreadPoolExecutor(max_workers=4) as pool:
        assert all(pool.map(parser._semantic_style_match, ["abc"] * 8))
    assert encoder.encode.call_count == 9
    init.assert_called_once()


def test_unrelated_sentence_below_cosine_threshold_keeps_defaults():
    parser = NLPColorParser(use_llm=False)
    parser.COLOR_KEYWORDS = {"温暖": {"temperature": 20}}
    parser.text_encoder = Mock()
    parser.text_encoder.encode.side_effect = [[[1, 0]], [[1, 2]]]
    assert parser.parse("明天几点出门？") == ColorGradingParams()


def test_encoder_recovers_from_bad_gpu_result_once():
    from src.ai.encoders import unit_vectors

    encoder = Mock(device="mps:0")
    encoder.encode.side_effect = [[0, np.nan], [0, 2]]
    assert unit_vectors(encoder, "abc", (2,)).tolist() == [0, 1]
    encoder.to.assert_called_once_with("cpu")
    assert encoder.encode.call_count == 2


def test_unrecognized_request_keeps_user_edits(app, editor):
    from .gui import until

    parser = editor._model("nlp_parser")
    parser.text_encoder = None
    editor.process_text_command("提高曝光，降低对比度")
    until(app, lambda: editor.thread is None)
    before = editor.current_image
    count = len(editor._history_stack)
    assert editor._current_params.contrast == 0.8
    editor.process_text_command("明天几点出门？")
    until(app, lambda: editor.thread is None)
    assert editor.current_image is before and len(editor._history_stack) == count
    assert "保留当前效果" in editor.statusbar.currentMessage()


@pytest.mark.parametrize("vector", [[0, 0], [np.nan, 2], [np.inf, 3], [], 0])
def test_broken_embeddings_never_choose_an_arbitrary_style(vector):
    parser = NLPColorParser(use_llm=False)
    parser.text_encoder = Mock()
    parser.text_encoder.encode.side_effect = lambda words: [vector] * len(words)
    assert parser.parse("abc") == ColorGradingParams()
    assert parser.get_style_suggestions("abc") == []
    assert parser._style_cache is None
