import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest

from src import models
from src.core import camera_probe, model_status
from src.core.locations import locations, user_home
from src.utils.model_download import FILES

from .gui import until


def test_checkout_and_read_only_install_locations(tmp_path, monkeypatch):
    for key in ("AIP_HOME", "AIP_MODELS_DIR", "XDG_DATA_HOME", "LOCALAPPDATA"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    install = tmp_path / "site-packages"
    root, weights = locations(install)
    assert root == user_home(sys.platform, tmp_path, {})
    assert weights == root / "models" and not root.exists()
    assert not install.exists()
    (install / "scripts").mkdir(parents=True)
    (install / "pyproject.toml").touch()
    (install / "scripts/download_all_models.py").touch()
    assert locations(install) == (install, install / "models")
    monkeypatch.setenv("AIP_HOME", str(tmp_path / "个人数据"))
    monkeypatch.setenv("AIP_MODELS_DIR", str(tmp_path / "另一个盘"))
    assert locations(install) == (tmp_path / "个人数据", tmp_path / "另一个盘")
    assert (
        user_home("darwin", tmp_path, {}).parent
        == tmp_path / "Library/Application Support"
    )
    assert user_home("linux", tmp_path, {}).parent == tmp_path / ".local/share"
    assert user_home("win32", tmp_path, {}).parent == tmp_path / "AppData/Local"
    env = {"XDG_DATA_HOME": str(tmp_path / "custom")}
    assert user_home("linux", tmp_path, env).parent == tmp_path / "custom"


def test_import_keeps_caller_directory_and_relative_config(tmp_path):
    home = tmp_path / "独立工作区"
    home.mkdir()
    (home / "模型").mkdir()
    config = {"enabled": True, "model_name": "模型", "offload_folder": "cache"}
    (home / "llm_config.json").write_text(json.dumps(config), encoding="utf-8")
    env = dict(os.environ)
    env.pop("AIP_MODELS_DIR", None)
    env.update(
        AIP_HOME=str(home),
        PYTHONPATH=str(Path(__file__).resolve().parents[1]),
        PYTHONIOENCODING="utf-8",
    )
    code = """
from pathlib import Path
import os
before = Path.cwd()
import main
from src.core.config import DATA_DIR, MODELS_DIR
from src.core.config_loader import load_llm_config
assert Path.cwd() == before
home = Path(os.environ["AIP_HOME"])
assert DATA_DIR == home / 'data' and MODELS_DIR == home / 'models'
result = load_llm_config()
assert Path(result['model_name']) == (home / '模型').resolve()
assert Path(result['offload_folder']) == (home / 'cache').resolve()
assert not DATA_DIR.exists() and not MODELS_DIR.exists()
"""
    subprocess.run([sys.executable, "-c", code], env=env, cwd=tmp_path, check=True)


@pytest.fixture
def local_models(tmp_path, monkeypatch):
    root = tmp_path / "模型测试"
    monkeypatch.setattr(model_status, "MODELS_DIR", root)
    monkeypatch.setattr(models, "MODELS_DIR", root)
    monkeypatch.setattr(model_status, "find_spec", lambda _: object())
    data = b"pinned test content"
    digest = hashlib.sha256(data).hexdigest()
    for key in list(FILES):
        monkeypatch.setitem(FILES, key, ("unused", {"weights": (len(data), digest)}))
    return root, data


def test_missing_interrupted_modified_and_verified(local_models):
    root, data = local_models
    key = "mobile-sam"

    def check():
        return model_status.inspect_model(root, key)

    assert check()["state"] == "missing" and not root.exists()
    folder = root / key
    folder.mkdir(parents=True)
    part = folder / "weights.part"
    part.write_bytes(data[:8])
    assert check()["state"] == "partial"
    assert check()["received_bytes"] == 8
    path = folder / "weights"
    path.write_bytes(data[::-1])
    assert check()["state"] == "mismatch"
    assert path.read_bytes() == data[::-1] and part.read_bytes() == data[:8]
    path.write_bytes(data)
    assert check()["state"] == "verified"
    with pytest.raises(InterruptedError):
        model_status.inspect_model(root, key, cancelled=lambda: True)
    with pytest.raises(InterruptedError):
        model_status.report(cancelled=lambda: True)


@pytest.mark.parametrize("key", ["qwen", "sam2"])
def test_optional_models_require_matching_files(local_models, monkeypatch, key):
    from src.utils.model_download import OPTIONAL_FILES, install_model, model_spec

    root, data = local_models
    entry = OPTIONAL_FILES[key]
    files = {
        "config.json": (2, hashlib.sha256(b"{}").hexdigest()),
        "model.safetensors": (len(data), hashlib.sha256(data).hexdigest()),
    }
    monkeypatch.setitem(entry, "files", files)
    folder, url, _ = model_spec(root, key)
    assert url.endswith(f"/{entry['repo']}/resolve/{entry['revision']}/")
    folder.mkdir(parents=True)
    (folder / "config.json").write_text("{}")
    assert model_status.inspect_model(root, key)["state"] == "partial"
    weight = folder / "model.safetensors"
    weight.write_bytes(data[::-1])
    assert model_status.inspect_model(root, key)["state"] == "mismatch"
    weight.write_bytes(data)
    assert model_status.inspect_model(root, key)["state"] == "verified"
    monkeypatch.setattr("urllib.request.urlopen", Mock(side_effect=AssertionError()))
    install_model(root, key)


def test_pinned_encoder_requires_complete_snapshot(local_models, monkeypatch):
    from src.utils.model_download import ENCODER_FILES, install_model

    root, data = local_models
    entry = ENCODER_FILES["clip"]
    files = {
        "modules.json": (2, hashlib.sha256(b"[]").hexdigest()),
        "0_CLIPModel/model.safetensors": (len(data), hashlib.sha256(data).hexdigest()),
    }
    monkeypatch.setitem(entry, "files", files)
    folder = root / "clip-ViT-B-32"
    (folder / "0_CLIPModel").mkdir(parents=True)
    weights = folder / "0_CLIPModel/model.safetensors"
    part = weights.with_suffix(".safetensors.part")
    part.write_bytes(data[:3])
    assert model_status.inspect_model(root, "clip")["received_bytes"] == 3
    part.unlink()
    weights.write_bytes(data)
    assert model_status.inspect_model(root, "clip")["state"] == "partial"
    (folder / "modules.json").write_bytes(b"{}")
    assert model_status.inspect_model(root, "clip")["state"] == "mismatch"
    (folder / "modules.json").write_bytes(b"[]")
    result = model_status.inspect_model(root, "clip")
    assert result["state"] == "verified" and result["expected_bytes"] == len(data) + 2
    # A verified install must work without contacting the Hub.
    monkeypatch.setattr("urllib.request.urlopen", Mock(side_effect=AssertionError()))
    install_model(root, "clip")


def test_cli_status_never_installs_and_probe_skips_unverified(
    local_models, monkeypatch, capsys
):
    root, data = local_models
    install = Mock(side_effect=AssertionError("unexpected network call"))
    monkeypatch.setattr(models, "install_model", install)
    trial = Mock(return_value={"state": "passed", "detail": "ok"})
    monkeypatch.setattr(camera_probe, "probe", trial)
    assert models.main(["--json", "--camera"]) == 1
    result = json.loads(capsys.readouterr().out)
    assert all(row["state"] == "missing" for row in result["models"])
    assert not root.exists()
    folder = root / "mobile-sam"
    folder.mkdir(parents=True)
    (folder / "weights").write_bytes(data)
    assert models.main(["--probe-camera", "--json"]) == 1
    result = json.loads(capsys.readouterr().out)
    assert {r["probe"]["state"] for r in result["models"]} == {"passed", "skipped"}
    assert trial.call_count == 1 and trial.call_args.args[0] == "mobile-sam"
    assert models.main(["--status", "--only", "mobile-sam"]) == 0
    assert "SHA-256" in capsys.readouterr().out
    assert models.main([]) == 0
    install.assert_not_called()


def test_legacy_and_installed_commands_share_destination(local_models, monkeypatch):
    root, _ = local_models
    install = Mock()
    monkeypatch.setattr(models, "install_model", install)
    assert models.main(["--camera"]) == 0
    assert [call.args for call in install.call_args_list] == [
        (root, key) for key in FILES
    ]
    install.reset_mock()
    assert (
        models.main(["--only", "mobile-sam", "mobile-sam"], install_default=True) == 0
    )
    install.assert_called_once_with(
        root, "mobile-sam", progress=models._download_progress
    )


def test_probe_reports_cpu_fallback_and_model_failure(monkeypatch):
    monkeypatch.setattr(
        camera_probe, "_segment", lambda *_: ("cpu", {"circle_iou": 1.0})
    )
    assert camera_probe.probe("mobile-sam", "cpu")["state"] == "passed"
    result = camera_probe.probe("mobile-sam", "mps")
    assert result["state"] == "fallback" and result["device"] == "cpu"
    monkeypatch.setattr(
        camera_probe, "_depth", Mock(side_effect=RuntimeError("offline"))
    )
    assert camera_probe.probe("depth-anything-small", "cpu") == {
        "state": "failed",
        "detail": "offline",
    }


def test_probe_rejects_a_nonempty_but_unrelated_mask(monkeypatch):
    other = np.zeros((480, 640), np.uint8)
    other[:20, :20] = 255
    segmenter = Mock(device="cpu", last_backend="MobileSAM")
    segmenter.segment_with_box.return_value = other
    monkeypatch.setattr(
        "src.ai.agi_camera.ObjectSegmenter", Mock(return_value=segmenter)
    )
    result = camera_probe.probe("mobile-sam", "cpu")
    assert result["state"] == "failed" and "交并比" in result["detail"]


def test_encoder_probes_compare_correct_pairs_and_do_not_load_unverified_models(
    local_models, monkeypatch, capsys
):
    from src.core import encoder_probe

    root, data = local_models
    for entry in model_status.ENCODER_FILES.values():
        folder = root / entry["repo"].split("/")[-1]
        folder.mkdir(parents=True)
        monkeypatch.setitem(
            entry, "files", {"weights": (len(data), hashlib.sha256(data).hexdigest())}
        )
        (folder / "weights").write_bytes(data)

    monkeypatch.setenv("AIP_DEVICE", "cpu")
    encoder = Mock(device="cpu")
    clip = np.eye(2, 512, dtype=np.float32)
    paired = np.tile(np.eye(2, 384, dtype=np.float32), (2, 1))
    encoder.encode.side_effect = [clip, clip, clip, paired]
    factory = Mock(return_value=encoder)
    monkeypatch.setattr(encoder_probe, "load_encoder", factory)
    assert models.main(["--probe-encoders", "--json"]) == 0
    rows = json.loads(capsys.readouterr().out)["models"]
    assert [r["probe"]["dimensions"] for r in rows] == [512, 512, 384]
    assert all(r["probe"]["correct"] == 2 for r in rows)
    assert all(call.kwargs["local_files_only"] for call in factory.call_args_list)
    encoder.encode.side_effect = [clip, clip[::-1], paired]
    assert models.main(["--probe-encoders", "--json"]) == 1
    rows = json.loads(capsys.readouterr().out)["models"]
    assert [r["probe"]["state"] for r in rows] == ["failed", "skipped", "passed"]
    (root / "clip-ViT-B-32" / "weights").unlink()
    encoder.encode.side_effect = [paired]
    factory.reset_mock()
    assert models.main(["--probe-encoders", "--json"]) == 1
    assert factory.call_count == 1


@pytest.mark.parametrize(
    "device,key,eager",
    [
        ("cpu", "multilingual", False),
        ("cuda", "multilingual", False),
        ("mps", "clip", False),
        ("mps", "minilm", False),
        ("mps", "multilingual", True),
    ],
)
def test_mps_attention_workaround_is_specific(monkeypatch, device, key, eager):
    from types import SimpleNamespace

    from src.ai import encoders

    constructor = Mock()
    monkeypatch.setitem(sys.modules, "torch", Mock())
    monkeypatch.setitem(
        sys.modules,
        "sentence_transformers",
        SimpleNamespace(SentenceTransformer=constructor),
    )
    monkeypatch.setattr(encoders, "torch_device", lambda *_: device)
    kwargs = {"local_files_only": True}
    path = model_status.ENCODERS[key]
    encoders.load_encoder(path, **kwargs)
    if eager:
        kwargs["model_kwargs"] = {"attn_implementation": "eager"}
    constructor.assert_called_once_with(path, device=device, **kwargs)


def test_older_encoder_api_retries_cpu_without_unavailable_options(monkeypatch):
    from types import SimpleNamespace

    from src.ai import encoders

    encoder = Mock()
    constructor = Mock(side_effect=[TypeError("model_kwargs"), encoder])
    monkeypatch.setitem(sys.modules, "torch", Mock())
    monkeypatch.setitem(
        sys.modules,
        "sentence_transformers",
        SimpleNamespace(SentenceTransformer=constructor),
    )
    monkeypatch.setattr(encoders, "torch_device", lambda *_: "mps")
    path = model_status.ENCODERS["multilingual"]
    assert encoders.load_encoder(path, local_files_only=True) is encoder
    constructor.assert_called_with(path, device="cpu", local_files_only=True)


def test_desktop_inspection_keeps_photo_and_selection(
    app, editor, local_models, monkeypatch
):
    root, data = local_models
    for key in FILES:
        (root / key).mkdir(parents=True)
        (root / key / "weights").write_bytes(data)
    image = editor.current_image
    mask = np.full(image.shape[:2], 63, np.uint8)
    editor._use_selection(mask)
    probe = Mock(return_value={"state": "passed", "detail": "通过 · CPU · 12 ms"})
    monkeypatch.setattr(camera_probe, "probe", probe)
    seen = []

    def present(dialog):
        dialog.show()
        dialog.grab()
        assert dialog.test_btn.isEnabled()
        assert dialog.folder.text() == str(root)
        assert dialog.table.item(0, 2).text() == "SHA-256 通过"
        dialog.table.setCurrentCell(3, 0)
        assert dialog.command == "python -m src.models --only clip multilingual"
        seen.append(dialog.table.item(0, 3).text())
        if len(seen) == 1:
            dialog.test_btn.click()
        else:
            dialog.reject()
        dialog.deleteLater()
        return dialog.result()

    monkeypatch.setattr(editor, "_run_tool", present)
    editor.model_status_action.trigger()
    until(app, lambda: editor.thread is None and len(seen) == 2)
    assert seen == ["未实测", "通过 · CPU · 12 ms"]
    assert probe.call_count == 2 and editor.current_image is image
    assert editor.agi_panel.selection is mask
    assert editor.model_manager.get_model("agi_camera") is None
    assert not editor.isWindowModified()
