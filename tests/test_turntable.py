"""Check geometry, files and Qt state independently of the optional 3D stack."""

import base64
import json
import struct
import time
from threading import Event
from unittest.mock import Mock

import cv2
import numpy as np
import pytest
from PIL import Image
from PySide6.QtWidgets import QFileDialog, QMessageBox

from src.ai import AGICamera, Animation3DRenderer, Image3DGenerator
from src.utils.animation_io import save_gif, save_video
from src.utils.image_io import imread

from .gui import until


@pytest.fixture
def camera(monkeypatch):
    # Never load an installed model or require a native GL context in these tests.
    monkeypatch.setenv("AIP_NO_AI", "1")
    result = AGICamera(use_gpu=False)
    result.renderer = Animation3DRenderer(96, 80)
    result.renderer.use_open3d = False
    return result


@pytest.fixture
def mesh(camera):
    image = np.full((40, 64, 3), (80, 100, 172), dtype=np.uint8)
    return camera.capture_to_3d(image, 0.5, 32)


def _gltf(path):
    raw = path.read_bytes()
    if path.suffix == ".glb":
        magic, version, size, n, kind = struct.unpack_from("<4sIII4s", raw)
        assert (magic, version, size, kind) == (b"glTF", 2, len(raw), b"JSON")
        assert n % 4 == 0
        document = json.loads(raw[20 : 20 + n])
        data = raw[28 + n :]
        assert struct.unpack_from("<I4s", raw, 20 + n) == (len(data), b"BIN\0")
    else:
        document = json.loads(raw)
        uri = document["buffers"][0]["uri"]
        assert uri.startswith("data:application/octet-stream;base64,")
        data = base64.b64decode(uri.split(",", 1)[1], validate=True)
    assert len(data) == document["buffers"][0]["byteLength"]

    def array(i):
        accessor = document["accessors"][i]
        view = document["bufferViews"][accessor["bufferView"]]
        dtype = {5125: "<u4", 5126: "<f4"}[accessor["componentType"]]
        values = np.frombuffer(data, dtype, view["byteLength"] // 4, view["byteOffset"])
        return values.reshape(accessor["count"], -1)

    return document, array


@pytest.mark.parametrize("extension", ["gltf", "glb"])
@pytest.mark.parametrize("axis", ["x", "y", "z"])
def test_turntable_file_contains_mesh_colours_and_rotation(
    tmp_path, camera, mesh, extension, axis
):
    neighbor = tmp_path / "gltf_buffer_0.bin"
    neighbor.write_bytes(b"other export")
    path = tmp_path / f"旋转.{extension}"
    camera.export_3d_model(mesh, path, extension, rotation=(axis, 2.5))
    assert set(tmp_path.iterdir()) == {neighbor, path}
    assert neighbor.read_bytes() == b"other export"
    doc, array = _gltf(path)
    part = doc["meshes"][0]["primitives"][0]
    attributes = part["attributes"]
    np.testing.assert_array_equal(array(attributes["POSITION"]), mesh.vertices)
    np.testing.assert_array_equal(array(part["indices"]).reshape(-1, 3), mesh.faces)
    np.testing.assert_allclose(
        np.linalg.norm(array(attributes["NORMAL"]), axis=1), 1, atol=1e-6
    )
    rgb = array(attributes["COLOR_0"])
    np.testing.assert_allclose(
        rgb[0], ((mesh.colors[0] + 0.055) / 1.055) ** 2.4, atol=1e-6
    )
    assert doc["materials"][0]["doubleSided"]
    (animation,) = doc["animations"]
    assert animation["channels"][0]["target"] == {"node": 0, "path": "rotation"}
    (sampler,) = animation["samplers"]
    times, rotations = array(sampler["input"]).ravel(), array(sampler["output"])
    assert times[0] == 0 and times[-1] == 2.5 and (np.diff(times) > 0).all()
    np.testing.assert_allclose(np.linalg.norm(rotations, axis=1), 1, atol=1e-6)
    angles = 2 * np.arctan2(rotations[:, "xyz".index(axis)], rotations[:, 3])
    np.testing.assert_allclose(angles, times * 2 * np.pi / 2.5, atol=1e-6)
    camera.export_3d_model(mesh, path, extension)
    assert "animations" not in _gltf(path)[0]


def test_bad_export_and_cancellation_preserve_existing_file(tmp_path, mesh, camera):
    path = tmp_path / "original.glb"
    path.write_bytes(b"previous")
    with pytest.raises(ValueError):
        camera.export_3d_model(mesh, path, "glb", rotation=("a", 1))
    with pytest.raises(InterruptedError):
        camera.export_3d_model(
            mesh, path, "glb", cancelled=Mock(side_effect=[False, True])
        )
    mesh.faces[1, 1] = len(mesh.vertices)
    with pytest.raises(ValueError):
        camera.export_3d_model(mesh, path, "glb")
    assert path.read_bytes() == b"previous" and list(tmp_path.iterdir()) == [path]


def test_subject_mesh_excludes_holes_reindexes_and_preserves_aspect(camera, mesh):
    x, y, _ = np.ptp(mesh.vertices, axis=0)
    assert x / y == pytest.approx(64 / 40)
    image = np.full((40, 64, 3), 130, np.uint8)
    mask = np.zeros((40, 64), np.uint8)
    mask[5:-5, 6:-6] = 255
    mask[12:21, 11:22] = 0
    camera.use_selection(image, mask)
    clipped = camera.capture_object_3d(mesh_resolution=64)
    assert len(clipped.faces) < (40 - 1) * (64 - 1) * 2
    np.testing.assert_array_equal(
        np.unique(clipped.faces), np.arange(len(clipped.vertices))
    )
    u, v = np.rint(clipped.uvs * [63, 39]).astype(int).T
    assert mask[v, u].all()
    np.testing.assert_allclose(
        clipped.vertices.max(0) + clipped.vertices.min(0), 0, atol=1e-6
    )
    mask.fill(0)
    mask[0, 0] = 255
    with pytest.raises(ValueError, match="选区过细"):
        camera.capture_object_3d(mesh_resolution=8)


def test_boundary_discontinuity_reduced_without_blurring_interior():
    depth = np.zeros((128, 128), np.float32)
    depth[26:-26, 26:-26] = 0.75
    depth[64, 64] = 0.2
    alpha = np.zeros_like(depth, dtype=np.uint8)
    alpha[25:-25, 25:-25] = 255
    actual = Image3DGenerator._stabilize_outline(depth, alpha)
    assert 0.6 < actual[25, 64] < 0.75
    assert actual[24, 64] == 0
    np.testing.assert_array_equal(depth[30:-30, 30:-30], actual[30:-30, 30:-30])


def test_interrupted_render_reports_only_finished_frames(camera, mesh):
    seen = []
    with pytest.raises(InterruptedError):
        camera.renderer.render_rotation_frames(
            mesh, 10, progress=seen.append, cancelled=lambda: len(seen) == 2
        )
    assert seen == [1, 2]


def test_dense_projection_matches_ordered_opencv_fills(camera):
    import itertools

    renderer = camera.renderer
    w, h = renderer.width, renderer.height
    rng = np.random.default_rng(376)
    # Every ordered triangle in a 2 x 2 pixel footprint, including collapsed
    # vertices. Mix these with larger faces that can cover any of the same pixels.
    corners = list(itertools.product((0, 1), repeat=2))
    tiny = np.array(list(itertools.product(corners, repeat=3)), np.int32)
    tiny = np.tile(tiny, (90, 1, 1))
    tiny += rng.integers([0, 0], [w - 1, h - 1], (len(tiny), 1, 2), dtype=np.int32)
    broad = rng.integers([0, 0], [w, h], (36, 3, 2), dtype=np.int32)
    triangles = np.concatenate([tiny, broad])
    colors = rng.integers(0, 256, (len(triangles), 3), dtype=np.uint8)
    order = rng.permutation(len(triangles))
    expected = np.full((h, w, 3), 25, np.uint8)
    for i in order:
        cv2.fillConvexPoly(expected, triangles[i], colors[i].tolist())
    result = renderer._paint_faces(triangles, colors, order, lambda: False)
    np.testing.assert_array_equal(result, expected)


def test_gif_rounds_cumulative_time_and_cancels_cleanly(tmp_path):
    frames = [np.full((48, 64, 3), 8 * i, np.uint8) for i in range(30)]
    path = tmp_path / "旋转.gif"
    save_gif(frames, path, 30)
    with Image.open(path) as im:
        duration = 0
        assert im.n_frames == len(frames)
        for i in range(im.n_frames):
            im.seek(i)
            duration += im.info["duration"]
        assert duration == 1000
    original = path.read_bytes()
    seen = []
    with pytest.raises(InterruptedError):
        save_gif(
            frames, path, 30, progress=seen.append, cancelled=lambda: len(seen) == 2
        )
    assert seen == [1, 2] and path.read_bytes() == original
    assert list(tmp_path.iterdir()) == [path]


def test_failed_video_readback_never_publishes(tmp_path, monkeypatch):
    frames = [np.zeros((48, 64, 3), np.uint8)] * 3
    path = tmp_path / "movie.mp4"
    path.write_bytes(b"existing video")
    writer, capture = Mock(), Mock()
    writer.isOpened.return_value = True
    capture.read.side_effect = [(True, frames[0]), (False, None)]
    monkeypatch.setattr(cv2, "VideoWriter", Mock(return_value=writer))
    monkeypatch.setattr(cv2, "VideoCapture", Mock(return_value=capture))
    with pytest.raises(OSError, match="读回"):
        save_video(frames, path, 30)
    writer.release.assert_called_once()
    capture.release.assert_called_once()
    assert path.read_bytes() == b"existing video" and list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize("ext", ["mp4", "avi"])
def test_native_video_roundtrip(tmp_path, ext):
    frames = [np.full((48, 64, 3), 20 * i, np.uint8) for i in range(9)]
    path = tmp_path / f"视频.{ext}"
    save_video(frames, path, 24)
    video = cv2.VideoCapture(str(path))
    try:
        assert video.get(cv2.CAP_PROP_FPS) == pytest.approx(24, abs=0.1)
        for frame in frames:
            ok, decoded = video.read()
            assert ok and decoded.shape == frame.shape
            assert decoded.mean() == pytest.approx(frame.mean(), abs=8)
        assert not video.read()[0]
    finally:
        video.release()


def test_preview_scrub_save_and_cancel_restore_the_same_model(
    monkeypatch, tmp_path, app, editor, camera
):
    panel = editor.agi_panel
    editor.resize(910, 605)
    editor.tabs.setCurrentIndex(1)
    app.processEvents()
    errors = Mock()
    monkeypatch.setattr(QMessageBox, "warning", errors)
    editor.model_manager.register_model("agi_camera", lambda: camera)
    panel.resolution_combo.setCurrentText("128")
    panel.frames_spin.setValue(30)
    panel.axis_combo.setCurrentIndex(1)
    mask = np.full(editor.current_image.shape[:2], 255, dtype=np.uint8)
    mask[:, :21] = 0
    editor._use_selection(mask)
    panel.source.setCurrentIndex(1)
    panel.generate_btn.click()
    until(app, lambda: editor.thread is None)
    errors.assert_not_called()
    mesh = panel.get_current_mesh()
    assert mesh is not None and panel.export_rotation_btn.isEnabled()
    assert panel.timeline.maximum() == 29 and len(panel._frames) == 30
    assert editor.workspaces.stage.currentWidget() is panel.preview and panel.timeline.isVisible()
    assert editor.agi_scroll.horizontalScrollBar().maximum() == 0
    panel.play_btn.click()
    until(app, lambda: panel.preview.index > 0)
    panel.timeline.setValue(19)
    assert panel.preview.index == 19 and not panel.preview.is_playing()
    assert panel.frame_label.text() == "20 / 30"
    image = tmp_path / "当前帧.png"
    monkeypatch.setattr(
        QFileDialog, "getSaveFileName", lambda *args: (str(image), "PNG (*.png)")
    )
    panel.save_frame_btn.trigger()
    until(app, lambda: editor.thread is None)
    np.testing.assert_array_equal(imread(str(image)), panel._frames[19])

    # Axis and frame count on the panel now describe the *next* render.
    # This export must rotate the visible mesh around its original X axis.
    panel.frames_spin.setValue(60)
    panel.axis_combo.setCurrentIndex(2)
    panel.fps_spin.setValue(15)
    path = tmp_path / "模型"
    monkeypatch.setattr(
        QFileDialog, "getSaveFileName", lambda *args: (str(path), "GLB (*.glb)")
    )
    panel.export_rotation_btn.trigger()
    until(app, lambda: editor.thread is None)
    document, array = _gltf(path.with_suffix(".glb"))
    sampler = document["animations"][0]["samplers"][0]
    assert array(sampler["input"])[-1, 0] == 2
    assert array(sampler["output"])[2, 0] == 1
    np.testing.assert_array_equal(array(0), mesh.vertices)

    entered = Event()

    def blocked(*args, cancelled, **kwargs):
        entered.set()
        deadline = time.monotonic() + 4
        while not cancelled():
            assert time.monotonic() < deadline
            time.sleep(0.005)
        raise InterruptedError()

    monkeypatch.setattr(camera.renderer, "render_rotation_frames", blocked)
    panel.source.setCurrentIndex(0)
    panel.output.setCurrentIndex(1)
    panel.generate_btn.click()
    until(app, entered.is_set)
    assert editor.cancel_btn.isVisible()
    editor.cancel_btn.click()
    until(app, lambda: editor.thread is None)
    assert panel.get_current_mesh() is mesh and panel.preview.index == 19
    assert panel.selection is mask and not editor.isWindowModified()
    errors.assert_not_called()
    panel.set_image(editor.current_image)
    assert panel.get_current_mesh() is None and panel.preview.current_frame is None
    assert (
        not panel.export_rotation_btn.isEnabled()
        and not panel.save_frame_btn.isEnabled()
    )


def test_static_preview_can_export_animation_without_rendering_a_sequence(
    camera, editor, app, tmp_path, monkeypatch
):
    editor.model_manager.register_model("agi_camera", lambda: camera)
    panel = editor.agi_panel
    render = Mock(wraps=camera.renderer.render_rotation_frames)
    monkeypatch.setattr(camera.renderer, "render_rotation_frames", render)
    monkeypatch.setattr(QMessageBox, "warning", Mock())
    panel.resolution_combo.setCurrentText("128")
    panel.generate_btn.click()
    until(app, lambda: editor.thread is None)
    assert panel.save_frame_btn.isEnabled() and not panel.export_video_btn.isEnabled()
    path = tmp_path / "静态转旋转.gltf"
    monkeypatch.setattr(
        QFileDialog, "getSaveFileName", lambda *_: (str(path), "glTF (*.gltf)")
    )
    panel.export_rotation_btn.trigger()
    until(app, lambda: editor.thread is None)
    assert len(_gltf(path)[0]["animations"]) == 1
    render.assert_called_once()
    assert render.call_args.args[1] == 1


def test_multiview_respects_settings_and_only_renders_once(camera, monkeypatch):
    from src.ai import agi_camera

    monkeypatch.setattr(
        agi_camera, "imread_safe", lambda _: np.full((20, 32, 3), 70, np.uint8)
    )
    render = Mock(wraps=camera.renderer.render_rotation_frames)
    monkeypatch.setattr(camera.renderer, "render_rotation_frames", render)
    frames = camera.generate_multiview_animation(
        ["a", "b"], num_frames=3, rotation_axis="x"
    )
    assert len(frames) == 3 and render.call_count == 1
    assert render.call_args.args[1:] == (3, "x")
    with pytest.raises(InterruptedError):
        camera.generate_multiview_3d(["a", "b"], cancelled=lambda: True)
