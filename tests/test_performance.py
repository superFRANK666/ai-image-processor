import hashlib
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from src.ai import ColorGradingEngine, ColorGradingParams
from src.core.runtime import torch_device
from src.utils.model_download import download


@pytest.mark.parametrize("shape", [(261, 191), (1, 800), (800, 1)])
@pytest.mark.parametrize("dehaze", [0, 30])
def test_tiling_has_no_seams(shape, dehaze):
    image = np.random.default_rng(444).integers(0, 256, (*shape, 3), dtype=np.uint8)
    params = ColorGradingParams(
        contrast=1.2,
        exposure=0.2,
        temperature=-15,
        saturation=1.2,
        clarity=40,
        dehaze=dehaze,
        vignette=79,
    )
    engine = ColorGradingEngine()
    engine.tile_pixels = image.size
    expected = engine.apply_grading(image, params)
    engine.tile_pixels = shape[1] * 47
    result = engine.apply_grading(image, params)
    np.testing.assert_array_equal(result, expected)


def test_device_selection(monkeypatch):
    monkeypatch.delenv("AIP_DEVICE", raising=False)
    torch = SimpleNamespace(cuda=Mock(), backends=SimpleNamespace(mps=Mock()))
    torch.cuda.is_available.return_value = False
    torch.backends.mps.is_available.return_value = True
    assert torch_device(torch) == "mps"
    assert torch_device(torch, False) == "cpu"
    torch.cuda.is_available.return_value = True
    assert torch_device(torch) == "cuda"
    monkeypatch.setenv("AIP_DEVICE", "cpu")
    assert torch_device(torch) == "cpu"


def test_onnx_nchw(monkeypatch, tmp_path):
    from src.ai import agi_camera

    session = Mock()
    session.get_inputs.return_value = [
        SimpleNamespace(name="input", shape=[1, 3, 24, 40])
    ]
    session.get_outputs.return_value = [SimpleNamespace(name="output")]
    session.get_providers.return_value = ["CPUExecutionProvider"]
    session.run.return_value = [np.ones((1, 1, 24, 40), np.float32)]
    runtime = Mock()
    runtime.InferenceSession.return_value = session
    monkeypatch.setattr(agi_camera, "ort", runtime)
    path = tmp_path / "depth.onnx"
    path.touch()
    estimator = agi_camera.DepthEstimator(path, use_gpu=False)
    out = estimator.estimate_depth(np.zeros((5, 10, 3), np.uint8))
    tensor = session.run.call_args.args[1]["input"]
    assert tensor.shape == (1, 3, 24, 40)
    assert tensor.dtype == np.float32 and tensor.flags.c_contiguous
    assert out.shape == (5, 10) and np.isfinite(out).all()


@pytest.fixture
def unreliable_server():
    payload = bytes(range(256)) * 1024
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            header = self.headers.get("Range")
            first, last = (header or "bytes=0-")[6:].split("-")
            start = int(first)
            stop = int(last) + 1 if last else len(payload)
            requests.append(start)
            if self.path == "/resume" and len(requests) == 1:
                self.send_error(503)
                return
            if self.path == "/reject" and header:
                self.send_error(416)
                return
            if self.path in ("/ignore", "/ignore-short"):
                start = 0
                stop = len(payload)
                header = None
            self.send_response(206 if header else 200)
            if header:
                announced = start + 1 if self.path == "/wrong-offset" else start
                self.send_header(
                    "Content-Range", f"bytes {announced}-{stop - 1}/{len(payload)}"
                )
            self.send_header("Content-Length", str(stop - start))
            self.end_headers()
            if self.path == "/ignore-short":
                self.wfile.write(payload[:128])
            elif self.path == "/resume" and len(requests) == 2:
                self.wfile.write(payload[:131072])
            else:
                self.wfile.write(payload[start:stop])

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, args=(0.02,), daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}", payload, requests
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


@pytest.mark.parametrize("endpoint", ["resume", "ignore", "corrupt"])
def test_weak_network(unreliable_server, tmp_path, endpoint):
    host, payload, requests = unreliable_server
    path = tmp_path / "model.pt"
    path.write_bytes(b"previous version")
    part = tmp_path / "model.pt.part"
    digest = hashlib.sha256(payload).hexdigest()
    if endpoint == "corrupt":
        with pytest.raises(ConnectionError):
            download(
                host + "/corrupt", path, len(payload), "0" * 64, attempts=2, delay=0
            )
        assert len(requests) == 2 and not part.exists()
        assert path.read_bytes() == b"previous version"
        return
    if endpoint == "ignore":
        part.write_bytes(payload[:55])
    download(host + "/" + endpoint, path, len(payload), digest, delay=0)
    assert path.read_bytes() == payload and not part.exists()
    download(host + "/" + endpoint, path, len(payload), digest, delay=0)
    assert requests == ([0, 0, 131072] if endpoint == "resume" else [55])


def test_concurrent_model_installers_share_one_transfer(unreliable_server, tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    host, payload, requests = unreliable_server
    path = tmp_path / "model.pt"
    digest = hashlib.sha256(payload).hexdigest()

    def install(_):
        download(host + "/resume", path, len(payload), digest, delay=0)
        return path.read_bytes()

    with ThreadPoolExecutor(max_workers=8) as pool:
        assert list(pool.map(install, range(8))) == [payload] * 8
    assert requests == [0, 0, 131072]
    assert not (tmp_path / "model.pt.part").exists()


def test_bounded_ranges_resume_previous_installer_cache(
    unreliable_server, tmp_path, monkeypatch
):
    host, payload, requests = unreliable_server
    monkeypatch.setattr("src.utils.model_download.RANGE_SIZE", 32768)
    digest = hashlib.sha256(payload).hexdigest()
    part = tmp_path / f"cache.{digest}.incomplete"
    part.write_bytes(payload[:531])
    path = tmp_path / "model.safetensors"
    download(host + "/ok", path, len(payload), digest, cache=tmp_path, attempts=1)
    assert path.read_bytes() == payload
    assert part.read_bytes() == payload[:531]
    assert requests == list(range(531, len(payload), 32768))


def test_incorrect_range_does_not_erase_partial_bytes(unreliable_server, tmp_path):
    host, payload, requests = unreliable_server
    part = tmp_path / "model.pt.part"
    part.write_bytes(payload[:789])
    path = tmp_path / "model.pt"
    with pytest.raises(ConnectionError, match="范围"):
        download(
            host + "/wrong-offset",
            path,
            len(payload),
            hashlib.sha256(payload).hexdigest(),
            attempts=2,
            delay=0,
        )
    assert not path.exists() and part.read_bytes() == payload[:789]
    assert requests == [789, 789]


def test_range_refused_or_ignored_then_disconnected(unreliable_server, tmp_path):
    host, payload, requests = unreliable_server
    path = tmp_path / "weights"
    part = tmp_path / "weights.part"
    part.write_bytes(payload[:1200])
    args = path, len(payload), hashlib.sha256(payload).hexdigest()
    with pytest.raises(ConnectionError):
        download(host + "/ignore-short", *args, attempts=1, delay=0)
    assert part.read_bytes() == payload[:1200]
    progress = Mock()
    download(host + "/reject", *args, attempts=2, delay=0, progress=progress)
    assert path.read_bytes() == payload and not part.exists()
    assert requests == [1200, 1200, 0]
    assert progress.call_args.args[1] > 1200


def test_reduced_features_keep_original_geometry(monkeypatch):
    from src.ai import image_retrieval

    monkeypatch.setenv("AIP_LOW_MEMORY", "1")
    monkeypatch.setattr(image_retrieval, "load_encoder", None)
    extractor = image_retrieval.ImageFeatureExtractor()
    image = np.full((400, 2400, 3), 30, np.uint8)
    sizes = []

    def encode(frame):
        sizes.append(frame.shape)
        return np.ones(512)

    monkeypatch.setattr(extractor, "_extract_semantic_embedding", encode)
    features = extractor.extract_features(image)
    assert sizes == [(128, 768, 3)]
    assert features.metadata["width"] == 2400 and features.metadata["height"] == 400


def test_accelerator_failure_retries_cpu_once(monkeypatch, tmp_path):
    from src.ai import agi_camera

    estimator = agi_camera.DepthEstimator(tmp_path)
    estimator.device = "mps"
    estimator.depth_model = Mock()
    result = np.ones((4, 4), np.float32)
    infer = Mock(side_effect=[RuntimeError("out of memory"), result])
    monkeypatch.setattr(estimator, "_depth_anything_inference", infer)
    assert estimator.estimate_depth(np.zeros((4, 4, 3), np.uint8)) is result
    assert estimator.device == "cpu" and infer.call_count == 2
    estimator.depth_model.to.assert_called_once_with("cpu")


def test_multiview_streams_valid_sources_once(monkeypatch):
    from src.ai import agi_camera

    camera = agi_camera.AGICamera(use_gpu=False)
    estimator = Mock()
    estimator.estimate_depth.return_value = np.ones((40, 50), dtype=np.float32)
    camera.generator = object.__new__(agi_camera.Image3DGenerator)
    camera.generator.depth_estimator = estimator
    camera.renderer.render_rotation_frames = Mock(return_value=[])
    sources = {
        "a": np.zeros((40, 50, 3), np.uint8),
        "b": np.full((40, 50, 3), 240, np.uint8),
    }
    monkeypatch.setattr(agi_camera, "imread_safe", sources.get)
    mesh, _ = camera.generate_multiview_3d(["a", "b"], mesh_resolution=32)
    assert estimator.estimate_depth.call_count == 2
    assert np.all((mesh.colors > 0) & (mesh.colors < 1))
    assert np.isfinite(mesh.normals).all()
    with pytest.raises(ValueError):
        camera.generate_multiview_3d(["a", "missing"])


def test_mask_box_includes_last_pixel():
    from src.ai.agi_camera import ObjectSegmenter

    mask = np.zeros((42, 58), dtype=np.uint8)
    mask[-1, -1] = 255
    bbox = object.__new__(ObjectSegmenter).get_object_bbox(mask)
    assert bbox == (57, 41, 58, 42)
