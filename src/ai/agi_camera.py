"""
AGI相机 - 3D演示动画生成模块
基于AI的单图转3D功能,支持360°旋转查看
"""
import numpy as np
from typing import Optional, Tuple, List
from pathlib import Path
from dataclasses import dataclass
import cv2
import math
import logging
from functools import cached_property
from importlib import import_module
from ..core.config import MODELS_DIR
from ..core.runtime import limited_image, low_memory, models_enabled, torch_device

logger = logging.getLogger(__name__)

# 导入中文路径安全的图像IO函数 (使用相对导入)
from ..utils.image_io import imread as imread_safe
from ..utils.pixels import blend_pixels, flatten_pixels

ort = None
if models_enabled():
    try:
        import onnxruntime as ort
    except (ImportError, OSError):
        pass

torch = None
HAS_TRANSFORMERS = False
HAS_MOBILE_SAM = False
if models_enabled():
    try:
        import torch
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation
        HAS_TRANSFORMERS = True
    except (ImportError, OSError, RuntimeError):
        pass
    try:
        from ..mobile_sam import sam_model_registry, SamPredictor
        HAS_MOBILE_SAM = True
    except (ImportError, OSError, RuntimeError):
        pass

# 导入几何工具类 (使用相对导入)
from ..utils.geometry_utils import GeometryUtils


def _geometry_library(name):
    # Import only for an actual render/export. Some Open3D installations
    # pull in machine-learning runtimes when imported.
    try:
        return import_module(name)
    except (ImportError, OSError, RuntimeError) as exc:
        logger.debug("无法使用 %s: %s", name, exc)
        return None


@dataclass
class Mesh3D:
    """3D网格数据"""
    vertices: np.ndarray      # 顶点坐标 (N, 3)
    faces: np.ndarray         # 面索引 (M, 3)
    normals: np.ndarray       # 法线 (N, 3)
    colors: np.ndarray        # 顶点颜色 (N, 3)
    uvs: Optional[np.ndarray] = None  # UV坐标 (N, 2)
    texture: Optional[np.ndarray] = None  # 纹理图像


class ObjectSegmenter:
    """
    物体分割器
    支持 MobileSAM、SAM 2 和传统图像分割
    支持点击选择物体

    性能优化:
    - 图像缓存: 避免重复预处理
    - 智能缩放: 大图自动缩放提速
    - 多掩码输出: 选择最佳分割结果
    """

    def __init__(self, use_gpu: bool = True, max_size: int = 1024, *, backend="mobile-sam"):
        """
        初始化分割器

        Args:
            use_gpu: 是否使用GPU
            max_size: 最大图像尺寸(像素),超过会自动缩放以提速
            backend: mobile-sam、sam2 或 grabcut
        """
        if backend not in ("mobile-sam", "sam2", "grabcut"):
            raise ValueError("不支持的分割方式")
        self.backend = backend
        self._model_label = "SAM 2" if backend == "sam2" else "MobileSAM"
        self.use_gpu = use_gpu
        self.device = torch_device(torch, use_gpu and backend != "grabcut")
        self.predictor = None
        self.last_backend = "traditional"
        self._candidates = ()
        self.current_image = None
        self.max_size = max_size

        # 缓存机制: 避免重复预处理同一张图像
        self._cached_image_hash = None
        self._image_scale = 1.0  # 记录缩放比例
        self._original_size = None  # 原始图像尺寸

        if models_enabled() and backend != "grabcut":
            self._load_model()

    def _load_model(self):
        """Load exactly one predictor. The optional SAM 2 backend is opt-in."""
        if self.backend == "sam2":
            from .sam2_predictor import Sam2Predictor

            self.predictor = Sam2Predictor(MODELS_DIR / "sam2-hiera-tiny")
            try:
                self.predictor.model.to(self.device)
            except (RuntimeError, NotImplementedError):
                if self.device == "cpu":
                    raise
                self._move_to_cpu()
            return
        if not HAS_MOBILE_SAM:
            return

        model_path = MODELS_DIR / "mobile-sam" / "mobile_sam.pt"
        if model_path.exists():
            try:
                # Only deserialize the pinned checkpoint in standalone installations.
                if (Path(__file__).resolve().parents[2] / "launch.py").is_file():
                    from ..utils.model_download import FILES, matches
                    if not matches(model_path, *FILES["mobile-sam"][1]["mobile_sam.pt"]):
                        raise ValueError("MobileSAM 权重校验失败，请重新安装标准模型")
                print(f"加载MobileSAM模型: {model_path}")
                sam = sam_model_registry["vit_t"](checkpoint=str(model_path))
                try:
                    sam.to(device=self.device)
                except RuntimeError:
                    if self.device == "cpu":
                        raise
                    self.device = "cpu"
                    sam.to(device="cpu")
                sam.eval()
                self.predictor = SamPredictor(sam)
                print(f"MobileSAM加载成功 (设备: {self.device})")
            except Exception as e:
                print(f"加载MobileSAM失败: {e}")
        else:
            print("提示: 未找到MobileSAM模型")
            print("  如需安装 MobileSAM，请运行 python -m src.models --only mobile-sam")

    def _move_to_cpu(self):
        logger.warning("%s 在 %s 上推理失败，改用 CPU 重试", self._model_label, self.device)
        self._cached_image_hash = None
        self.predictor.reset_image()
        self.predictor.model.to("cpu")
        self.device = "cpu"

    def release_image(self):
        self.clear_candidates()
        self.current_image = None
        self._original_size = None
        self._cached_image_hash = None
        if self.predictor is not None:
            self.predictor.reset_image()

    def set_image(self, image: np.ndarray):
        """
        设置要分割的图像（带智能缓存和缩放）

        Args:
            image: 输入图像 (BGR格式)
        """
        self.clear_candidates()
        if self.predictor is None:
            self.current_image = image
            self._original_size = image.shape[:2]
            return

        # 计算图像哈希，避免重复处理同一图像
        import hashlib
        image_hash = (image.shape, hashlib.md5(np.ascontiguousarray(image)).digest())

        # 如果是同一张图像，跳过预处理
        if image_hash == self._cached_image_hash:
            self.current_image = image
            return

        self.current_image = image
        self._cached_image_hash = None
        self._original_size = image.shape[:2]  # (H, W)

        # 智能缩放: 大图自动缩小提速
        h, w = image.shape[:2]
        max_dim = max(h, w)

        if max_dim > self.max_size:
            self._image_scale = self.max_size / max_dim
            new_h = max(1, int(h * self._image_scale))
            new_w = max(1, int(w * self._image_scale))
            resized_image = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
            print(f"[性能优化] 图像从 {w}x{h} 缩放到 {new_w}x{new_h} (加速 {max_dim/self.max_size:.1f}x)")
        else:
            resized_image = image
            self._image_scale = 1.0

        # 转换为RGB并设置到predictor
        rgb_image = cv2.cvtColor(resized_image, cv2.COLOR_BGR2RGB)
        try:
            self.predictor.set_image(rgb_image)
        except (RuntimeError, NotImplementedError):
            if self.device == "cpu":
                raise
            self._move_to_cpu()
            self.predictor.set_image(rgb_image)
        self._cached_image_hash = image_hash

    def _prompt(self, **inputs):
        def predict():
            masks, scores, _ = self.predictor.predict(**inputs, multimask_output=True)
            if not len(scores) or not np.isfinite(scores).all() or len(masks) != len(scores):
                raise RuntimeError("分割模型返回了无效评分")
            # Keep only distinct, nonempty candidates at the bounded working
            # resolution. Expanding three masks on a 96 MP photo would cost
            # almost 275 MiB. Expand just the one the user wants to see.
            candidates = []
            for index in np.argsort(-np.asarray(scores), kind="stable"):
                mask = np.asarray(masks[index], dtype=bool)
                if mask.any() and not any(np.array_equal(mask, m) for m in candidates):
                    candidates.append(mask)
            if not candidates:
                raise RuntimeError("未找到主体，请在主体周围重新框选")
            self._candidates = tuple(candidates)
            return self.candidate(0)

        try:
            return predict()
        except (RuntimeError, NotImplementedError):
            if self.device == "cpu":
                raise
            # Embeddings belong to the previous device, so regenerate once.
            self._move_to_cpu()
            self.set_image(self.current_image)
            return predict()

    @property
    def candidate_count(self):
        return len(self._candidates)

    def clear_candidates(self):
        self._candidates = ()

    def candidate(self, index):
        if not 0 <= index < self.candidate_count:
            raise ValueError("候选轮廓已失效，请重新选择主体")
        return self._full_mask(self._candidates[index])

    def _full_mask(self, mask):
        # Convert before multiplying. bool * 255 otherwise promotes to a full
        # int64 image, which is expensive for high-resolution selections.
        pixels = (mask != 0).astype(np.uint8) * np.uint8(255)
        h, w = self._original_size
        if pixels.shape != (h, w):
            pixels = cv2.resize(pixels, (w, h), interpolation=cv2.INTER_LINEAR)
            cv2.threshold(pixels, 127, 255, cv2.THRESH_BINARY, dst=pixels)
        self.last_backend = self._model_label
        return pixels

    def segment_at_point(self, x: int, y: int) -> Optional[np.ndarray]:
        """
        在指定点分割物体（带性能优化）

        Args:
            x: 点击的x坐标(原始图像坐标)
            y: 点击的y坐标(原始图像坐标)

        Returns:
            分割掩码 (H, W), 值为0或255, 或None如果失败
        """
        self.clear_candidates()
        self.last_backend = "traditional"
        if self.predictor is None:
            return self._segment_traditional(x, y)

        if self.current_image is None:
            return None

        try:
            # 坐标缩放: 将原始坐标转换到缩放后的图像坐标
            scaled_x = int(x * self._image_scale)
            scaled_y = int(y * self._image_scale)

            # 使用点击点作为输入提示
            input_point = np.array([[scaled_x, scaled_y]])
            input_label = np.array([1])  # 1表示前景点

            return self._prompt(point_coords=input_point, point_labels=input_label)

        except Exception as e:
            if self.backend == "sam2":
                raise
            print(f"分割失败: {e}")
            return self._segment_traditional(x, y)

    def segment_with_box(self, x1: int, y1: int, x2: int, y2: int) -> Optional[np.ndarray]:
        """
        使用框选区域分割物体（带性能优化）

        Args:
            x1, y1: 框的左上角(原始图像坐标)
            x2, y2: 框的右下角(原始图像坐标)

        Returns:
            分割掩码
        """
        self.clear_candidates()
        self.last_backend = "traditional"
        if self.predictor is None:
            # 当SAM模型不可用时，使用传统方法（GrabCut）作为回退
            return self._segment_traditional_box(x1, y1, x2, y2)

        if self.current_image is None:
            return None

        try:
            # 坐标缩放: 将原始坐标转换到缩放后的图像坐标
            scaled_box = np.array([
                int(x1 * self._image_scale),
                int(y1 * self._image_scale),
                int(x2 * self._image_scale),
                int(y2 * self._image_scale)
            ])

            return self._prompt(box=scaled_box)

        except Exception as e:
            if self.backend == "sam2":
                raise
            print(f"框选分割失败: {e}")
            # 失败时也尝试回退到传统方法
            return self._segment_traditional_box(x1, y1, x2, y2)

    def segment_with_path(self, path_points: list) -> Optional[np.ndarray]:
        """
        使用划线路径分割物体

        Args:
            path_points: 路径点列表 [(x1, y1), (x2, y2), ...] (原始图像坐标)

        Returns:
            分割掩码，或None如果失败
        """
        self.clear_candidates()
        self.last_backend = "traditional"
        if self.current_image is None or len(path_points) < 3:
            return None

        # 如果SAM可用，使用路径内的点作为提示
        if self.predictor is not None:
            return self._segment_path_with_sam(path_points)
        else:
            # 使用传统方法
            return self._segment_path_traditional(path_points)

    def _segment_path_with_sam(self, path_points: list) -> Optional[np.ndarray]:
        """
        使用SAM模型和路径分割物体

        在路径内部采样多个前景点，并将结果裁剪到用户划定的区域。
        """
        try:
            # 创建路径掩码
            h, w = self.current_image.shape[:2]
            path_mask = np.zeros((h, w), dtype=np.uint8)

            # 将路径点转换为numpy数组并绘制多边形
            pts = np.array(path_points, dtype=np.int32)
            cv2.fillPoly(path_mask, [pts], 255)

            # Border points often hit the background, even when the object is
            # fully enclosed. Sample the interior of a bounded distance map.
            small = limited_image(path_mask, 1024)
            padded = cv2.copyMakeBorder(small, 1, 1, 1, 1, cv2.BORDER_CONSTANT)
            distance = cv2.distanceTransform(padded, cv2.DIST_L2, 3)[1:-1, 1:-1]
            interior = (distance > distance.max() * 0.5).astype(np.uint8)
            coords = cv2.findNonZero(interior)
            if coords is None:
                return path_mask
            selected = np.linspace(0, len(coords) - 1, min(5, len(coords)), dtype=int)
            # OpenCV returns either (N, 1, 2) or (N, 2) depending on version.
            positive_points = coords.reshape(-1, 2)[selected] * [
                w / small.shape[1], h / small.shape[0]
            ]

            # 坐标缩放
            scaled_positive = (positive_points * self._image_scale).astype(np.int32)

            # 使用正样本点进行分割
            input_labels = np.ones(len(scaled_positive), dtype=np.int32)

            mask = self._prompt(point_coords=scaled_positive, point_labels=input_labels)
            # Path prompts must stay clipped to the original freehand shape.
            self.clear_candidates()
            return cv2.bitwise_and(mask, path_mask)

        except Exception as e:
            if self.backend == "sam2":
                raise
            print(f"SAM路径分割失败: {e}")
            return self._segment_path_traditional(path_points)

    def _segment_path_traditional(self, path_points: list) -> Optional[np.ndarray]:
        """
        使用传统方法（基于路径的掩码）分割物体

        直接将路径内部作为掩码，不使用AI模型
        """
        if self.current_image is None:
            return None

        h, w = self.current_image.shape[:2]
        mask = np.zeros((h, w), dtype=np.uint8)

        # 将路径点转换为numpy数组
        pts = np.array(path_points, dtype=np.int32)

        # 填充多边形
        cv2.fillPoly(mask, [pts], 255)

        return mask


    def _segment_traditional(self, x: int, y: int) -> Optional[np.ndarray]:
        """
        传统方法分割（当SAM不可用时的回退方案）
        使用GrabCut算法
        """
        if self.current_image is None:
            return None

        h, w = self.current_image.shape[:2]

        # 使用点击点周围的区域作为前景提示
        radius = max(1, min(w, h) // 4)
        return self._segment_traditional_box(x - radius, y - radius, x + radius, y + radius)

    def _segment_traditional_box(self, x1: int, y1: int, x2: int, y2: int) -> Optional[np.ndarray]:
        """Bound GrabCut's graph on CPU-only installations, then restore original geometry."""
        if self.current_image is None:
            return None
        h, w = self.current_image.shape[:2]
        image = limited_image(self.current_image, 640 if low_memory() else 1024)
        sh, sw = image.shape[:2]
        x1, x2 = sorted((max(0, min(w, x1)), max(0, min(w, x2))))
        y1, y2 = sorted((max(0, min(h, y1)), max(0, min(h, y2))))
        left, top = int(x1 * sw / w), int(y1 * sh / h)
        right, bottom = math.ceil(x2 * sw / w), math.ceil(y2 * sh / h)
        if (right - left) * (bottom - top) == sw * sh:
            left, top, right, bottom = 1, 1, sw - 1, sh - 1
        if (right - left) < 2 or (bottom - top) < 2:
            return None
        rect = (left, top, right - left, bottom - top)
        mask = np.zeros((sh, sw), dtype=np.uint8)
        try:
            cv2.grabCut(image, mask, rect, None, None, 5, cv2.GC_INIT_WITH_RECT)
        except cv2.error:
            logger.warning("GrabCut 分割失败", exc_info=True)
            return None
        mask = (mask & 1) * np.uint8(255)
        if (sh, sw) != (h, w):
            mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
        return mask

    @staticmethod
    def extract_object(image: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """
        根据掩码提取物体

        Args:
            image: 原始图像
            mask: 分割掩码

        Returns:
            提取的物体图像（带透明通道）
        """
        # 创建RGBA图像
        rgba = cv2.cvtColor(image, cv2.COLOR_BGR2BGRA)
        rgba[:, :, 3] = mask

        return rgba

    @staticmethod
    def get_object_bbox(mask: np.ndarray) -> Tuple[int, int, int, int]:
        """
        获取物体的边界框

        Args:
            mask: 分割掩码

        Returns:
            (x1, y1, x2, y2) 边界框坐标
        """
        # Slice endpoints are exclusive. Avoid two full int64 coordinate arrays.
        x, y, width, height = cv2.boundingRect(mask)
        if not width:
            return (0, 0, mask.shape[1], mask.shape[0])
        return x, y, x + width, y + height

    def is_available(self) -> bool:
        """检查分割器是否可用"""
        return self.predictor is not None


class DepthEstimator:
    """
    深度估计器
    使用AI模型从单张图片估计深度图
    支持 Depth Anything 模型
    """

    def __init__(self, model_path: Optional[Path] = None, use_gpu: bool = True):
        """
        初始化深度估计器

        Args:
            model_path: 模型路径 (本地目录或ONNX文件)
            use_gpu: 是否使用GPU
        """
        self.model_path = model_path
        self.use_gpu = use_gpu
        self.session = None  # ONNX session
        self.depth_model = None  # Transformers model
        self.image_processor = None
        self.device = torch_device(torch, use_gpu)
        self.backend = "traditional"
        self.input_size = (518, 518)  # Depth Anything default

        self._load_model()

    def _load_model(self):
        """加载深度估计模型"""
        if not models_enabled():
            return
        path = Path(self.model_path) if self.model_path else MODELS_DIR / "depth-anything-small"
        if path.is_file() and ort is not None:
            try:
                providers = ["CPUExecutionProvider"]
                if self.use_gpu and self.device == "cuda" and "CUDAExecutionProvider" in ort.get_available_providers():
                    providers.insert(0, "CUDAExecutionProvider")
                session = ort.InferenceSession(str(path), providers=providers)
                shape = session.get_inputs()[0].shape
                if len(shape) != 4:
                    raise ValueError("需要 NCHW 格式的深度模型")
                self.input_size = tuple(n if isinstance(n, int) and n > 0 else 518 for n in shape[3:1:-1])
                self.session = session
                self.backend = "onnx"
                self.device = "cuda" if session.get_providers()[0] == "CUDAExecutionProvider" else "cpu"
                return
            except Exception:
                logger.warning("ONNX 深度模型加载失败", exc_info=True)

        if HAS_TRANSFORMERS and (path / "model.safetensors").is_file():
            try:
                processor = AutoImageProcessor.from_pretrained(str(path), local_files_only=True, use_fast=False)
                model = AutoModelForDepthEstimation.from_pretrained(str(path), local_files_only=True)
                try:
                    model.to(self.device)
                except RuntimeError:
                    if self.device == "cpu":
                        raise
                    self.device = "cpu"
                    model.to("cpu")
                self.depth_model = model.eval()
                self.image_processor = processor
                self.backend = "depth-anything"
                return
            except Exception:
                logger.warning("Depth Anything 加载失败", exc_info=True)
        self.device = "cpu"

    def estimate_depth(self, image: np.ndarray) -> np.ndarray:
        """
        估计图像深度

        Args:
            image: 输入图像 (BGR格式)

        Returns:
            深度图 (H, W), 值范围 [0, 1]
        """
        if self.depth_model is not None:
            try:
                result = self._depth_anything_inference(image)
                if not np.isfinite(result).all():
                    raise RuntimeError("深度模型输出非有限值")
                return result
            except RuntimeError:
                if self.device == "cpu":
                    raise
                logger.warning("深度推理失败，改用 CPU 重试", exc_info=True)
                self.depth_model.to("cpu")
                self.device = "cpu"
            result = self._depth_anything_inference(image)
            if not np.isfinite(result).all():
                raise RuntimeError("CPU 深度模型输出非有限值")
            return result
        if self.session is not None:
            return self._onnx_inference(image)
        return self._estimate_depth_traditional(image)

    def _depth_anything_inference(self, image: np.ndarray) -> np.ndarray:
        """使用 Depth Anything 模型推理深度"""
        h, w = image.shape[:2]

        # Bound both axes, including panoramas. The model uses 14-pixel patches.
        longest = 336 if low_memory() else 518
        scale = longest / max(h, w)
        size = {key: max(14, round(n * scale / 14) * 14)
                for key, n in (("height", h), ("width", w))}
        rgb = cv2.cvtColor(limited_image(image, longest * 2), cv2.COLOR_BGR2RGB)
        inputs = self.image_processor(images=rgb, return_tensors="pt", size=size,
                                      keep_aspect_ratio=False)
        with torch.inference_mode():
            prediction = self.depth_model(**{k: v.to(self.device) for k, v in inputs.items()})
            depth = prediction.predicted_depth[0].float().cpu().numpy()
        return self._resize_depth(depth, w, h)

    @staticmethod
    def _resize_depth(depth, w, h):
        depth = cv2.resize(depth, (w, h), interpolation=cv2.INTER_CUBIC).astype(np.float32, copy=False)
        depth -= depth.min()
        depth /= max(float(depth.max()), 1e-6)
        return depth

    def _onnx_inference(self, image: np.ndarray) -> np.ndarray:
        """使用ONNX模型推理深度"""
        h, w = image.shape[:2]

        # 预处理
        img = cv2.cvtColor(cv2.resize(image, self.input_size), cv2.COLOR_BGR2RGB)
        img = img.astype(np.float32) / 255.0
        img -= np.array([0.485, 0.456, 0.406], dtype=np.float32)
        img /= np.array([0.229, 0.224, 0.225], dtype=np.float32)
        tensor = np.ascontiguousarray(img.transpose(2, 0, 1)[None])
        depth = self.session.run([self.session.get_outputs()[0].name],
                                 {self.session.get_inputs()[0].name: tensor})[0]
        if depth.ndim < 2 or np.prod(depth.shape[:-2]) != 1 or not np.isfinite(depth).all():
            raise ValueError("ONNX 深度模型输出无效")
        return self._resize_depth(depth.reshape(depth.shape[-2:]), w, h)

    def _estimate_depth_traditional(self, image: np.ndarray) -> np.ndarray:
        """
        传统方法估计深度 (基于图像特征的启发式方法)
        作为没有AI模型时的回退方案
        改进版本：使用边缘检测和多种线索更准确估计深度
        """
        h, w = image.shape[:2]
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)

        # 1. 基于边缘的深度估计 (边缘通常是物体前沿)
        edges = cv2.Canny(gray.astype(np.uint8), 50, 150)
        # 距离边缘越近，深度越浅（越靠前）
        edge_distance = (cv2.distanceTransform(255 - edges, cv2.DIST_L2, 5)
                         if edges.any() else np.zeros_like(gray))
        edge_distance = cv2.GaussianBlur(edge_distance, (21, 21), 0)
        edge_depth = edge_distance / (edge_distance.max() + 1e-6)

        # 2. 基于清晰度/纹理的深度估计 (假设近处物体更清晰)
        laplacian = cv2.Laplacian(gray, cv2.CV_32F)
        sharpness = np.abs(laplacian)
        sharpness = cv2.GaussianBlur(sharpness, (31, 31), 0)
        # 高清晰度 = 低深度（近）
        sharpness_depth = 1.0 - (sharpness / (sharpness.max() + 1e-6))

        # 3. 基于位置的深度先验 (假设下方物体较近)
        # 使用非线性映射模拟透视效果
        y_coords = np.linspace(0, 1, h).reshape(-1, 1)
        position_depth = np.power(np.tile(y_coords, (1, w)), 1.5)

        # 4. 基于饱和度和亮度的深度
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        saturation = hsv[:, :, 1].astype(np.float32) / 255.0
        value = hsv[:, :, 2].astype(np.float32) / 255.0
        # 远处物体通常更灰暗（低饱和度、低对比度）
        sv_depth = 1 - (saturation * 0.5 + (1 - value) * 0.5)

        # 5. 基于颜色的大气透视 (远处物体偏蓝)
        b, g, r = cv2.split(image)
        blue_ratio = b.astype(np.float32) / (r.astype(np.float32) + g.astype(np.float32) + 1)
        blue_ratio = cv2.GaussianBlur(blue_ratio, (15, 15), 0)
        atmospheric_depth = blue_ratio / (blue_ratio.max() + 1e-6)

        # 组合多种深度线索（调整权重以获得更好效果）
        depth = (
            0.15 * edge_depth +
            0.25 * sharpness_depth +
            0.25 * position_depth +
            0.20 * sv_depth +
            0.15 * atmospheric_depth
        )

        # 平滑处理
        depth = cv2.GaussianBlur(depth, (11, 11), 0)

        # 增强深度对比度
        depth = np.clip(depth, np.percentile(depth, 5), np.percentile(depth, 95))

        # 归一化到 [0, 1]
        depth = (depth - depth.min()) / (depth.max() - depth.min() + 1e-6)

        return depth.astype(np.float32)


class Image3DGenerator:
    """
    图像转3D生成器
    将2D图像转换为3D模型
    """

    def __init__(self, depth_model_path: Optional[Path] = None, use_gpu: bool = True):
        """
        初始化3D生成器

        Args:
            depth_model_path: 深度估计模型路径
            use_gpu: 是否使用GPU
        """
        self.depth_estimator = DepthEstimator(depth_model_path, use_gpu)
        self.use_gpu = use_gpu

    def generate_3d_mesh(self, image: np.ndarray, depth_scale: float = 0.5,
                         mesh_resolution: int = 256, *, mask=None) -> Mesh3D:
        """
        从图像生成3D网格

        Args:
            image: 输入图像
            depth_scale: 深度缩放因子
            mesh_resolution: 网格分辨率

        Returns:
            Mesh3D: 生成的3D网格
        """
        if mask is not None and (mask.shape != image.shape[:2] or mask.dtype != np.uint8):
            raise ValueError("选区与图像不匹配")
        image = limited_image(image, 768 if low_memory() else 1536)
        depth = self.depth_estimator.estimate_depth(image)

        # 调整尺寸
        h, w = image.shape[:2]
        scale = mesh_resolution / max(h, w)
        new_h, new_w = max(2, int(h * scale)), max(2, int(w * scale))

        image_resized = cv2.resize(image, (new_w, new_h))
        depth_resized = cv2.resize(depth, (new_w, new_h))
        if mask is not None:
            # Align mask samples to the same pixel centers as depth and colour.
            alpha = cv2.resize(mask, (new_w, new_h), interpolation=cv2.INTER_NEAREST_EXACT)
            depth_resized = self._stabilize_outline(depth_resized, alpha)

        # 生成顶点
        vertices, colors = self._create_vertices(image_resized, depth_resized, depth_scale)

        # 生成面
        faces = self._create_faces(new_h, new_w)

        uvs = self._create_uvs(new_h, new_w)
        if mask is not None:
            # Drop triangles outside the selection, including holes. Compact
            # indices so exported files contain no unused background vertices.
            faces = faces[np.all(alpha.ravel()[faces] > 0, axis=1)]
            if not len(faces):
                raise ValueError("选区过细，请增大网格分辨率或扩展选区")
            used = np.zeros(len(vertices), dtype=bool)
            used[faces] = True
            faces = (np.cumsum(used, dtype=np.int32) - 1)[faces]
            vertices, colors, uvs = vertices[used], colors[used], uvs[used]
            vertices -= (vertices.max(axis=0) + vertices.min(axis=0)) * 0.5
        normals = self._compute_normals(vertices, faces)

        return Mesh3D(
            vertices=vertices,
            faces=faces,
            normals=normals,
            colors=colors,
            uvs=uvs,
            texture=image
        )

    @staticmethod
    def _stabilize_outline(depth, alpha):
        """Keep a background depth discontinuity from stretching the outer triangles."""
        if np.all(alpha):
            return depth
        distance = cv2.distanceTransform(alpha, cv2.DIST_L2, 5)
        sigma = max(1.0, max(alpha.shape) / 80)
        confidence = np.minimum(distance / (2 * sigma), 1.0) ** 2
        weights = confidence * (alpha.astype(np.float32) / 255)
        mass = cv2.GaussianBlur(weights, (0, 0), sigma)
        weighted = cv2.GaussianBlur(depth * weights, (0, 0), sigma)
        near = np.divide(weighted, mass, out=depth.copy(), where=mass > 1e-7)
        # Preserve interior detail exactly, including any holes in the selection.
        blend = np.clip(distance / sigma - 1, 0, 1)
        return np.where(alpha > 0, depth * blend + near * (1 - blend), depth)

    def _create_vertices(self, image: np.ndarray, depth: np.ndarray,
                         depth_scale: float) -> Tuple[np.ndarray, np.ndarray]:
        """创建顶点和颜色"""
        h, w = image.shape[:2]

        # 创建网格坐标
        # Use a common scale for both axes to preserve the photo's proportions.
        size = max(h, w)
        x = np.linspace(-w / size, w / size, w)
        y = np.linspace(-h / size, h / size, h)
        xx, yy = np.meshgrid(x, y)

        # 对深度图进行增强处理，增加深度对比度
        # 使用非线性映射让深度变化更明显
        enhanced_depth = np.power(depth, 0.7)  # gamma校正增强近处细节

        # 应用深度缩放，增大基础缩放因子使模型更立体
        # 深度范围从 [-depth_scale, depth_scale] 映射
        zz = (enhanced_depth - 0.5) * depth_scale * 2.0  # 乘以2增大深度范围

        # 顶点坐标
        vertices = np.stack([xx, -yy, zz], axis=-1).reshape(-1, 3)

        # 顶点颜色 (BGR -> RGB, 归一化)
        colors = cv2.cvtColor(image, cv2.COLOR_BGR2RGB).reshape(-1, 3) / 255.0

        return vertices.astype(np.float32), colors.astype(np.float32)

    def _create_faces(self, h: int, w: int) -> np.ndarray:
        """
        创建三角面 (NumPy向量化实现)

        性能优化: 使用向量化操作替代嵌套循环,速度提升100倍以上
        从 O(H*W) Python循环复杂度降低到 O(1) NumPy操作

        Args:
            h: 网格高度
            w: 网格宽度

        Returns:
            faces: 三角形面索引数组 (M, 3)
        """
        # 生成网格索引 (h-1, w-1)
        i, j = np.meshgrid(np.arange(h - 1), np.arange(w - 1), indexing='ij')

        # 计算四边形的四个顶点索引
        v0 = i * w + j
        v1 = i * w + (j + 1)
        v2 = (i + 1) * w + j
        v3 = (i + 1) * w + (j + 1)

        # 将每个四边形分割为两个三角形
        # 三角形1: (v0, v2, v1)
        # 三角形2: (v1, v2, v3)
        faces_a = np.stack([v0, v2, v1], axis=-1)
        faces_b = np.stack([v1, v2, v3], axis=-1)

        # 合并并展平为 (M, 3) 数组
        return np.concatenate([faces_a.reshape(-1, 3), faces_b.reshape(-1, 3)], axis=0).astype(np.int32)

    def _compute_normals(self, vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
        """计算顶点法线"""
        normals = np.zeros_like(vertices)

        # 分块累积共享顶点的面法线，限制大网格临时数组的大小。
        for start in range(0, len(faces), 65536):
            batch = faces[start:start + 65536]
            a, b, c = vertices[batch].transpose(1, 0, 2)
            face_normals = np.cross(b - a, c - a)
            for indices in batch.T:
                np.add.at(normals, indices, face_normals)

        # 归一化
        norms = np.linalg.norm(normals, axis=1, keepdims=True)
        normals = normals / (norms + 1e-6)

        return normals.astype(np.float32)

    def _create_uvs(self, h: int, w: int) -> np.ndarray:
        """创建UV坐标"""
        u = np.linspace(0, 1, w)
        v = np.linspace(0, 1, h)
        uu, vv = np.meshgrid(u, v)
        uvs = np.stack([uu, vv], axis=-1).reshape(-1, 2)
        return uvs.astype(np.float32)

    def generate_point_cloud(self, image: np.ndarray, depth_scale: float = 0.5,
                             num_points: int = 50000) -> Tuple[np.ndarray, np.ndarray]:
        """
        生成点云

        Args:
            image: 输入图像
            depth_scale: 深度缩放
            num_points: 点数量

        Returns:
            (points, colors): 点坐标和颜色
        """
        image = limited_image(image, 768 if low_memory() else 1536)
        depth = self.depth_estimator.estimate_depth(image)
        h, w = image.shape[:2]

        # 随机采样点
        indices = np.random.default_rng().choice(h * w, min(num_points, h * w), replace=False)
        rows = indices // w
        cols = indices % w

        # 计算3D坐标
        x = (cols - w / 2) / w * 2
        y = -(rows - h / 2) / h * 2
        z = (depth[rows, cols] - 0.5) * depth_scale

        points = np.stack([x, y, z], axis=-1)
        colors = image[rows, cols][:, ::-1] / 255.0  # BGR -> RGB

        return points.astype(np.float32), colors.astype(np.float32)


class Animation3DRenderer:
    """
    3D动画渲染器
    支持360°旋转动画生成
    """

    def __init__(self, width: int = 800, height: int = 600):
        """
        初始化渲染器

        Args:
            width: 渲染宽度
            height: 渲染高度
        """
        self.width = width
        self.height = height
        self.use_open3d = True

    def render_rotation_frames(
        self, mesh: Mesh3D, num_frames: int = 60, rotation_axis: str = "y",
        *, progress=None, cancelled=lambda: False,
    ) -> List[np.ndarray]:
        """Render one revolution. Report only complete frames to the caller."""
        import threading

        if num_frames < 1 or rotation_axis not in ("x", "y", "z"):
            raise ValueError("无效的动画帧数或旋转轴")
        if cancelled():
            raise InterruptedError()

        def angles():
            for i in range(num_frames):
                if cancelled():
                    raise InterruptedError()
                yield 2 * math.pi * i / num_frames
                if progress:
                    progress(i + 1)
            if cancelled():
                raise InterruptedError()

        # Open3D requires the main thread. Never create a native GL window from Qt workers.
        if self.use_open3d and threading.current_thread() is threading.main_thread():
            o3d = _geometry_library("open3d")
            if o3d is not None:
                frames = self._render_with_open3d(mesh, angles(), rotation_axis, o3d)
                if frames is not None:
                    return frames
        return self._render_simple(mesh, angles(), rotation_axis, cancelled)

    def _render_with_open3d(self, mesh, angles, rotation_axis, o3d):
        surface = o3d.geometry.TriangleMesh()
        surface.vertices = o3d.utility.Vector3dVector(mesh.vertices)
        surface.triangles = o3d.utility.Vector3iVector(mesh.faces)
        surface.vertex_normals = o3d.utility.Vector3dVector(mesh.normals)
        surface.vertex_colors = o3d.utility.Vector3dVector(mesh.colors)
        vis = o3d.visualization.Visualizer()
        if not vis.create_window(width=self.width, height=self.height, visible=False):
            return None
        try:
            if not vis.add_geometry(surface):
                return None
            options = vis.get_render_option()
            options.background_color = np.array([0.1, 0.1, 0.1])
            options.light_on = True
            options.mesh_show_back_face = True
            vis.get_view_control().set_zoom(0.8)
            frames = []
            for angle in angles:
                rotation = GeometryUtils.get_rotation_matrix(angle, rotation_axis)
                surface.vertices = o3d.utility.Vector3dVector(mesh.vertices @ rotation.T)
                surface.compute_vertex_normals()
                vis.update_geometry(surface)
                vis.poll_events()
                vis.update_renderer()
                frame = vis.capture_screen_float_buffer(do_render=True)
                rgb = (np.asarray(frame) * 255).astype(np.uint8)
                frames.append(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
            return frames
        finally:
            vis.destroy_window()

    def _render_simple(self, mesh, angles, rotation_axis, cancelled):
        # Fixed framing through the whole turn avoids cropping tall or deep meshes.
        radius = np.linalg.norm(mesh.vertices, axis=1).max()
        scale = min(0.4, 0.46 / max(float(radius), 1e-6))
        faces = mesh.faces
        face_colors = mesh.colors[faces].mean(axis=1)[:, ::-1] * 255
        frames = []
        for angle in angles:
            vertices = GeometryUtils.rotate_points(mesh.vertices, angle, rotation_axis)
            projected, z = GeometryUtils.orthographic_projection(
                vertices, self.width, self.height, scale=scale
            )
            depths = z[faces].mean(axis=1)
            light = GeometryUtils.depth_based_lighting(depths, z.min(), z.max())
            colors = face_colors * light[:, None] if np.ndim(light) else face_colors
            triangles = projected.astype(np.int32)[faces]
            bgr = colors.astype(np.uint8)
            frames.append(self._paint_faces(triangles, bgr, np.argsort(depths), cancelled))
        return frames

    def _paint_faces(self, triangles, bgr, order, cancelled):
        """Preserve the painter's order while batching faces smaller than a pixel."""
        h, w = self.height, self.width
        if (len(order) > h * w // 3 and triangles.min() >= 0
                and triangles[:, :, 0].max() < w and triangles[:, :, 1].max() < h):
            a, b, c = triangles[:, 0], triangles[:, 1], triangles[:, 2]
            span = np.maximum(np.maximum(a, b), c) - np.minimum(np.minimum(a, b), c)
            large = (span[:, 0] > 1) | (span[:, 1] > 1)
            # An integer triangle inside a 2x2 pixel footprint covers exactly
            # its vertex pixels. Paint larger spans with OpenCV, then use the
            # last face touching each vertex, including overlaps and ties.
            ranks = np.empty(len(order), dtype=np.int32)
            ranks[order] = np.arange(len(order), dtype=np.int32)
            ids = np.full((h, w), -1, dtype=np.int32)
            remaining = order[large[order]]
            for start in range(0, len(remaining), 8192):
                if cancelled():
                    raise InterruptedError()
                for index in remaining[start:start + 8192]:
                    cv2.fillConvexPoly(ids, triangles[index], int(ranks[index]))
            pixels = triangles[:, :, 0] + w * triangles[:, :, 1]
            np.maximum.at(ids.ravel(), pixels, ranks[:, None])
            palette = np.empty((len(order) + 1, 3), np.uint8)
            palette[-1] = 25
            palette[:-1] = bgr[order]
            return palette[ids]

        frame = np.full((h, w, 3), 25, dtype=np.uint8)
        for start in range(0, len(order), 8192):
            if cancelled():
                raise InterruptedError()
            for index in order[start:start + 8192]:
                cv2.fillConvexPoly(frame, triangles[index], bgr[index].tolist())
        return frame

    def export_gif(self, frames, output_path, fps=30, *, progress=None, cancelled=lambda: False):
        from ..utils.animation_io import save_gif

        save_gif(frames, output_path, fps, progress=progress, cancelled=cancelled)

    def export_video(self, frames, output_path, fps=30, *, progress=None, cancelled=lambda: False):
        from ..utils.animation_io import save_video

        save_video(frames, output_path, fps, progress=progress, cancelled=cancelled)


class AGICamera:
    """
    AGI相机
    集成图像转3D和动画生成功能
    支持物体分割选择
    """

    def __init__(self, depth_model_path: Optional[Path] = None, use_gpu: bool = True):
        """
        初始化AGI相机

        Args:
            depth_model_path: 深度模型路径
            use_gpu: 是否使用GPU
        """
        self._depth_path = depth_model_path
        self._use_gpu = use_gpu
        self._segmentation = "mobile-sam"
        self.renderer = Animation3DRenderer(480, 360) if low_memory() else Animation3DRenderer()
        self.current_image = None
        self.current_mask = None

    @cached_property
    def generator(self):
        return Image3DGenerator(self._depth_path, self._use_gpu)

    @cached_property
    def segmenter(self):
        return ObjectSegmenter(self._use_gpu, backend=self._segmentation)

    def set_segmentation_backend(self, backend):
        """Only keep one segmentation model resident. Retain the editable mask."""
        if backend not in ("mobile-sam", "sam2", "grabcut"):
            raise ValueError("不支持的分割方式")
        if backend != self._segmentation:
            self.__dict__.pop("segmenter", None)
            self._segmentation = backend

    def set_image(self, image: np.ndarray):
        """
        设置当前处理的图像

        Args:
            image: 输入图像 (BGR格式)
        """
        self.current_mask = None
        self.segmenter.set_image(image)
        self.current_image = image

    def use_selection(self, image: np.ndarray, mask: np.ndarray):
        """Attach an external selection without loading or running MobileSAM."""
        if mask.shape != image.shape[:2] or mask.dtype != np.uint8:
            raise ValueError("蒙版须为与当前图片同尺寸的 8 位单通道图像")
        if image is not self.current_image:
            self.release_image()
        elif "segmenter" in self.__dict__:
            self.segmenter.clear_candidates()
        self.current_image = image
        self.current_mask = mask

    def choose_candidate(self, index):
        if self.current_mask is None or "segmenter" not in self.__dict__:
            raise ValueError("请先选择主体")
        self.current_mask = self.segmenter.candidate(index)
        return self.current_mask

    def _selection_segmenter(self):
        # Imported masks can reach the camera before SAM ever sees this photo.
        segmenter = self.segmenter
        if segmenter.current_image is not self.current_image or (
            segmenter.predictor is not None and segmenter._cached_image_hash is None
        ):
            segmenter.set_image(self.current_image)
        return segmenter

    def release_image(self):
        """Drop obsolete full-resolution arrays without forcing a model load."""
        self.current_image = None
        self.clear_selection()
        if "segmenter" in self.__dict__:
            self.segmenter.release_image()

    def select_object_at_point(self, x: int, y: int) -> Optional[np.ndarray]:
        """
        在指定点选择物体

        Args:
            x: 点击的x坐标
            y: 点击的y坐标

        Returns:
            分割掩码，或None如果失败
        """
        if self.current_image is None:
            return None

        self.current_mask = self._selection_segmenter().segment_at_point(x, y)
        return self.current_mask

    def select_object_with_box(self, x1: int, y1: int, x2: int, y2: int) -> Optional[np.ndarray]:
        """
        使用框选区域选择物体

        Args:
            x1, y1: 框的左上角
            x2, y2: 框的右下角

        Returns:
            分割掩码
        """
        if self.current_image is None:
            return None

        self.current_mask = self._selection_segmenter().segment_with_box(x1, y1, x2, y2)
        return self.current_mask

    def select_object_with_path(self, path_points: list) -> Optional[np.ndarray]:
        """
        使用划线路径选择物体

        Args:
            path_points: 路径点列表 [(x1, y1), (x2, y2), ...]

        Returns:
            分割掩码，或None如果失败
        """
        if self.current_image is None:
            return None

        self.current_mask = self._selection_segmenter().segment_with_path(path_points)
        return self.current_mask

    def get_selected_object_image(self) -> Optional[np.ndarray]:
        """
        获取已选择的物体图像

        Returns:
            裁剪并提取的物体图像（带透明通道），或None
        """
        if self.current_image is None or self.current_mask is None:
            return None

        # 获取边界框
        x1, y1, x2, y2 = ObjectSegmenter.get_object_bbox(self.current_mask)

        # 添加一些边距
        h, w = self.current_image.shape[:2]
        padding = 10
        x1 = max(0, x1 - padding)
        y1 = max(0, y1 - padding)
        x2 = min(w, x2 + padding)
        y2 = min(h, y2 + padding)

        # 裁剪
        cropped_image = self.current_image[y1:y2, x1:x2]
        cropped_mask = self.current_mask[y1:y2, x1:x2]

        # 提取物体
        return ObjectSegmenter.extract_object(cropped_image, cropped_mask)

    def get_mask_overlay(self, alpha: float = 0.5) -> Optional[np.ndarray]:
        """
        获取带掩码叠加的图像预览

        Args:
            alpha: 叠加透明度

        Returns:
            叠加后的图像
        """
        if self.current_image is None or self.current_mask is None:
            return self.current_image

        overlay = self.current_image.copy()

        # Blend only selected pixels in bounded strips.
        rows = max(1, 512 * 1024 // overlay.shape[1])
        for y in range(0, len(overlay), rows):
            block = overlay[y:y + rows]
            mask = self.current_mask[y:y + rows]
            color = np.full_like(block, (255, 127, 0))
            cv2.addWeighted(block, 1 - alpha, color, alpha, 0, dst=color)
            block[:] = blend_pixels(color, block, mask)

        # 绘制轮廓
        contours, _ = cv2.findContours(self.current_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(overlay, contours, -1, (0, 255, 0), 2)

        return overlay

    def capture_to_3d(self, image: np.ndarray, depth_scale: float = 0.5,
                      mesh_resolution: int = 256, *, mask=None) -> Mesh3D:
        """
        将图像转换为3D模型

        Args:
            image: 输入图像
            depth_scale: 深度缩放
            mesh_resolution: 网格分辨率

        Returns:
            3D网格
        """
        return self.generator.generate_3d_mesh(image, depth_scale, mesh_resolution, mask=mask)

    def generate_demo_animation(self, image: np.ndarray, num_frames: int = 60,
                                rotation_axis: str = 'y',
                                depth_scale: float = 0.5) -> List[np.ndarray]:
        """
        生成演示动画

        Args:
            image: 输入图像
            num_frames: 帧数
            rotation_axis: 旋转轴
            depth_scale: 深度缩放

        Returns:
            动画帧列表
        """
        mesh = self.capture_to_3d(image, depth_scale)
        return self.renderer.render_rotation_frames(mesh, num_frames, rotation_axis)

    def generate_object_3d_animation(self, num_frames: int = 60,
                                     rotation_axis: str = 'y',
                                     depth_scale: float = 0.5) -> Optional[List[np.ndarray]]:
        """
        从选中的物体生成3D动画

        Args:
            num_frames: 帧数
            rotation_axis: 旋转轴
            depth_scale: 深度缩放

        Returns:
            动画帧列表，或None如果没有选中物体
        """
        if self.current_image is None or self.current_mask is None:
            return None

        mesh = self.capture_object_3d(depth_scale)
        return self.renderer.render_rotation_frames(mesh, num_frames, rotation_axis)

    def capture_object_3d(self, depth_scale=0.5, mesh_resolution=256):
        """Generate a cropped surface using the exact selection attached by the editor."""
        if self.current_image is None or self.current_mask is None:
            raise ValueError("请先选择主体")
        x1, y1, x2, y2 = ObjectSegmenter.get_object_bbox(self.current_mask)

        # 添加边距
        h, w = self.current_image.shape[:2]
        padding = 20
        x1 = max(0, x1 - padding)
        y1 = max(0, y1 - padding)
        x2 = min(w, x2 + padding)
        y2 = min(h, y2 + padding)

        # 裁剪物体区域
        limit = 768 if low_memory() else 1536
        cropped_image = limited_image(self.current_image[y1:y2, x1:x2], limit)
        cropped_mask = limited_image(self.current_mask[y1:y2, x1:x2], limit)
        object_image = flatten_pixels(cropped_image, cropped_mask, gray=30)

        return self.capture_to_3d(object_image, depth_scale, mesh_resolution, mask=cropped_mask)

    def has_selection(self) -> bool:
        """检查是否有选中的物体"""
        return self.current_mask is not None

    def clear_selection(self):
        """清除当前选择"""
        self.current_mask = None
        if "segmenter" in self.__dict__:
            self.segmenter.clear_candidates()

    def is_segmenter_available(self) -> bool:
        """检查分割器是否可用"""
        return self.segmenter.is_available()

    def export_3d_model(self, mesh: Mesh3D, output_path: str, format: str = 'obj',
                        *, rotation=None, cancelled=lambda: False):
        """Export the current mesh, optionally with a glTF (axis, seconds) rotation."""
        from ..utils.publication import atomic_output

        if format not in ("obj", "gltf", "glb", "stl"):
            raise ValueError("不支持的模型格式")
        with atomic_output(output_path, cancelled=cancelled) as temporary:
            if format in ("glb", "gltf"):
                from ..utils.gltf import write_gltf

                write_gltf(mesh, temporary, binary=format == "glb", rotation=rotation)
            elif rotation is not None:
                raise ValueError("带动画的模型请选择 GLB 或 glTF 格式")
            else:
                self._write_static_mesh(mesh, str(temporary), format)

    def _write_static_mesh(self, mesh, output_path, format):
        trimesh = _geometry_library("trimesh")
        if trimesh is not None:
            tri_mesh = trimesh.Trimesh(
                vertices=mesh.vertices,
                faces=mesh.faces,
                vertex_normals=mesh.normals,
                vertex_colors=(mesh.colors * 255).astype(np.uint8)
            )
            tri_mesh.export(output_path, file_type=format)
        elif (o3d := _geometry_library("open3d")) is not None:
            o3d_mesh = o3d.geometry.TriangleMesh()
            o3d_mesh.vertices = o3d.utility.Vector3dVector(mesh.vertices)
            o3d_mesh.triangles = o3d.utility.Vector3iVector(mesh.faces)
            o3d_mesh.vertex_normals = o3d.utility.Vector3dVector(mesh.normals)
            o3d_mesh.vertex_colors = o3d.utility.Vector3dVector(mesh.colors)
            if not o3d.io.write_triangle_mesh(output_path, o3d_mesh):
                raise OSError("模型写入失败")
        else:
            if format != "obj":
                raise ValueError("仅支持 OBJ，请安装 trimesh 以导出其他格式")
            self._export_obj_simple(mesh, output_path)

    def _export_obj_simple(self, mesh: Mesh3D, output_path: str):
        """简单OBJ格式导出"""
        with open(output_path, 'w') as f:
            f.write("# AI Image Processor 3D Export\n")

            # 顶点
            for v, c in zip(mesh.vertices, mesh.colors):
                f.write(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f} {c[0]:.3f} {c[1]:.3f} {c[2]:.3f}\n")

            # 法线
            for n in mesh.normals:
                f.write(f"vn {n[0]:.6f} {n[1]:.6f} {n[2]:.6f}\n")

            # 面
            for face in mesh.faces:
                f.write(f"f {face[0]+1}//{face[0]+1} {face[1]+1}//{face[1]+1} {face[2]+1}//{face[2]+1}\n")

    def generate_multiview_3d(self, image_paths: List[str], depth_scale: float = 0.7,
                              mesh_resolution: int = 256, *, num_frames=60, rotation_axis="y",
                              progress=None, cancelled=lambda: False) -> Tuple[Mesh3D, List[np.ndarray]]:
        """
        从多视角图片生成更精确的3D模型

        使用多张不同角度的图片来构建更完整的3D模型。
        按环绕拍摄顺序加权融合各视角深度。

        Args:
            image_paths: 多视角图片路径列表
            depth_scale: 深度缩放因子
            mesh_resolution: 网格分辨率

        Returns:
            (mesh, animation_frames): 生成的3D网格和预览动画帧
        """
        if len(image_paths) < 2:
            raise ValueError("多视角重建需要至少2张图片")

        fused_depth, fused_color = self._fuse_multiview(image_paths, cancelled=cancelled)

        # 使用融合后的深度重新生成顶点
        h, w = fused_depth.shape[:2]
        scale = mesh_resolution / max(h, w)
        new_h, new_w = max(2, int(h * scale)), max(2, int(w * scale))

        fused_depth_resized = cv2.resize(fused_depth, (new_w, new_h))
        fused_color_resized = cv2.resize(fused_color, (new_w, new_h))

        # 使用增强的深度创建顶点
        vertices, colors = self._create_multiview_vertices(
            fused_color_resized, fused_depth_resized, depth_scale
        )

        faces = self.generator._create_faces(new_h, new_w)
        mesh = Mesh3D(vertices, faces, self.generator._compute_normals(vertices, faces),
                      colors, self.generator._create_uvs(new_h, new_w), fused_color)

        # 6. 生成预览动画
        frames = self.renderer.render_rotation_frames(
            mesh, num_frames, rotation_axis, progress=progress, cancelled=cancelled
        )
        return mesh, frames

    def _fuse_multiview(self, image_paths, *, cancelled=lambda: False):
        """Stream views into a fixed-size accumulator instead of caching all RGB and depth maps."""
        valid_count = 0
        for index, path in enumerate(image_paths):
            if cancelled():
                raise InterruptedError()
            source = imread_safe(path)
            if source is None:
                continue
            img = limited_image(source, 768 if low_memory() else 1536)
            del source
            depth = self.generator.depth_estimator.estimate_depth(img)
            if not valid_count:
                first_index = index
                base_h, base_w = img.shape[:2]
                fused_depth = np.zeros((base_h, base_w), dtype=np.float32)
                fused_color = np.zeros((base_h, base_w, 3), dtype=np.float32)
                weight_sum = np.zeros((base_h, base_w), dtype=np.float32)
            valid_count += 1
            angle = 2 * math.pi * (index - first_index) / len(image_paths)
            # 调整图片尺寸
            img_resized = cv2.resize(img, (base_w, base_h))
            depth_resized = cv2.resize(depth, (base_w, base_h))

            # 计算权重（基于视角角度，正面权重更高）
            # 假设第一张图片是正面
            angle_diff = abs(angle)
            angle_diff = min(angle_diff, 2 * math.pi - angle_diff)
            weight = 0.25 + 0.75 * math.cos(angle_diff * 0.5) ** 2  # 两张图时第二张也要参与融合

            # 根据深度质量调整权重（高对比度区域权重更高）
            depth_gradient = cv2.Sobel(depth_resized, cv2.CV_32F, 1, 1)
            depth_quality = np.abs(depth_gradient)
            depth_quality = cv2.GaussianBlur(depth_quality, (5, 5), 0)
            depth_quality = depth_quality / (depth_quality.max() + 1e-6)

            # 综合权重
            combined_weight = weight * (0.5 + 0.5 * depth_quality)

            # 融合
            fused_depth += depth_resized * combined_weight
            fused_color += img_resized.astype(np.float32) * combined_weight[:, :, np.newaxis]
            weight_sum += combined_weight

        if valid_count < 2:
            raise ValueError("无法加载足够的图片")

        weight_sum = np.maximum(weight_sum, 1e-6)
        fused_depth /= weight_sum
        fused_color /= weight_sum[:, :, np.newaxis]

        # 增强融合后的深度对比度
        fused_depth = np.clip(fused_depth, np.percentile(fused_depth, 2),
                              np.percentile(fused_depth, 98))
        fused_depth = (fused_depth - fused_depth.min()) / (fused_depth.max() - fused_depth.min() + 1e-6)

        return fused_depth, fused_color.astype(np.uint8)

    def _create_multiview_vertices(self, image: np.ndarray, depth: np.ndarray,
                                   depth_scale: float) -> Tuple[np.ndarray, np.ndarray]:
        """
        从多视角融合的深度图创建顶点

        Args:
            image: 融合后的颜色图
            depth: 融合后的深度图
            depth_scale: 深度缩放因子

        Returns:
            (vertices, colors): 顶点坐标和颜色
        """
        h, w = image.shape[:2]

        # 创建网格坐标
        size = max(h, w)
        x = np.linspace(-w / size, w / size, w)
        y = np.linspace(-h / size, h / size, h)
        xx, yy = np.meshgrid(x, y)

        # 对深度进行增强处理
        # 使用更强的gamma校正和对比度增强
        enhanced_depth = np.power(depth, 0.6)

        # 应用深度缩放（多视角融合后的深度更可靠，可以使用更大的缩放）
        zz = (enhanced_depth - 0.5) * depth_scale * 2.5

        # 顶点坐标
        vertices = np.stack([xx, -yy, zz], axis=-1).reshape(-1, 3)

        # 顶点颜色
        colors = cv2.cvtColor(image, cv2.COLOR_BGR2RGB).reshape(-1, 3) / 255.0

        return vertices.astype(np.float32), colors.astype(np.float32)

    def generate_multiview_animation(self, image_paths: List[str],
                                     num_frames: int = 60,
                                     rotation_axis: str = 'y',
                                     depth_scale: float = 0.7) -> List[np.ndarray]:
        """
        从多视角图片生成3D动画

        Args:
            image_paths: 多视角图片路径列表
            num_frames: 动画帧数
            rotation_axis: 旋转轴
            depth_scale: 深度缩放因子

        Returns:
            动画帧列表
        """
        _, frames = self.generate_multiview_3d(
            image_paths, depth_scale, num_frames=num_frames, rotation_axis=rotation_axis
        )
        return frames
