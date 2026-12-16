"""
图像特征提取与检索系统
基于CLIP模型实现图像特征提取和相似度匹配

改进版本:
- 支持多语言CLIP模型 (中文、英文等)
- 图像预处理增强 (对比度、清晰度、主体检测)
- 离线画面筛选及结合颜色和明暗描述的语义检索
"""
import hashlib
import heapq
import json
import logging
import threading
from dataclasses import dataclass, field
from itertools import islice
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from ..core.config import MODELS_DIR
from ..core.runtime import limited_image, low_memory, models_enabled

# 导入中文路径安全的图像IO函数 (使用相对导入)
from ..utils.image_io import imread as imread_safe
from .encoders import load_encoder, unit_vectors
from .library_filters import LibraryQuery, matches_criteria

# 配置日志
logger = logging.getLogger(__name__)


try:
    import chromadb
except ImportError:
    chromadb = None

# 多语言CLIP模型配置
MULTILINGUAL_CLIP_MODELS = {
    # 推荐: 多语言模型，支持中文
    "multilingual": "sentence-transformers/clip-ViT-B-32-multilingual-v1",
    # 备选: 原始英文模型
    "english": "sentence-transformers/clip-ViT-B-32",
    # 大型多语言模型 (更准确但更慢)
    "multilingual-large": "sentence-transformers/clip-ViT-L-14-multilingual-v1",
}


@dataclass
class ImageFeature:
    """图像特征数据"""
    image_path: str
    embedding: np.ndarray  # 语义特征 (CLIP)
    color_histogram: np.ndarray  # 颜色直方图特征
    dominant_colors: List[Tuple[int, int, int]]  # 主色调
    metadata: Dict[str, Any]
    # 新增特征
    texture_features: np.ndarray = field(default_factory=lambda: np.array([]))  # 纹理特征
    edge_features: np.ndarray = field(default_factory=lambda: np.array([]))  # 边缘特征


class ImagePreprocessor:
    """
    图像预处理增强器
    在特征提取前对图像进行优化处理
    """

    @staticmethod
    def enhance_for_feature_extraction(image: np.ndarray) -> np.ndarray:
        """
        对图像进行预处理增强，提高特征提取质量

        Args:
            image: 输入图像 (BGR格式)

        Returns:
            增强后的图像
        """
        if image is None or image.size == 0:
            return image

        # 1. 自动对比度增强 (CLAHE) - 这是一个相对快速且有效的操作
        enhanced = ImagePreprocessor._apply_clahe(image)

        # 2. 去噪处理 (可选，因为比较慢)
        # enhanced = ImagePreprocessor._denoise(enhanced)

        # 3. 锐化处理
        enhanced = ImagePreprocessor._sharpen(enhanced)

        return enhanced

    @staticmethod
    def _apply_clahe(image: np.ndarray) -> np.ndarray:
        """应用自适应直方图均衡化 (CLAHE)"""
        try:
            # 转换到 LAB 颜色空间
            lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
            l, a, b = cv2.split(lab)

            # 对 L 通道应用 CLAHE
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            l = clahe.apply(l)

            # 合并通道
            lab = cv2.merge([l, a, b])
            return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
        except Exception as e:
            logger.warning(f"CLAHE failed: {e}")
            return image

    @staticmethod
    def _denoise(image: np.ndarray) -> np.ndarray:
        """轻度去噪处理"""
        try:
            # 使用双边滤波保持边缘
            return cv2.bilateralFilter(image, d=5, sigmaColor=50, sigmaSpace=50)
        except Exception:
            return image

    @staticmethod
    def _sharpen(image: np.ndarray) -> np.ndarray:
        """轻度锐化处理"""
        try:
            # 锐化核
            kernel = np.array([
                [0, -0.5, 0],
                [-0.5, 3, -0.5],
                [0, -0.5, 0]
            ])
            return cv2.filter2D(image, -1, kernel)
        except Exception:
            return image

    @staticmethod
    def detect_main_subject(image: np.ndarray) -> Tuple[int, int, int, int]:
        """
        检测图像主体区域

        Returns:
            (x, y, w, h) 主体边界框
        """
        try:
            h, w = image.shape[:2]

            # 使用显著性检测
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

            # 边缘检测
            edges = cv2.Canny(gray, 50, 150)

            # 形态学操作连接边缘
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
            edges = cv2.dilate(edges, kernel, iterations=2)
            edges = cv2.erode(edges, kernel, iterations=1)

            # 查找轮廓
            contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            if contours:
                # 找到最大的轮廓
                largest = max(contours, key=cv2.contourArea)
                x, y, cw, ch = cv2.boundingRect(largest)

                # 扩大边界框
                margin = 20
                x = max(0, x - margin)
                y = max(0, y - margin)
                cw = min(w - x, cw + 2 * margin)
                ch = min(h - y, ch + 2 * margin)

                return (x, y, cw, ch)

            return (0, 0, w, h)
        except Exception:
            h, w = image.shape[:2]
            return (0, 0, w, h)

    @staticmethod
    def crop_main_subject(image: np.ndarray, min_ratio: float = 0.3) -> np.ndarray:
        """
        裁剪图像主体区域

        Args:
            image: 输入图像
            min_ratio: 最小裁剪比例 (防止裁剪太小)

        Returns:
            裁剪后的图像
        """
        try:
            h, w = image.shape[:2]
            x, y, cw, ch = ImagePreprocessor.detect_main_subject(image)

            # 检查裁剪区域是否过小
            if cw * ch < w * h * min_ratio:
                return image

            return image[y:y+ch, x:x+cw]
        except Exception:
            return image


class ImageFeatureExtractor:
    """
    图像特征提取器
    提取视觉特征和语义特征

    改进版本:
    - 支持多语言 CLIP 模型
    - 图像预处理增强
    - 多种特征综合提取
    """

    def __init__(self, model_name: str = "multilingual", use_gpu: bool = True,
                 local_model_path: Optional[str] = None,
                 enable_preprocessing: bool = True):
        """
        初始化特征提取器

        Args:
            model_name: 使用的模型名称 ("multilingual", "english", "multilingual-large")
            use_gpu: 是否使用GPU
            local_model_path: 本地模型路径(如果有的话)
            enable_preprocessing: 是否启用图像预处理增强
        """
        self.model_name = model_name
        self.use_gpu = use_gpu
        self.local_model_path = local_model_path
        self.enable_preprocessing = enable_preprocessing
        self.model = None
        self.image_model = None
        self.embedding_dim = 512
        self._model_init_attempted = not models_enabled()
        self._init_lock = threading.Lock()
        self._is_multilingual = False  # 标记是否为多语言模型

        # 检查本地模型路径
        if models_enabled() and local_model_path is None:
            # 优先使用多语言模型
            multilingual_path = MODELS_DIR / "clip-ViT-B-32-multilingual-v1"
            english_path = MODELS_DIR / "clip-ViT-B-32"

            if self.model_name == "multilingual" and (multilingual_path / "model.safetensors").is_file():
                self.local_model_path = str(multilingual_path)
                self._is_multilingual = True
            elif english_path.exists() and (english_path / "0_CLIPModel" / "model.safetensors").exists():
                self.local_model_path = str(english_path)

    def _init_model(self):
        with self._init_lock:
            self._load_model()

    def _load_model(self):
        """延迟初始化CLIP模型 (支持多语言)"""
        if self._model_init_attempted:
            return


        if load_encoder is None:
            self._model_init_attempted = True
            logger.warning("无法加载文本编码器: No module named 'sentence_transformers'")
            print("警告: 无法加载文本编码器: No module named 'sentence_transformers'")
            return

        # 多语言模型只包含文本编码器，图片使用配套 CLIP 视觉编码器。
        # 加载本地目录或已有缓存，下载交给安装脚本，不修改进程级离线设置。
        visual = MODELS_DIR / "clip-ViT-B-32"
        text = self.local_model_path or MULTILINGUAL_CLIP_MODELS.get(self.model_name)
        try:
            def load(path):
                return load_encoder(str(path), local_files_only=True, use_gpu=self.use_gpu)

            multilingual = "multilingual" in Path(str(text)).name.lower()
            if multilingual:
                image_model = load(visual if visual.exists() else MULTILINGUAL_CLIP_MODELS["english"])
                try:
                    text_model = load(text)
                except Exception:
                    logger.warning("多语言文本模型不可用，使用英文 CLIP")
                    text_model = image_model
                    multilingual = False
            else:
                image_model = text_model = load(text)
            self.image_model = image_model
            self.model = text_model
            self._is_multilingual = multilingual
        except Exception as exc:
            logger.warning("CLIP 不可用，使用本地传统特征: %s", exc)
        finally:
            self._model_init_attempted = True

    def extract_features(self, image: np.ndarray, image_path: str = "",
                        use_enhancement: bool = True) -> ImageFeature:
        """
        提取图像特征 (增强版)

        Args:
            image: 输入图像 (BGR格式)
            image_path: 图像路径
            use_enhancement: 是否使用图像增强

        Returns:
            ImageFeature: 图像特征对象
        """
        h, w = image.shape[:2]
        image = limited_image(image, 768 if low_memory() else 1536)
        # 图像预处理增强
        if self.enable_preprocessing and use_enhancement:
            enhanced_image = ImagePreprocessor.enhance_for_feature_extraction(image)
        else:
            enhanced_image = image

        # 提取语义特征 (CLIP embedding)
        embedding = self._extract_semantic_embedding(enhanced_image)
        space = "clip"
        if embedding is None:
            space = "traditional"
            embedding = self._extract_traditional_features(enhanced_image)

        # 提取颜色直方图
        color_histogram = self._extract_color_histogram(image)

        # 提取主色调
        dominant_colors = self._extract_dominant_colors(image)

        # 提取元数据
        metadata = self._extract_metadata(image)
        metadata.update(width=w, height=h, aspect_ratio=w / h, feature_space=space)

        # 提取纹理特征 (新增)
        texture_features = self._extract_texture_features(image)

        # 提取边缘特征 (新增)
        edge_features = self._extract_edge_features(image)

        return ImageFeature(
            image_path=image_path,
            embedding=embedding,
            color_histogram=color_histogram,
            dominant_colors=dominant_colors,
            metadata=metadata,
            texture_features=texture_features,
            edge_features=edge_features
        )

    def _extract_semantic_embedding(self, image: np.ndarray) -> Optional[np.ndarray]:
        """提取语义embedding (支持增强图像)"""
        # 确保模型已初始化
        if not self._model_init_attempted:
            self._init_model()

        if self.model is not None:
            try:
                # 转换为RGB
                image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                from PIL import Image
                pil_image = Image.fromarray(image_rgb)

                return unit_vectors(self.image_model, pil_image, (self.embedding_dim,))
            except Exception as exc:
                logger.warning("CLIP 图像编码失败，使用传统特征 %s", exc)
        return None

    def _extract_texture_features(self, image: np.ndarray) -> np.ndarray:
        """
        提取纹理特征 (用于综合搜索)

        使用 Gabor 滤波器和 LBP 结合
        """
        try:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            gray = cv2.resize(gray, (128, 128))

            features = []

            # Gabor 滤波器响应
            for theta in [0, np.pi/4, np.pi/2, 3*np.pi/4]:
                kernel = cv2.getGaborKernel(
                    ksize=(21, 21),
                    sigma=5,
                    theta=theta,
                    lambd=10,
                    gamma=0.5
                )
                filtered = cv2.filter2D(gray, cv2.CV_32F, kernel)
                features.extend([np.mean(filtered), np.std(filtered)])

            # LBP 直方图
            lbp_hist = self._compute_lbp_histogram(gray, num_bins=64)
            features.extend(lbp_hist[:32])  # 取前32个bin

            return np.array(features, dtype=np.float32)
        except Exception:
            return np.array([])

    def _extract_edge_features(self, image: np.ndarray) -> np.ndarray:
        """
        提取边缘特征 (用于综合搜索)

        使用 Canny 边缘检测和 HOG 特征简化版
        """
        try:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            gray = cv2.resize(gray, (64, 64))

            features = []

            # Canny 边缘统计
            edges = cv2.Canny(gray, 50, 150)
            edge_density = np.sum(edges > 0) / edges.size
            features.append(edge_density)

            # 边缘方向直方图 (简化版 HOG)
            gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0)
            gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1)
            magnitude = np.sqrt(gx**2 + gy**2)
            angle = np.arctan2(gy, gx) * 180 / np.pi + 180

            # 计算方向直方图 (8 bins)
            hist, _ = np.histogram(angle, bins=8, range=(0, 360), weights=magnitude)
            hist = hist / (hist.sum() + 1e-6)
            features.extend(hist)

            return np.array(features, dtype=np.float32)
        except Exception:
            return np.array([])

    def _extract_traditional_features(self, image: np.ndarray) -> np.ndarray:
        """传统特征提取 (作为回退方案)"""
        features = []

        # 1. 颜色矩 (均值、标准差、偏度)
        for i in range(3):
            channel = image[:, :, i].flatten().astype(np.float32)
            features.extend([np.mean(channel), np.std(channel)])

        # 2. Hu矩 (形状特征)
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        moments = cv2.moments(gray)
        hu_moments = cv2.HuMoments(moments).flatten()
        features.extend(hu_moments)

        # 3. 纹理特征 (使用LBP的简化版本)
        resized = cv2.resize(gray, (64, 64))
        lbp_hist = self._compute_lbp_histogram(resized)
        features.extend(lbp_hist)

        # 填充到目标维度
        feature_array = np.array(features, dtype=np.float32)
        if len(feature_array) < self.embedding_dim:
            feature_array = np.pad(feature_array, (0, self.embedding_dim - len(feature_array)))
        else:
            feature_array = feature_array[:self.embedding_dim]

        # 归一化
        norm = np.linalg.norm(feature_array)
        if norm > 0:
            feature_array = feature_array / norm

        return feature_array

    def _compute_lbp_histogram(self, gray: np.ndarray, num_bins: int = 256) -> np.ndarray:
        """计算LBP直方图"""
        # Clockwise, top-left as the high bit. Slices share the source, so
        # this preserves every bit of the historical index without a Python
        # loop per pixel or an H x W x 8 intermediate.
        center = gray[1:-1, 1:-1]
        lbp = np.zeros(center.shape, dtype=np.uint8)
        for neighbor in (
            gray[:-2, :-2], gray[:-2, 1:-1], gray[:-2, 2:], gray[1:-1, 2:],
            gray[2:, 2:], gray[2:, 1:-1], gray[2:, :-2], gray[1:-1, :-2],
        ):
            lbp <<= 1
            lbp |= neighbor >= center

        hist, _ = np.histogram(lbp.ravel(), bins=num_bins, range=(0, 256))
        hist = hist.astype(np.float32) / (hist.sum() + 1e-6)
        return hist

    def _extract_color_histogram(self, image: np.ndarray, bins: int = 64) -> np.ndarray:
        """提取颜色直方图"""
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

        # 计算HSV直方图
        h_hist = cv2.calcHist([hsv], [0], None, [bins], [0, 180])
        s_hist = cv2.calcHist([hsv], [1], None, [bins], [0, 256])
        v_hist = cv2.calcHist([hsv], [2], None, [bins], [0, 256])

        # 归一化
        h_hist = cv2.normalize(h_hist, h_hist).flatten()
        s_hist = cv2.normalize(s_hist, s_hist).flatten()
        v_hist = cv2.normalize(v_hist, v_hist).flatten()

        return np.concatenate([h_hist, s_hist, v_hist])

    def _extract_dominant_colors(self, image: np.ndarray, k: int = 5) -> List[Tuple[int, int, int]]:
        """提取主色调"""
        # 调整图像大小以加速
        small = cv2.resize(image, (100, 100))
        pixels = small.reshape(-1, 3).astype(np.float32)

        # Split the group with the most within-group error at the mean of
        # its most variable channel. One deterministic refinement then replaces
        # ten random restarts without over-representing isolated bright pixels.
        if k < 1:
            raise ValueError("主色数量必须大于零")
        groups = [np.arange(len(pixels))]
        while len(groups) < k:
            errors = np.array([pixels[ids].var(axis=0) * len(ids) for ids in groups])
            index = int(np.argmax(errors.sum(axis=1)))
            ids = groups[index]
            channel = pixels[ids, int(np.argmax(errors[index]))]
            left = channel <= channel.mean()
            if left.all():
                break
            groups[index] = ids[left]
            groups.append(ids[~left])
        k = len(groups)
        labels = np.empty(len(pixels), dtype=np.int32)
        for index, ids in enumerate(groups):
            labels[ids] = index
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 32, 0.2)
        _, labels, centers = cv2.kmeans(
            pixels, k, labels, criteria, 1, cv2.KMEANS_USE_INITIAL_LABELS
        )
        counts = np.bincount(labels.ravel(), minlength=k)
        order = np.argsort(-counts, kind="stable")
        return [tuple(centers[i].round().astype(int).tolist()) for i in order]

    def _extract_metadata(self, image: np.ndarray) -> Dict[str, Any]:
        """提取图像元数据"""
        h, w = image.shape[:2]

        # 亮度统计
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        brightness = np.mean(gray)

        # 饱和度统计
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        saturation = np.mean(hsv[:, :, 1])

        # 对比度统计
        contrast = np.std(gray)

        return {
            "width": w,
            "height": h,
            "aspect_ratio": w / h,
            "brightness": float(brightness),
            "saturation": float(saturation),
            "contrast": float(contrast),
        }


class ImageIndexDatabase:
    """
    图像索引数据库
    使用ChromaDB存储和检索图像特征
    """

    def __init__(self, db_path: Path, *, memory_only=False):
        """
        初始化数据库

        Args:
            db_path: 数据库存储路径
        """
        self.db_path = db_path
        self.collection = None
        self.feature_extractor = ImageFeatureExtractor()

        if memory_only:
            self.memory_index = []
        else:
            self._init_database()

    def _init_database(self):
        """初始化ChromaDB"""
        if chromadb is None:
            print("ChromaDB未安装,将使用内存索引")
            self.memory_index = []
            return

        try:
            self.client = chromadb.PersistentClient(path=str(self.db_path))
            self.collection = self.client.get_or_create_collection(
                name="image_features",
                metadata={"hnsw:space": "cosine"}
            )
        except Exception as e:
            logger.error(f"ChromaDB初始化失败: {e}")
            print(f"ChromaDB初始化失败: {e}")
            self.memory_index = []

    def _existing_metadata(self, image_id):
        if self.collection is not None:
            rows = self.collection.get(ids=[image_id], include=["metadatas"])
            return rows["metadatas"][0] if rows["ids"] else {}
        return next(
            (item["metadata"] for item in self.memory_index if item["id"] == image_id),
            {},
        )

    def add_image(
        self, image_path: str, image: Optional[np.ndarray] = None,
        group: str = "默认", *, require_semantic=False,
    ) -> str:
        """
        添加图像到索引 (增强版：存储多种特征)

        Args:
            image_path: 图像路径
            image: 图像数据(可选,不提供则从路径读取)
            group: 图像分组

        Returns:
            图像ID
        """
        image_id = hashlib.md5(image_path.encode()).hexdigest()
        existing = self._existing_metadata(image_id)
        if not models_enabled():
            if require_semantic:
                raise RuntimeError("本次启动已停用 AI 模型")
            # Preserve CLIP and untagged legacy embeddings during a light session.
            if existing and existing.get("feature_space") != "traditional":
                if existing.get("group") != group:
                    self.update_image_metadata(image_id, {"group": group})
                return image_id

        if image is None:
            image = imread_safe(image_path)
            if image is None:
                raise ValueError(f"无法读取图像: {image_path}")

        # 提取特征 (包含新的纹理和边缘特征)
        features = self.feature_extractor.extract_features(image, image_path)
        if require_semantic and features.metadata["feature_space"] != "clip":
            raise RuntimeError("未能生成 CLIP 特征，保留原有索引")

        # 准备元数据 (包含所有特征信息)
        metadata = {
            **existing,
            "path": image_path,
            "group": group,
            "color_histogram": json.dumps(features.color_histogram.tolist()),
            "dominant_colors": json.dumps(features.dominant_colors),
            # 新增特征存储
            "texture_features": json.dumps(features.texture_features.tolist()) if features.texture_features.size > 0 else "[]",
            "edge_features": json.dumps(features.edge_features.tolist()) if features.edge_features.size > 0 else "[]",
            **features.metadata
        }

        # 存储到数据库
        if self.collection is not None:
            self.collection.upsert(
                ids=[image_id],
                embeddings=[features.embedding.tolist()],
                metadatas=[metadata]
            )
        else:
            self.remove_image(image_id)
            self.memory_index.append({
                "id": image_id,
                "embedding": features.embedding,
                "texture_features": features.texture_features,
                "edge_features": features.edge_features,
                "metadata": metadata
            })

        return image_id

    def rebuild_all_indexes(self, progress_callback=None) -> int:
        """
        重建所有图片的特征索引（使用CLIP模型）

        Args:
            progress_callback: 进度回调函数 (current, total)

        Returns:
            重建的图片数量
        """
        if not models_enabled():
            raise RuntimeError("本次启动已停用 AI 模型，请以常规模式重建索引")
        # 确保 CLIP 模型已加载
        if not self.feature_extractor._model_init_attempted:
            self.feature_extractor._init_model()

        if self.feature_extractor.model is None:
            raise RuntimeError("请先下载 CLIP 图像模型再重建语义索引")

        # Keep a snapshot of paths without retaining all metadata or embeddings.
        images = [(m["path"], m.get("group", "默认")) for _, m, _ in self._records()]
        rebuilt = 0
        for index, (path, group) in enumerate(images, 1):
            try:
                self.add_image(path, group=group, require_semantic=True)
                rebuilt += 1
            except Exception:
                logger.exception("重建失败 %s", path)
            if progress_callback:
                progress_callback(index, len(images))
        return rebuilt

    def _records(self, group="全部", *, embeddings=False, markers=False):
        """Yield bounded pages for name lookup, metadata filters and rebuilds."""
        if self.collection is None:
            for item in self.memory_index:
                meta = item["metadata"]
                if (markers or meta.get("path")) and (group == "全部" or meta.get("group", "默认") == group):
                    yield item["id"], meta, item.get("embedding") if embeddings else None
            return
        include = ["metadatas", "embeddings"] if embeddings else ["metadatas"]
        where = {"group": group} if group != "全部" else None
        size = 64 if low_memory() else 256
        offset = 0
        while True:
            page = self.collection.get(limit=size, offset=offset, where=where, include=include)
            for i, key in enumerate(page["ids"]):
                meta = page["metadatas"][i]
                if markers or meta.get("path"):
                    yield key, meta, page["embeddings"][i] if embeddings else None
            if len(page["ids"]) < size:
                return
            offset += size

    @staticmethod
    def _space(meta, embedding):
        # Before the explicit tag, the colour/shape/LBP fallback had 269
        # components padded with zeros to match the 512-dimensional index.
        if "feature_space" in meta:
            return meta["feature_space"]
        return "clip" if np.any(embedding[269:]) else "traditional"

    def _vector_matches(self, query, space, limit, group, filters, criteria=None):
        if self.collection is not None and not filters.filtered:
            # Eliminate incompatible vectors and group markers before nearest-neighbour
            # search. The negative condition keeps existing untagged rows eligible.
            other = "traditional" if space == "clip" else "clip"
            conditions = [{"path": {"$ne": ""}}, {"feature_space": {"$ne": other}}]
            if group != "全部":
                conditions.append({"group": group})
            if criteria:
                conditions.append(criteria)
            rows = self.collection.query(
                query_embeddings=[query.tolist()],
                n_results=limit,
                where={"$and": conditions},
                include=["metadatas", "embeddings"],
            )
            records = zip(rows["ids"][0], rows["metadatas"][0], rows["embeddings"][0])
        else:
            # For colour and orientation filters, search the eligible set exactly.
            # Filtering only the first nearest neighbours can miss every valid row.
            records = self._records(group, embeddings=True)

        for key, meta, vector in records:
            if not meta.get("path") or vector is None or self._space(meta, vector) != space:
                continue
            if self.collection is None and criteria and not matches_criteria(meta, criteria):
                continue
            match = filters.match(meta)
            if match is None:
                continue
            vector = np.asarray(vector, dtype=np.float32)
            if query.shape != vector.shape:
                continue
            norm = float(np.linalg.norm(vector))
            if not np.isfinite(norm) or norm <= 0:
                continue
            cosine = float(np.einsum("i,i->", query, vector)) / norm
            yield {
                "id": key, "path": meta["path"], "metadata": meta,
                "similarity": max(-1.0, min(1.0, cosine)), "palette_score": match,
            }

    def search_similar(self, query_image: np.ndarray, top_k: int = 5,
                       filter_criteria: Optional[Dict] = None) -> List[Dict[str, Any]]:
        """Match only vectors from the same extractor as the query image."""
        if top_k <= 0:
            return []
        features = self.feature_extractor.extract_features(query_image)
        matches = self._vector_matches(
            features.embedding, features.metadata["feature_space"], top_k,
            "全部", LibraryQuery(), filter_criteria,
        )
        return heapq.nlargest(top_k, matches, key=lambda row: row["similarity"])

    def search_by_text(
        self, text_query: str, top_k: int = 5,
        use_multi_feature: bool = True, *, group: str = "全部",
    ) -> List[Dict[str, Any]]:
        """Name, offline visual filters and optional multilingual CLIP search."""
        query = LibraryQuery.parse(text_query)
        if top_k <= 0 or not (query.filtered or query.text):
            return []
        results = self._name_matches(query, top_k, group)
        if not query.text or len(results) >= top_k:
            return results
        extractor = self.feature_extractor
        if not extractor._model_init_attempted:
            extractor._init_model()
        if extractor.model is None:
            return results
        try:
            prompt = query.text if extractor._is_multilingual else self._translate_to_english(query.text)
            embedding = unit_vectors(extractor.model, prompt, (extractor.embedding_dim,))
        except Exception as exc:
            logger.warning("文本编码失败，保留名称搜索结果 %s", exc)
            return results

        seen = {r["id"] for r in results}
        threshold = 0.20 if extractor._is_multilingual else 0.23
        count = max(top_k, min(top_k * 5, 300))
        rows = self._vector_matches(embedding, "clip", count, group, query)
        colors = self._extract_color_keywords(query.text) if use_multi_feature else []
        light = self._extract_brightness_keywords(query.text) if use_multi_feature else {}

        def scored():
            for row in rows:
                score = row["similarity"]
                if row["id"] in seen or score < threshold:
                    continue
                row["semantic_similarity"] = score
                row["match_type"] = "semantic"
                # A neutral or missing colour/brightness request contributes nothing.
                # Always threshold the actual cosine before adding visual evidence.
                meta = row["metadata"]
                if query.color:
                    score = 0.85 * score + 0.15 * row["palette_score"]
                elif colors and meta.get("dominant_colors"):
                    score = 0.85 * score + 0.15 * self._compute_color_match_score(meta, colors)
                if light.get("bright") != light.get("dark") and "brightness" in meta:
                    score = 0.9 * score + 0.1 * self._compute_brightness_match_score(meta["brightness"], light)
                row["similarity"] = score
                yield row

        return results + heapq.nlargest(top_k - len(results), scored(), key=lambda row: row["similarity"])

    def _extract_color_keywords(self, text: str) -> List[str]:
        """从查询文本中提取颜色关键词"""
        color_map = {
            '红': 'red', '红色': 'red',
            '蓝': 'blue', '蓝色': 'blue',
            '绿': 'green', '绿色': 'green',
            '黄': 'yellow', '黄色': 'yellow',
            '白': 'white', '白色': 'white',
            '黑': 'black', '黑色': 'black',
            '橙': 'orange', '橙色': 'orange',
            '紫': 'purple', '紫色': 'purple',
            '粉': 'pink', '粉色': 'pink',
            '灰': 'gray', '灰色': 'gray',
            '棕': 'brown', '棕色': 'brown',
            'red': 'red', 'blue': 'blue', 'green': 'green',
            'yellow': 'yellow', 'white': 'white', 'black': 'black',
            'orange': 'orange', 'purple': 'purple', 'pink': 'pink',
        }

        found_colors = []
        for cn, en in color_map.items():
            if cn in text.lower():
                found_colors.append(en)
        return list(set(found_colors))

    def _extract_brightness_keywords(self, text: str) -> Dict[str, bool]:
        """从查询文本中提取亮度关键词"""
        bright_words = ['亮', '明亮', '光亮', 'bright', 'light']
        dark_words = ['暗', '黑暗', '昏暗', 'dark', 'dim']

        result = {'bright': False, 'dark': False}
        for word in bright_words:
            if word in text.lower():
                result['bright'] = True
        for word in dark_words:
            if word in text.lower():
                result['dark'] = True
        return result

    def _compute_color_match_score(self, metadata: Dict, target_colors: List[str]) -> float:
        """计算颜色匹配得分"""
        try:
            dominant_colors_str = metadata.get('dominant_colors', '[]')
            if isinstance(dominant_colors_str, str):
                dominant_colors = json.loads(dominant_colors_str)
            else:
                dominant_colors = dominant_colors_str

            if not dominant_colors:
                return 0.5

            # 颜色名称到 BGR 范围的映射
            color_ranges = {
                'red': [(0, 0, 150), (100, 100, 255)],
                'blue': [(150, 0, 0), (255, 100, 100)],
                'green': [(0, 150, 0), (100, 255, 100)],
                'yellow': [(0, 150, 150), (100, 255, 255)],
                'white': [(200, 200, 200), (255, 255, 255)],
                'black': [(0, 0, 0), (50, 50, 50)],
                'orange': [(0, 100, 200), (100, 180, 255)],
                'purple': [(150, 0, 150), (255, 100, 255)],
                'pink': [(150, 150, 200), (255, 200, 255)],
                'gray': [(100, 100, 100), (180, 180, 180)],
                'brown': [(0, 50, 100), (100, 150, 180)],
            }

            max_score = 0
            for target_color in target_colors:
                if target_color not in color_ranges:
                    continue

                low, high = color_ranges[target_color]
                for color in dominant_colors[:3]:  # 只检查前3个主色
                    if isinstance(color, (list, tuple)) and len(color) >= 3:
                        b, g, r = color[0], color[1], color[2]
                        # 检查是否在颜色范围内
                        if (low[0] <= b <= high[0] and
                            low[1] <= g <= high[1] and
                            low[2] <= r <= high[2]):
                            max_score = max(max_score, 1.0)
                        else:
                            # 计算距离得分
                            dist = sum(abs(color[i] - (low[i] + high[i]) / 2) for i in range(3))
                            score = max(0, 1 - dist / 400)
                            max_score = max(max_score, score)

            return max_score if max_score > 0 else 0.3

        except Exception:
            return 0.5

    def _compute_brightness_match_score(self, brightness: float,
                                        keywords: Dict[str, bool]) -> float:
        """计算亮度匹配得分"""
        if keywords.get('bright') and not keywords.get('dark'):
            # 期望亮图像
            return brightness / 255
        elif keywords.get('dark') and not keywords.get('bright'):
            # 期望暗图像
            return 1 - brightness / 255
        else:
            return 0.5

    def _translate_to_english(self, text: str) -> str:
        """
        将中文翻译为英文（用于CLIP搜索）
        使用简单的词典映射，支持常见物品
        """
        # 检测是否包含中文
        import re
        if not re.search(r'[\u4e00-\u9fff]', text):
            return text  # 非中文直接返回

        # 常见物品中英文映射
        translations = {
            # 饮品容器
            "杯子": "cup mug glass",
            "茶杯": "tea cup",
            "咖啡杯": "coffee cup mug",
            "玻璃杯": "glass",
            "水杯": "water cup glass",
            "酒杯": "wine glass",
            "马克杯": "mug",

            # 餐具
            "碗": "bowl",
            "盘子": "plate dish",
            "筷子": "chopsticks",
            "勺子": "spoon",
            "叉子": "fork",
            "刀": "knife",

            # 食物
            "苹果": "apple",
            "香蕉": "banana",
            "橙子": "orange",
            "水果": "fruit",
            "蔬菜": "vegetable",
            "面包": "bread",
            "蛋糕": "cake",
            "pizza": "pizza",
            "汉堡": "hamburger burger",
            "饭": "rice food meal",
            "面条": "noodles",

            # 动物
            "猫": "cat",
            "狗": "dog",
            "鸟": "bird",
            "鱼": "fish",
            "兔子": "rabbit bunny",
            "马": "horse",
            "牛": "cow cattle",
            "羊": "sheep",
            "猪": "pig",
            "鸡": "chicken",
            "老虎": "tiger",
            "狮子": "lion",
            "熊": "bear",
            "大象": "elephant",
            "猴子": "monkey",

            # 交通工具
            "汽车": "car automobile",
            "车": "car vehicle",
            "自行车": "bicycle bike",
            "摩托车": "motorcycle motorbike",
            "公交车": "bus",
            "火车": "train",
            "飞机": "airplane plane aircraft",
            "船": "boat ship",
            "卡车": "truck",

            # 电子产品
            "手机": "phone mobile smartphone",
            "电脑": "computer laptop PC",
            "电视": "television TV",
            "相机": "camera",
            "耳机": "headphones earphones",
            "键盘": "keyboard",
            "鼠标": "mouse",
            "平板": "tablet iPad",

            # 家具
            "椅子": "chair",
            "桌子": "table desk",
            "沙发": "sofa couch",
            "床": "bed",
            "柜子": "cabinet cupboard",
            "书架": "bookshelf",
            "灯": "lamp light",
            "门": "door",
            "窗户": "window",

            # 服装
            "衣服": "clothes clothing",
            "裤子": "pants trousers",
            "裙子": "dress skirt",
            "鞋": "shoes",
            "帽子": "hat cap",
            "眼镜": "glasses",
            "手表": "watch",
            "包": "bag",
            "背包": "backpack",

            # 自然
            "花": "flower",
            "树": "tree",
            "草": "grass",
            "山": "mountain",
            "水": "water",
            "海": "sea ocean",
            "河": "river",
            "湖": "lake",
            "天空": "sky",
            "云": "cloud",
            "太阳": "sun",
            "月亮": "moon",
            "星星": "star",

            # 人物
            "人": "person people human face portrait",
            "人像": "portrait face headshot photo",
            "大头照": "headshot portrait close-up face",
            "自拍": "selfie portrait face",
            "脸": "face portrait",
            "头像": "portrait avatar headshot",
            "男人": "man male person",
            "女人": "woman female person",
            "孩子": "child kid",
            "婴儿": "baby infant",
            "老人": "elderly old person",

            # 场景
            "房子": "house building",
            "城市": "city urban",
            "街道": "street road",
            "公园": "park",
            "海滩": "beach",
            "森林": "forest",
            "沙漠": "desert",
            "雪": "snow",

            # 颜色（用于风格搜索）
            "红色": "red",
            "蓝色": "blue",
            "绿色": "green",
            "黄色": "yellow",
            "白色": "white",
            "黑色": "black",
            "橙色": "orange",
            "紫色": "purple",
            "粉色": "pink",
            "灰色": "gray grey",

            # 风格
            "复古": "vintage retro",
            "现代": "modern",
            "日落": "sunset",
            "日出": "sunrise",
            "夜景": "night scene",
            "风景": "landscape scenery",
            "肖像": "portrait",
            "美食": "food cuisine",
        }

        # 精确匹配
        if text in translations:
            return translations[text]

        # 部分匹配（检查是否包含某个关键词）
        for cn, en in translations.items():
            if cn in text:
                # 替换中文为英文
                text = text.replace(cn, en)

        # 如果仍有中文，返回原文（可能匹配名称）
        return text

    def _name_matches(self, query, top_k, group):
        term = query.text.casefold()

        def matching():
            for key, meta, _ in self._records(group):
                path = meta["path"]
                if term and term not in path.casefold() and term not in str(meta.get("name", "")).casefold():
                    continue
                score = query.match(meta)
                if score is not None:
                    yield {
                        "id": key, "path": path, "metadata": meta,
                        "similarity": score, "match_type": "name" if term else "filter",
                    }

        if query.color:
            return heapq.nlargest(top_k, matching(), key=lambda row: row["similarity"])
        return list(islice(matching(), top_k))

    def search_by_name(self, query: str, top_k: int = 20) -> List[Dict[str, Any]]:
        """Search literal names and paths, including names containing filter syntax."""
        return self._name_matches(LibraryQuery(query), max(0, top_k), "全部")

    def get_image_count(self) -> int:
        """获取索引中的图像数量"""
        if self.collection is not None:
            markers = self.collection.get(where={"__is_group_marker__": "true"}, include=[])
            return self.collection.count() - len(markers["ids"])
        return sum(bool(item["metadata"].get("path")) for item in self.memory_index)

    def get_all_images(self, limit=100, offset=0):
        return self.get_images_by_group("全部", limit, offset)

    def remove_image(self, image_id: str):
        """从索引中删除图像"""
        if self.collection is not None:
            self.collection.delete(ids=[image_id])
        else:
            self.memory_index = [item for item in self.memory_index if item["id"] != image_id]

    def update_image_metadata(self, image_id: str, new_metadata: Dict[str, Any]):
        """更新图像元数据"""
        if self.collection is not None:
             try:
                 # 先获取现有metadata
                 res = self.collection.get(ids=[image_id], include=['metadatas'])
                 if res and res['ids']:
                     meta = res['metadatas'][0]
                     meta.update(new_metadata)
                     self.collection.update(ids=[image_id], metadatas=[meta])
             except Exception as e:
                 print(f"更新元数据失败: {e}")
        else:
             for item in self.memory_index:
                 if item['id'] == image_id:
                     item['metadata'].update(new_metadata)
                     break

    def add_group(self, group_name: str):
        """添加一个空分组（持久化）"""
        # 使用一个特殊的元数据记录来保存空分组
        group_id = f"__group__{group_name}"

        if self.collection is not None:
            try:
                # 检查是否已存在
                existing = self.collection.get(ids=[group_id])
                if existing and existing['ids']:
                    return  # 已存在

                # 添加一个特殊的分组记录
                dummy_embedding = [0.0] * self.feature_extractor.embedding_dim
                self.collection.add(
                    ids=[group_id],
                    embeddings=[dummy_embedding],
                    metadatas=[{
                        "path": "",
                        "group": group_name,
                        "__is_group_marker__": "true"
                    }]
                )
            except Exception as e:
                print(f"添加分组失败: {e}")
        else:
            # 内存模式：检查是否已存在
            for item in self.memory_index:
                if item['id'] == group_id:
                    return

            self.memory_index.append({
                "id": group_id,
                "embedding": np.zeros(self.feature_extractor.embedding_dim),
                "metadata": {
                    "path": "",
                    "group": group_name,
                    "__is_group_marker__": "true"
                }
            })

    def delete_group(self, group_name: str):
        """删除分组（将分组内的图片移动到默认分组）"""
        if self.collection is not None:
            try:
                # 1. 先把该分组下的所有图片移到默认分组
                results = self.collection.get(
                    where={"group": group_name},
                    include=['metadatas']
                )

                if results and results['ids']:
                    for i, img_id in enumerate(results['ids']):
                        meta = results['metadatas'][i]
                        # 跳过分组标记
                        if meta.get("__is_group_marker__") == "true":
                            # 删除分组标记
                            self.collection.delete(ids=[img_id])
                        else:
                            # 普通图片移到默认分组
                            meta['group'] = '默认'
                            self.collection.update(ids=[img_id], metadatas=[meta])
            except Exception as e:
                print(f"删除分组失败: {e}")
        else:
            # 内存模式
            for item in list(self.memory_index):
                if item['metadata'].get('group') == group_name:
                    if item['metadata'].get('__is_group_marker__') == 'true':
                        self.memory_index.remove(item)
                    else:
                        item['metadata']['group'] = '默认'

    def rename_group(self, old_name: str, new_name: str):
        """重命名分组"""
        if self.collection is not None:
            try:
                results = self.collection.get(
                    where={"group": old_name},
                    include=['metadatas']
                )

                if results and results['ids']:
                    for i, img_id in enumerate(results['ids']):
                        meta = results['metadatas'][i]
                        meta['group'] = new_name
                        self.collection.update(ids=[img_id], metadatas=[meta])
            except Exception as e:
                print(f"重命名分组失败: {e}")
        else:
            for item in self.memory_index:
                if item['metadata'].get('group') == old_name:
                    item['metadata']['group'] = new_name

    def get_groups(self) -> List[str]:
        """List groups without loading the whole index into memory."""
        return sorted({"默认"} | {m["group"] for _, m, _ in self._records(markers=True) if m.get("group")})

    def get_images_by_group(self, group: str, limit: int = 100, offset: int = 0) -> List[Dict[str, Any]]:
        """按分组获取图像（排除分组标记）"""
        if self.collection is not None:
            # 使用 where 过滤
            where_filter = {"path": {"$ne": ""}}
            if group != "全部":
                where_filter = {"$and": [where_filter, {"group": group}]}
            try:
                results = self.collection.get(
                    limit=limit,
                    offset=offset,
                    where=where_filter,
                    include=['metadatas', 'embeddings']
                )

                images = []
                if results and 'ids' in results:
                    ids = results['ids']
                    if ids is not None and len(ids) > 0:
                        for i, image_id in enumerate(ids):
                            metadata = results['metadatas'][i]

                            # 跳过分组标记
                            if metadata.get("__is_group_marker__") == "true":
                                continue

                            # 跳过空路径
                            if not metadata.get("path"):
                                continue

                            embedding_val = None
                            embeddings = results.get('embeddings')
                            if embeddings is not None and len(embeddings) > i:
                                embedding_val = embeddings[i]

                            images.append({
                                "id": image_id,
                                "path": metadata.get("path", ""),
                                "metadata": metadata,
                                "embedding": embedding_val
                            })

                            if len(images) >= limit:
                                break
                return images
            except Exception as e:
                print(f"分组获取失败: {e}")
                return []
        else:
            # 内存过滤
            filtered = [
                item for item in self.memory_index
                if (group == "全部" or item['metadata'].get('group', '默认') == group)
                and item['metadata'].get('__is_group_marker__') != 'true'
                and item['metadata'].get('path')
            ]
            start = offset
            end = min(offset + limit, len(filtered))
            results = []
            for item in filtered[start:end]:
                results.append({
                    "id": item["id"],
                    "path": item["metadata"].get("path", ""),
                    "metadata": item["metadata"],
                    "embedding": item["embedding"]
                })
            return results
