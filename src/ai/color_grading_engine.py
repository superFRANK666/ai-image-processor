"""
调色引擎
基于端侧低bit量化技术实现高效图像调色
"""
import numpy as np
from typing import Optional
import cv2
from pathlib import Path

from ..core.runtime import low_memory, models_enabled
from .nlp_color_parser import ColorGradingParams
from .tone import curve_lut


class ColorGradingEngine:
    """
    调色引擎
    支持基于参数的调色和基于AI模型的智能调色
    """

    def __init__(self, model_path: Optional[Path] = None, use_gpu: bool = True):
        """
        初始化调色引擎

        Args:
            model_path: ONNX模型路径(可选)
            use_gpu: 是否使用GPU加速
        """
        self.tile_pixels = (256 if low_memory() else 1024) * 1024
        self.model_path = model_path
        self.use_gpu = use_gpu
        self.session = None

        if models_enabled() and model_path and model_path.exists():
            self._load_model()

    def _load_model(self):
        """加载ONNX模型"""
        try:
            import os
            import onnxruntime as ort
            providers = ["CPUExecutionProvider"]
            if self.use_gpu and os.getenv("AIP_DEVICE") != "cpu" and "CUDAExecutionProvider" in ort.get_available_providers():
                providers.insert(0, "CUDAExecutionProvider")
            self.session = ort.InferenceSession(str(self.model_path), providers=providers)
        except Exception as e:
            print(f"模型加载失败: {e}")
            self.session = None

    def apply_grading(self, image: np.ndarray, params: ColorGradingParams, *, cancelled=None) -> np.ndarray:
        """
        应用调色参数到图像

        Args:
            image: 输入图像 (BGR格式, uint8)
            params: 调色参数
            cancelled: 可选的取消检查，在每个分块开始前调用

        Returns:
            调色后的图像
        """
        strips = self.grading_strips(image, params, cancelled=cancelled)
        _, first = next(strips)
        if len(first) == len(image):
            return first
        output = np.empty_like(image)
        output[:len(first)] = first
        del first
        for y, block in strips:
            output[y:y + len(block)] = block
        return output

    def grading_strips(self, image, params, *, cancelled=None):
        """Yield full-width graded strips, or unmodified views for a neutral region.

        The curve, grain, clarity halo, global dehaze and vignette coordinates
        are shared between whole-frame and two-region editing.
        """
        h, w = image.shape[:2]
        if not h or not w or image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
            raise ValueError("需要非空的 8 位 BGR 图像")
        def check_cancelled():
            if cancelled is not None and cancelled():
                raise InterruptedError()

        check_cancelled()
        rows = max(1, self.tile_pixels // w)
        if params is None:
            for y in range(0, h, rows):
                check_cancelled()
                yield y, image[y:y + rows]
            return
        # One generator per render keeps grain stable across slider changes
        # and avoids restarting the noise pattern on each strip.
        rng = np.random.default_rng(57) if params.grain > 0 else None
        lut = curve_lut(params.tone_curve) if params.tone_curve is not None else None
        if rows >= h:
            yield 0, self._finish(self._basic(image, params), params, 0, h, None, rng, lut)
            return

        # GaussianBlur(sigma=10, uint8) uses a radius of 30. Keep a halo
        # on both sides so interior strip boundaries never act as edges.
        def strips():
            halo = 32 if params.clarity else 0
            for y in range(0, h, rows):
                check_cancelled()
                start = max(0, y - halo)
                block = self._basic(image[start:y + rows + halo], params)
                yield y, block[y - start:y - start + rows]

        light = None
        if params.dehaze:
            # One global percentile, computed without retaining float strips.
            counts = np.zeros(256, dtype=np.int64)
            for _, block in strips():
                dark = np.clip(block.min(axis=2) * 255, 0, 255).astype(np.uint8)
                counts += np.bincount(dark.ravel(), minlength=256)
            rank = (h * w - 1) * 0.99
            lo, hi = np.searchsorted(counts.cumsum(), [int(rank), int(np.ceil(rank))], side="right")
            light = np.float32(lo + (hi - lo) * (rank - int(rank)))

        for y, block in strips():
            yield y, self._finish(block, params, y, h, light, rng, lut)

    def _basic(self, image, params):
        # 转换为浮点数进行处理
        img = image.astype(np.float32) / 255.0

        # 1. 曝光调整
        img = self._adjust_exposure(img, params.exposure)

        # 2. 色温和色调
        img = self._adjust_white_balance(img, params.temperature, params.tint)

        # 3. 对比度
        img = self._adjust_contrast(img, params.contrast)

        # 4. 高光和阴影
        img = self._adjust_highlights_shadows(img, params.highlights, params.shadows)

        # 5. 白色和黑色
        img = self._adjust_whites_blacks(img, params.whites, params.blacks)

        # 6. 饱和度和自然饱和度
        img = self._adjust_saturation(img, params.saturation, params.vibrance)

        # 7. 色相偏移
        if params.hue_shift != 0:
            img = self._adjust_hue(img, params.hue_shift)

        # 8. 清晰度
        if params.clarity != 0:
            img = self._adjust_clarity(img, params.clarity)

        return img

    def _finish(self, img, params, y, height, light, rng, lut):
        if params.dehaze:
            img = self._dehaze(img, params.dehaze, light)

        # 10. 分离色调
        if params.split_tone_shadows != [0, 0, 0] or params.split_tone_highlights != [255, 255, 255]:
            img = self._apply_split_toning(img, params.split_tone_shadows,
                                          params.split_tone_highlights, params.split_tone_balance)

        # 11. 褪色效果
        if params.fade > 0:
            img = self._apply_fade(img, params.fade)

        # 12. 暗角
        if params.vignette > 0:
            img = self._apply_vignette(img, params.vignette, y, height)

        # 13. 颗粒
        if rng is not None:
            img = self._apply_grain(img, params.grain, rng)

        # 裁剪并转换回uint8
        img = np.clip(img * 255, 0, 255).astype(np.uint8)
        return cv2.LUT(img, lut) if lut is not None else img

    def _adjust_exposure(self, img: np.ndarray, exposure: float) -> np.ndarray:
        """曝光调整"""
        if exposure == 0:
            return img
        # 使用2的幂次方调整,模拟相机曝光
        factor = 2 ** exposure
        return img * factor

    def _adjust_white_balance(self, img: np.ndarray, temperature: float, tint: float) -> np.ndarray:
        """色温和色调调整"""
        if temperature == 0 and tint == 0:
            return img

        # 转换到LAB色彩空间
        img_uint8 = np.clip(img * 255, 0, 255).astype(np.uint8)
        lab = cv2.cvtColor(img_uint8, cv2.COLOR_BGR2LAB).astype(np.float32)

        # 调整a通道(绿-品红) - tint
        lab[:, :, 1] = lab[:, :, 1] + tint * 1.28

        # 调整b通道(蓝-黄) - temperature
        lab[:, :, 2] = lab[:, :, 2] + temperature * 1.28

        lab = np.clip(lab, 0, 255).astype(np.uint8)
        result = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
        return result.astype(np.float32) / 255.0

    def _adjust_contrast(self, img: np.ndarray, contrast: float) -> np.ndarray:
        """对比度调整"""
        if contrast == 1.0:
            return img
        mean = 0.5
        return (img - mean) * contrast + mean

    def _adjust_highlights_shadows(self, img: np.ndarray, highlights: float, shadows: float) -> np.ndarray:
        """高光和阴影调整"""
        if highlights == 0 and shadows == 0:
            return img

        # 转换到HSV
        img_uint8 = np.clip(img * 255, 0, 255).astype(np.uint8)
        hsv = cv2.cvtColor(img_uint8, cv2.COLOR_BGR2HSV).astype(np.float32)

        v = hsv[:, :, 2] / 255.0

        # 高光调整 (影响亮部)
        if highlights != 0:
            highlight_mask = np.clip((v - 0.5) * 2, 0, 1)
            v = v + highlight_mask * (highlights / 100.0) * 0.3

        # 阴影调整 (影响暗部)
        if shadows != 0:
            shadow_mask = np.clip((0.5 - v) * 2, 0, 1)
            v = v + shadow_mask * (shadows / 100.0) * 0.3

        hsv[:, :, 2] = np.clip(v * 255, 0, 255)
        result = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
        return result.astype(np.float32) / 255.0

    def _adjust_whites_blacks(self, img: np.ndarray, whites: float, blacks: float) -> np.ndarray:
        """白色和黑色调整"""
        if whites == 0 and blacks == 0:
            return img

        result = img.copy()

        if whites != 0:
            # 白色调整 - 影响最亮的部分
            white_point = 1.0 + whites / 200.0
            result = np.where(result > 0.9, result * white_point, result)

        if blacks != 0:
            # 黑色调整 - 影响最暗的部分
            black_lift = blacks / 200.0
            result = np.where(result < 0.1, result + black_lift, result)

        return result

    def _adjust_saturation(self, img: np.ndarray, saturation: float, vibrance: float) -> np.ndarray:
        """饱和度和自然饱和度调整"""
        if saturation == 1.0 and vibrance == 0:
            return img

        img_uint8 = np.clip(img * 255, 0, 255).astype(np.uint8)
        hsv = cv2.cvtColor(img_uint8, cv2.COLOR_BGR2HSV).astype(np.float32)

        s = hsv[:, :, 1]

        # 饱和度调整
        if saturation != 1.0:
            s = s * saturation

        # 自然饱和度调整 (对低饱和度区域影响更大)
        if vibrance != 0:
            sat_factor = 1.0 - (s / 255.0)  # 低饱和度区域权重更高
            s = s + sat_factor * (vibrance / 100.0) * 50

        hsv[:, :, 1] = np.clip(s, 0, 255)
        result = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
        return result.astype(np.float32) / 255.0

    def _adjust_hue(self, img: np.ndarray, hue_shift: float) -> np.ndarray:
        """色相偏移"""
        img_uint8 = np.clip(img * 255, 0, 255).astype(np.uint8)
        hsv = cv2.cvtColor(img_uint8, cv2.COLOR_BGR2HSV).astype(np.float32)

        # OpenCV的H范围是0-179
        hsv[:, :, 0] = (hsv[:, :, 0] + hue_shift / 2) % 180

        result = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
        return result.astype(np.float32) / 255.0

    def _adjust_clarity(self, img: np.ndarray, clarity: float) -> np.ndarray:
        """清晰度调整 (中频对比度)"""
        if clarity == 0:
            return img

        img_uint8 = np.clip(img * 255, 0, 255).astype(np.uint8)

        # 使用unsharp mask技术
        blur = cv2.GaussianBlur(img_uint8, (0, 0), 10)
        factor = 1.0 + clarity / 100.0

        result = cv2.addWeighted(img_uint8, factor, blur, 1 - factor, 0)
        return result.astype(np.float32) / 255.0

    def _dehaze(self, img: np.ndarray, strength: float, atmospheric_light=None) -> np.ndarray:
        """去雾效果"""
        if strength == 0:
            return img

        # 简化的去雾算法
        img_uint8 = np.clip(img * 255, 0, 255).astype(np.uint8)

        # 估计大气光
        if atmospheric_light is None:
            atmospheric_light = np.float32(np.percentile(img_uint8.min(axis=2), 99))

        # 去雾
        factor = min(0.95, strength / 100.0)
        result = img_uint8.astype(np.float32)
        result = (result - atmospheric_light * factor) / (1 - factor) + atmospheric_light * factor

        return np.clip(result, 0, 255).astype(np.uint8).astype(np.float32) / 255.0

    def _apply_split_toning(self, img: np.ndarray, shadows_color: list,
                            highlights_color: list, balance: float) -> np.ndarray:
        """分离色调"""
        img_uint8 = np.clip(img * 255, 0, 255).astype(np.uint8)
        gray = cv2.cvtColor(img_uint8, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0

        # 创建阴影和高光遮罩
        shadow_mask = np.clip(1.0 - gray * 2, 0, 1)
        highlight_mask = np.clip(gray * 2 - 1, 0, 1)

        # 应用平衡
        balance_factor = (balance + 100) / 200.0
        shadow_mask *= (1 - balance_factor)
        highlight_mask *= balance_factor

        result = img.copy()
        shadows_rgb = np.array(shadows_color[::-1]) / 255.0  # BGR
        highlights_rgb = np.array(highlights_color[::-1]) / 255.0

        for i in range(3):
            result[:, :, i] = result[:, :, i] * (1 - shadow_mask * 0.3) + shadows_rgb[i] * shadow_mask * 0.3
            result[:, :, i] = result[:, :, i] * (1 - highlight_mask * 0.3) + highlights_rgb[i] * highlight_mask * 0.3

        return result

    def _apply_fade(self, img: np.ndarray, fade: float) -> np.ndarray:
        """褪色效果"""
        if fade <= 0:
            return img

        # 提升黑色点
        black_point = fade * 0.3
        result = img * (1 - fade) + black_point + img * fade * 0.7
        return np.clip(result, 0, 1)

    def _apply_vignette(self, img: np.ndarray, strength: float, offset=0, height=None) -> np.ndarray:
        """暗角效果"""
        if strength <= 0:
            return img

        h, w = img.shape[:2]
        height = height or h
        y = np.arange(offset, offset + h, dtype=np.float32) - (height - 1) / 2
        x = np.arange(w, dtype=np.float32) - (w - 1) / 2
        distance_sq = y[:, None] ** 2 + x ** 2
        distance_sq *= (strength / 100.0) / max(float(np.float32((height - 1) / 2) ** 2 + x[0] ** 2), 1.0)
        return img * (1 - distance_sq[:, :, None])

    def _apply_grain(self, img: np.ndarray, amount: float, rng) -> np.ndarray:
        """颗粒效果"""
        if amount <= 0:
            return img

        noise = rng.standard_normal(img.shape, dtype=np.float32)
        noise *= amount / 1000
        result = img + noise
        return np.clip(result, 0, 1)

    def extract_color_params(self, image: np.ndarray) -> ColorGradingParams:
        """
        从图像中提取调色参数特征
        用于"复刻"功能

        Args:
            image: 输入图像

        Returns:
            估计的调色参数
        """
        params = ColorGradingParams()

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        params.exposure = float(gray.mean()) / 127.5 - 1
        blue, _, red, _ = cv2.mean(image)
        params.temperature = 100 * (red - blue) / max(red + blue, 1)
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        params.saturation = float(hsv[:, :, 1].mean()) / 127.5
        params.contrast = float(np.clip(gray.std() / 64, 0.5, 2))

        return params
