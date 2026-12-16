"""
自然语言调色参数解析器
将用户的自然语言描述转换为具体的调色参数
"""
import logging
import re
from dataclasses import dataclass, field
from threading import RLock
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from ..core.runtime import models_enabled
from .encoders import load_encoder, unit_vectors


@dataclass
class ColorGradingParams:
    """调色参数数据类"""
    # 基础调整
    exposure: float = 0.0          # 曝光 [-2, 2]
    contrast: float = 1.0          # 对比度 [0.5, 2]
    highlights: float = 0.0        # 高光 [-100, 100]
    shadows: float = 0.0           # 阴影 [-100, 100]
    whites: float = 0.0            # 白色 [-100, 100]
    blacks: float = 0.0            # 黑色 [-100, 100]

    # 颜色调整
    temperature: float = 0.0       # 色温 [-100, 100] 负值偏蓝,正值偏黄
    tint: float = 0.0              # 色调 [-100, 100] 负值偏绿,正值偏品红
    vibrance: float = 0.0          # 自然饱和度 [-100, 100]
    saturation: float = 1.0        # 饱和度 [0, 2]

    # HSL调整
    hue_shift: float = 0.0         # 色相偏移 [-180, 180]

    # 分离色调
    split_tone_shadows: List[int] = field(default_factory=lambda: [0, 0, 0])
    split_tone_highlights: List[int] = field(default_factory=lambda: [255, 255, 255])
    split_tone_balance: float = 0.0  # [-100, 100]

    # 效果
    clarity: float = 0.0           # 清晰度 [-100, 100]
    dehaze: float = 0.0            # 去雾 [-100, 100]
    vignette: float = 0.0          # 暗角 [0, 100]
    grain: float = 0.0             # 颗粒 [0, 100]
    fade: float = 0.0              # 褪色 [0, 1]

    # 曲线 (可选的自定义曲线点)
    tone_curve: Optional[List[Tuple[int, int]]] = None

    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return {
            'exposure': self.exposure,
            'contrast': self.contrast,
            'highlights': self.highlights,
            'shadows': self.shadows,
            'whites': self.whites,
            'blacks': self.blacks,
            'temperature': self.temperature,
            'tint': self.tint,
            'vibrance': self.vibrance,
            'saturation': self.saturation,
            'hue_shift': self.hue_shift,
            'split_tone_shadows': self.split_tone_shadows,
            'split_tone_highlights': self.split_tone_highlights,
            'split_tone_balance': self.split_tone_balance,
            'clarity': self.clarity,
            'dehaze': self.dehaze,
            'vignette': self.vignette,
            'grain': self.grain,
            'fade': self.fade,
            'tone_curve': self.tone_curve
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'ColorGradingParams':
        """从字典创建"""
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})


class NLPColorParser:
    """
    自然语言调色解析器
    将用户的文字描述转换为调色参数
    """

    MIN_STYLE_COSINE = 0.55
    # 颜色关键词映射
    COLOR_KEYWORDS = {
        # 色调关键词
        '蓝调': {'temperature': -25, 'tint': -5, 'saturation': 1.1},
        '青蓝': {'temperature': -30, 'hue_shift': -15},
        '冷色': {'temperature': -20},
        '暖色': {'temperature': 25},
        '暖调': {'temperature': 20, 'saturation': 1.05},
        '金色': {'temperature': 35, 'saturation': 1.15},
        '橙调': {'temperature': 30, 'hue_shift': 15},
        '绿调': {'tint': -20, 'hue_shift': 60},
        '粉调': {'tint': 25, 'saturation': 0.95},
        '紫调': {'hue_shift': -30, 'tint': 15},

        # 风格关键词
        '黑白': {'saturation': 0.0},
        '复古': {'saturation': 0.85, 'contrast': 1.1, 'fade': 0.12, 'grain': 15},
        '怀旧': {'saturation': 0.8, 'temperature': 10, 'fade': 0.15, 'contrast': 0.95},
        '胶片': {'contrast': 1.15, 'saturation': 0.9, 'grain': 20, 'fade': 0.1},
        '电影': {'contrast': 1.2, 'saturation': 0.88, 'shadows': -10, 'highlights': -8},
        '电影感': {'contrast': 1.25, 'saturation': 0.85, 'blacks': 5},
        '日系': {'exposure': 0.08, 'contrast': 0.92, 'saturation': 0.82, 'highlights': 10},
        '清新': {'exposure': 0.1, 'saturation': 0.9, 'vibrance': 15, 'clarity': 10},
        '森系': {'temperature': -5, 'tint': -10, 'saturation': 0.95, 'vibrance': 20},
        '黑金': {'saturation': 0.6, 'contrast': 1.3, 'temperature': 15},
        '赛博朋克': {'contrast': 1.4, 'saturation': 1.3, 'vibrance': 30},
        'ins风': {'contrast': 1.1, 'saturation': 0.85, 'fade': 0.08},
        '港风': {'contrast': 1.2, 'saturation': 1.1, 'grain': 10},

        # 场景关键词
        '海边': {'temperature': -15, 'saturation': 1.1, 'vibrance': 15, 'dehaze': 10},
        '海滩': {'temperature': -10, 'saturation': 1.15, 'clarity': 15},
        '夕阳': {'temperature': 40, 'saturation': 1.2, 'vibrance': 20},
        '日落': {'temperature': 35, 'saturation': 1.15, 'highlights': -10},
        '夜景': {'contrast': 1.3, 'blacks': -10, 'highlights': -15},
        '城市夜景': {'contrast': 1.35, 'saturation': 1.1, 'clarity': 20},
        '森林': {'tint': -15, 'saturation': 1.1, 'vibrance': 25},
        '雪景': {'temperature': -10, 'exposure': 0.15, 'contrast': 1.1},
        '秋天': {'temperature': 20, 'saturation': 1.2, 'vibrance': 15},
        '春天': {'saturation': 1.1, 'vibrance': 20, 'clarity': 10},

        # 情绪关键词
        '明亮': {'exposure': 0.2, 'highlights': 15},
        '阴暗': {'exposure': -0.15, 'shadows': -20},
        '柔和': {'contrast': 0.9, 'clarity': -15},
        '锐利': {'contrast': 1.15, 'clarity': 30},
        '梦幻': {'contrast': 0.85, 'saturation': 0.9, 'fade': 0.2, 'clarity': -20},
        '通透': {'dehaze': 25, 'clarity': 20, 'vibrance': 10},
        '高级感': {'contrast': 1.1, 'saturation': 0.85, 'clarity': 15},
        '质感': {'clarity': 25, 'contrast': 1.1},
    }

    # 程度修饰词
    INTENSITY_MODIFIERS = {
        '很': 1.5,
        '非常': 1.8,
        '极其': 2.0,
        '稍微': 0.5,
        '略微': 0.6,
        '一点': 0.4,
        '些许': 0.5,
        '强烈': 1.7,
        '轻微': 0.4,
        '深': 1.3,
        '浅': 0.7,
        '淡': 0.6,
        '浓': 1.4,
    }

    # 动作关键词
    ACTION_KEYWORDS = {
        '增加': 1.0,
        '提高': 1.0,
        '提升': 1.0,
        '调高': 1.0,
        '加强': 1.2,
        '增强': 1.2,
        '减少': -1.0,
        '降低': -1.0,
        '调低': -1.0,
        '减弱': -0.8,
        '去除': -1.5,
    }

    # 参数关键词映射
    PARAM_KEYWORDS = {
        '曝光': 'exposure',
        '亮度': 'exposure',
        '对比度': 'contrast',
        '对比': 'contrast',
        '饱和度': 'saturation',
        '饱和': 'saturation',
        '色温': 'temperature',
        '色调': 'tint',
        '清晰度': 'clarity',
        '锐度': 'clarity',
        '去雾': 'dehaze',
        '暗角': 'vignette',
        '颗粒': 'grain',
        '噪点': 'grain',
        '高光': 'highlights',
        '阴影': 'shadows',
        '白色': 'whites',
        '黑色': 'blacks',
        '自然饱和度': 'vibrance',
        '鲜艳度': 'vibrance',
    }

    def __init__(
        self, use_llm: bool = True, llm_config: Optional[Dict[str, Any]] = None,
        *, require_llm=False, use_semantic=True,
    ):
        """Load no weights on construction. Explicit Qwen mode requires a verified model."""
        self._encoder_lock = RLock()
        self._text_encoder = None
        self._encoder_ready = not models_enabled() or not use_semantic
        self._style_cache = None
        self.use_llm = use_llm and models_enabled()
        self.require_llm = require_llm
        self.last_backend = "规则"
        self.llm_analyzer = None
        if require_llm and not self.use_llm:
            raise RuntimeError("本次启动已停用 AI 模型")
        if self.use_llm:
            self._init_llm_analyzer(llm_config or {})

    @property
    def text_encoder(self):
        # Rule-based commands should never need a 470 MB model.
        with self._encoder_lock:
            if not self._encoder_ready:
                self._init_text_encoder()
                self._encoder_ready = True
            return self._text_encoder

    @text_encoder.setter
    def text_encoder(self, value):
        with self._encoder_lock:
            self._text_encoder = value
            self._encoder_ready = True
            self._style_cache = None

    def _init_text_encoder(self):
        """初始化文本编码器用于语义理解"""
        try:
            from ..core.config import MODELS_DIR

            # 优先使用本地模型
            local_model_path = MODELS_DIR / "paraphrase-multilingual-MiniLM-L12-v2"
            if local_model_path.exists() and (local_model_path / "model.safetensors").exists():
                print(f"加载本地模型: {local_model_path}")
                self.text_encoder = load_encoder(str(local_model_path), local_files_only=True)
            else:
                self.text_encoder = None
        except Exception as e:
            print(f"警告: 无法加载文本编码器: {e}")
            self.text_encoder = None

    def _init_llm_analyzer(self, config):
        from .async_llm_analyzer import AsyncLLMColorAnalyzer
        from .local_llm_analyzer import LocalLLMColorAnalyzer, QWEN_REPO

        local = LocalLLMColorAnalyzer(
            model_name=config.get("model_name", QWEN_REPO),
            device=config.get("device", "auto"),
            quantization_config=config.get("quantization"),
            max_memory=config.get("max_memory"),
            offload_folder=config.get("offload_folder"),
            lazy=True,
            standard_only=self.require_llm,
        )
        self.llm_analyzer = AsyncLLMColorAnalyzer(local)

    def unload(self):
        """Release cached weights before switching mode or starting a diagnostic."""
        if self.llm_analyzer is not None:
            self.llm_analyzer.unload()
        self.text_encoder = None

    def _use_language_model(self, text):
        # Keep named, directional commands predictable without a large model
        # load in automatic mode. Explicit Qwen requests always run inference.
        return (
            self.use_llm and self.llm_analyzer is not None
            and (self.require_llm or not self._parse_adjustments(text))
        )

    def _language_result(self, result):
        from .local_llm_analyzer import checked_result

        result = checked_result(result)
        device = getattr(self.llm_analyzer, "device", None)
        self.last_backend = "Qwen 2.5" if self.require_llm else "本地语言模型"
        if isinstance(device, str):
            self.last_backend += f" / {device.upper()}"
        return ColorGradingParams.from_dict(result["parameters"])

    def _fallback(self, text, error):
        logging.getLogger(__name__).warning("本地语言模型未完成分析，改用本地匹配：%s", error)
        params = self._traditional_parse(text.lower().strip(), text)
        self.last_backend = f"语言模型不可用，已使用{self.last_backend}"
        return params

    def parse(
        self, text: str, reference_params: Optional[ColorGradingParams] = None,
        *, cancelled=None,
    ) -> ColorGradingParams:
        """Resolve one command, distinguishing a valid no-op from failed inference."""
        text_lower = text.lower().strip()
        if cancelled is not None and cancelled():
            raise InterruptedError()
        if reference_params and self._is_reference_request(text_lower):
            self.last_backend = "参考图"
            return self._merge_params(ColorGradingParams(), reference_params)
        if self._use_language_model(text_lower):
            try:
                if cancelled is None:
                    result = self.llm_analyzer.analyze_sync(text)
                else:
                    result = self.llm_analyzer.analyze_sync(text, cancelled=cancelled)
                return self._language_result(result)
            except InterruptedError:
                raise
            except Exception as exc:
                if self.require_llm:
                    raise
                return self._fallback(text, exc)
        return self._traditional_parse(text_lower, text)

    def parse_async(
        self,
        text: str,
        on_success: Callable[[ColorGradingParams], None],
        on_error: Optional[Callable[[str], None]] = None,
        reference_params: Optional[ColorGradingParams] = None,
    ):
        """Share validation and fallback semantics with the desktop worker."""
        text_lower = text.lower().strip()
        if (reference_params and self._is_reference_request(text_lower)) or not self._use_language_model(text_lower):
            on_success(self.parse(text, reference_params))
            return

        def failed(message):
            if self.require_llm:
                if on_error:
                    on_error(str(message))
                else:
                    logging.getLogger(__name__).warning("语言模型分析失败：%s", message)
                return
            on_success(self._fallback(text, message))

        def finished(result):
            try:
                params = self._language_result(result)
            except (ValueError, TypeError) as exc:
                failed(exc)
                return
            on_success(params)

        return self.llm_analyzer.analyze_async(text, on_success=finished, on_error=failed)

    def _traditional_parse(self, text_lower: str, original_text: str) -> ColorGradingParams:
        """传统的关键词和语义匹配解析"""
        params = ColorGradingParams()
        self.last_backend = "规则"

        style = self._parse_style_keywords(text_lower)
        adjustments = self._parse_adjustments(text_lower)
        if not style and not adjustments:
            style = self._semantic_style_match(text_lower)
            if style:
                self.last_backend = "MiniLM"
        params = self._merge_params(params, style)
        params = self._intelligent_inference(original_text, params)
        params = self._apply_intensity_modifiers(text_lower, params)
        # An explicit direction takes precedence over an inferred style.
        params = self._merge_params(params, adjustments)

        return params


    def _style_scores(self, text: str) -> List[Tuple[str, float]]:
        """Return cosine scores and cache only the fixed style vocabulary."""
        if not text.strip() or not self.COLOR_KEYWORDS:
            return []
        try:
            with self._encoder_lock:
                encoder = self.text_encoder
                if encoder is None:
                    return []
                names = tuple(self.COLOR_KEYWORDS)
                if self._style_cache is None or self._style_cache[0] != names:
                    vectors = unit_vectors(encoder, list(names), (len(names), None))
                    self._style_cache = (names, vectors)
                vectors = self._style_cache[1]
                query = unit_vectors(encoder, [text], (1, vectors.shape[1]))[0]
                scores = np.clip(np.einsum("ij,j->i", vectors, query), -1.0, 1.0)
            return [(names[i], float(scores[i])) for i in np.argsort(-scores, kind="stable")]
        except Exception as exc:
            logging.getLogger(__name__).warning("语义匹配失败，保留关键词结果 %s", exc)
            return []

    def _semantic_style_match(self, text: str) -> Dict[str, Any]:
        scores = self._style_scores(text)
        if scores and scores[0][1] >= self.MIN_STYLE_COSINE:
            return self.COLOR_KEYWORDS[scores[0][0]].copy()
        return {}

    def _intelligent_inference(self, text: str, params: ColorGradingParams) -> ColorGradingParams:
        """
        智能推断调色参数
        支持否定词检测，避免误解用户意图
        """
        text_lower = text.lower()
        
        # 否定词列表
        negation_words = ['不', '别', '勿', '不要', '不用', '无需', '别太', '不能太', '避免']
        
        # 检测是否有否定词（检查否定词周围的上下文）
        def has_negation_near(keyword: str, text: str) -> bool:
            """检测关键词附近是否有否定词"""
            pos = text.find(keyword)
            if pos == -1:
                return False
            # 检查关键词前5个字符内是否有否定词
            start = max(0, pos - 5)
            context = text[start:pos + len(keyword) + 2]
            return any(neg in context for neg in negation_words)
        
        # 亮度相关词汇
        brightness_pos = ['亮', '明亮', '提亮', '光亮']
        brightness_neg = ['暗', '阴暗', '压暗', '昏暗']
        # Vignetting affects the corners only.
        text_lower = text_lower.replace("暗角", "")
        
        if any(w in text_lower for w in brightness_pos):
            # 检查是否有否定
            is_negated = any(has_negation_near(w, text_lower) for w in brightness_pos if w in text_lower)
            params.exposure = -0.2 if is_negated else 0.3
            
        if any(w in text_lower for w in brightness_neg):
            is_negated = any(has_negation_near(w, text_lower) for w in brightness_neg if w in text_lower)
            params.exposure = 0.3 if is_negated else -0.2
            
        # 色温相关词汇
        cool_words = ['冷', '冷色', '蓝', '清冷', '冰冷']
        warm_words = ['暖', '暖色', '温暖', '黄', '金黄']
        
        if any(w in text_lower for w in cool_words):
            is_negated = any(has_negation_near(w, text_lower) for w in cool_words if w in text_lower)
            params.temperature = 25 if is_negated else -25
            
        if any(w in text_lower for w in warm_words):
            is_negated = any(has_negation_near(w, text_lower) for w in warm_words if w in text_lower)
            params.temperature = -25 if is_negated else 25
            
        # 对比度相关
        high_contrast = ['对比', '层次', '立体']
        low_contrast = ['柔和', '柔软', '温柔']
        
        if any(w in text_lower for w in high_contrast):
            is_negated = any(has_negation_near(w, text_lower) for w in high_contrast if w in text_lower)
            params.contrast = 0.9 if is_negated else 1.2
            
        if any(w in text_lower for w in low_contrast):
            is_negated = any(has_negation_near(w, text_lower) for w in low_contrast if w in text_lower)
            params.contrast = 1.2 if is_negated else 0.9
            
        # 饱和度相关
        vivid_words = ['鲜艳', '色彩', '彩色', '艳丽']
        dull_words = ['淡', '素', '灰']
        
        if any(w in text_lower for w in vivid_words):
            is_negated = any(has_negation_near(w, text_lower) for w in vivid_words if w in text_lower)
            if is_negated:
                params.saturation = 0.7
            else:
                params.saturation = 1.3
                params.vibrance = 20
                
        if any(w in text_lower for w in dull_words):
            is_negated = any(has_negation_near(w, text_lower) for w in dull_words if w in text_lower)
            if is_negated:
                params.saturation = 1.3
                params.vibrance = 20
            else:
                params.saturation = 0.7
            
        # 清晰度相关
        sharp_words = ['清晰', '锐利', '锐化']
        soft_words = ['朦胧', '模糊', '梦幻']
        
        if any(w in text_lower for w in sharp_words):
            is_negated = any(has_negation_near(w, text_lower) for w in sharp_words if w in text_lower)
            params.clarity = -20 if is_negated else 25
            
        if any(w in text_lower for w in soft_words):
            is_negated = any(has_negation_near(w, text_lower) for w in soft_words if w in text_lower)
            if is_negated:
                params.clarity = 25
            else:
                params.clarity = -20
                params.fade = 0.1
                
        return params


    def _is_reference_request(self, text: str) -> bool:
        """检测是否是参考/复刻类请求"""
        reference_keywords = ['复刻', '参考', '像', '类似', '风格', '那种', '同样']
        return any(kw in text for kw in reference_keywords)

    def _parse_style_keywords(self, text: str) -> Dict[str, Any]:
        """解析风格关键词"""
        params = {}

        for keyword, values in self.COLOR_KEYWORDS.items():
            if keyword in text:
                for key, value in values.items():
                    if key not in params:
                        params[key] = value
                    else:
                        # 混合多个风格的参数
                        if isinstance(value, (int, float)):
                            params[key] = (params[key] + value) / 2

        return params

    def _parse_adjustments(self, text: str) -> Dict[str, Any]:
        """Keep each action local to its parameters. Prefer longer names."""
        params = {}
        actions = "|".join(map(re.escape, self.ACTION_KEYWORDS))
        names = "|".join(map(re.escape, sorted(self.PARAM_KEYWORDS, key=len, reverse=True)))
        tokens = re.compile(f"({actions})|({names})")
        for clause in re.split(r"[，,。；;！!\n]", text):
            pieces = list(tokens.finditer(clause))
            direction = None
            for index, token in enumerate(pieces):
                if token[1]:
                    direction = token
                    continue
                action = direction
                if action is None and index + 1 < len(pieces) and pieces[index + 1][1]:
                    action = pieces[index + 1]
                if action is None:
                    continue
                field = self.PARAM_KEYWORDS[token[2]]
                factor = self.ACTION_KEYWORDS[action[1]] * self._intensity(clause)
                if re.search(r"(?:不|不要|别|勿|无需|避免)\s*$", clause[:action.start()]):
                    factor = 0.0
                if field == "exposure":
                    params[field] = 0.3 * factor
                elif field in ("contrast", "saturation"):
                    params[field] = 1.0 + 0.2 * factor
                elif field in ("vignette", "grain"):
                    params[field] = max(0, 20 * factor)
                else:
                    params[field] = 25 * factor
        return params

    def _intensity(self, text):
        for modifier, value in self.INTENSITY_MODIFIERS.items():
            if modifier in text:
                return value
        return 1.0

    def _apply_intensity_modifiers(self, text: str, params: ColorGradingParams) -> ColorGradingParams:
        """应用程度修饰词"""
        intensity = self._intensity(text)
        if intensity != 1.0:
            # 对数值类参数应用强度调整
            params.exposure *= intensity
            params.contrast = 1.0 + (params.contrast - 1.0) * intensity
            params.saturation = max(0.0, 1.0 + (params.saturation - 1.0) * intensity)
            params.temperature *= intensity
            params.tint *= intensity
            params.vibrance *= intensity
            params.clarity *= intensity
            params.dehaze *= intensity
            params.highlights *= intensity
            params.shadows *= intensity

        return params

    def _merge_params(self, base: ColorGradingParams,
                      updates: [Dict[str, Any], ColorGradingParams]) -> ColorGradingParams:
        """合并参数"""
        if isinstance(updates, ColorGradingParams):
            updates = updates.to_dict()

        base_dict = base.to_dict()
        for key, value in updates.items():
            if key in base_dict and value is not None:
                base_dict[key] = value

        return ColorGradingParams.from_dict(base_dict)

    def get_style_suggestions(self, text: str) -> List[str]:
        """根据输入文本获取风格建议"""
        suggestions = []

        # 基于关键词匹配
        for keyword in self.COLOR_KEYWORDS.keys():
            if any(char in text for char in keyword):
                suggestions.append(keyword)

        if len(suggestions) < 5:
            for name, score in self._style_scores(text):
                if score >= self.MIN_STYLE_COSINE and name not in suggestions:
                    suggestions.append(name)
                if len(suggestions) == 5:
                    break

        return suggestions[:5]
