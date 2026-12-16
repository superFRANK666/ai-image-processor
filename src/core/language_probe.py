"""Run the verified Qwen weights directly, bypassing rules and style retrieval."""

from .model_status import measured


def probe_language(folder, expected, cancelled=lambda: False):
    from ..ai.local_llm_analyzer import LocalLLMColorAnalyzer

    def run():
        analyzer = LocalLLMColorAnalyzer(model_name=folder, device=expected, lazy=True)
        try:
            values = {}
            for key, text in (
                ("warm", "让照片色温偏暖，像金色的落日余晖"),
                ("cool", "把照片调成偏冷的蓝色冰川色调"),
            ):
                result = analyzer.analyze(text, cancelled=cancelled)
                values[key] = result["parameters"].get("temperature", 0)
            if not values["cool"] < 0 < values["warm"]:
                raise ValueError("Qwen 返回的色温方向与测试描述不符")
            if analyzer.model is not None:
                values["dtype"] = str(analyzer.model.dtype).removeprefix("torch.")
            return analyzer.device, values
        finally:
            analyzer.unload()

    return measured(expected, run)
