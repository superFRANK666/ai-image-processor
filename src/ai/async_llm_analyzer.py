"""
异步LLM调色分析器
在后台线程中执行推理，避免阻塞UI
"""
from typing import Dict, Any, Optional, Callable
from PySide6.QtCore import QThread, Signal
import threading


class AsyncLLMAnalysisThread(QThread):
    """异步LLM分析线程"""

    # 信号：分析完成
    analysis_finished = Signal(dict)  # 返回分析结果
    # 信号：分析失败
    analysis_failed = Signal(str)  # 返回错误信息

    def __init__(self, llm_analyzer, description: str):
        super().__init__()
        self.llm_analyzer = llm_analyzer
        self.description = description
        self._stop_requested = False

    def run(self):
        """在后台线程中执行分析"""
        try:
            result = self.llm_analyzer.analyze(
                self.description, cancelled=lambda: self._stop_requested
            )
            if not self._stop_requested:
                self.analysis_finished.emit(result)
        except Exception as e:
            if not self._stop_requested:
                self.analysis_failed.emit(str(e))
    
    def request_stop(self):
        """请求线程停止"""
        self._stop_requested = True


class AsyncLLMColorAnalyzer:
    """异步LLM调色分析器包装器"""

    def __init__(self, llm_analyzer):
        """
        初始化异步分析器

        Args:
            llm_analyzer: 底层的LLM分析器实例（LocalLLMColorAnalyzer）
        """
        self.llm_analyzer = llm_analyzer
        self._current_thread: Optional[AsyncLLMAnalysisThread] = None
        self._lock = threading.Lock()

    @property
    def device(self):
        return self.llm_analyzer.device

    def unload(self):
        self.llm_analyzer.unload()

    def analyze_async(
        self,
        description: str,
        on_success: Optional[Callable[[Dict[str, Any]], None]] = None,
        on_error: Optional[Callable[[str], None]] = None
    ) -> AsyncLLMAnalysisThread:
        """
        异步分析用户描述

        Args:
            description: 用户描述
            on_success: 成功回调函数
            on_error: 错误回调函数

        Returns:
            分析线程对象
        """
        # 同一个模型只运行一次推理。调用方可以在任务结束后重新提交。
        with self._lock:
            if self._current_thread and self._current_thread.isRunning():
                raise RuntimeError("分析仍在进行，请稍后重试")
            thread = AsyncLLMAnalysisThread(self.llm_analyzer, description)
            if on_success:
                thread.analysis_finished.connect(on_success)
            if on_error:
                thread.analysis_failed.connect(on_error)
            self._current_thread = thread
            thread.start()
            return thread

    def analyze_sync(self, description: str, *, cancelled=None) -> Dict[str, Any]:
        """
        同步分析（阻塞调用，用于兼容旧代码）

        Args:
            description: 用户描述

        Returns:
            分析结果
        """
        if cancelled is None:
            return self.llm_analyzer.analyze(description)
        return self.llm_analyzer.analyze(description, cancelled=cancelled)

    def cancel_current(self):
        """取消当前正在进行的分析"""
        with self._lock:
            if self._current_thread and self._current_thread.isRunning():
                self._current_thread.request_stop()

    def is_busy(self) -> bool:
        """检查是否有分析正在进行"""
        with self._lock:
            return self._current_thread is not None and self._current_thread.isRunning()

