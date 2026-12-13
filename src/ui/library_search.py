"""One background search at a time across modal library views."""

from PySide6.QtCore import QObject, QRunnable, QThreadPool, Qt, Signal, Slot

_pool = QThreadPool()
_pool.setMaxThreadCount(1)


class _Result(QObject):
    finished = Signal(int, object, str)


class _Search(QRunnable):
    def __init__(self, db, query, limit, generation):
        super().__init__()
        self.result = _Result()
        self.db = db
        self.query = query
        self.limit = limit
        self.generation = generation
        self.cancelled = False

    def run(self):
        if self.cancelled:
            return
        try:
            rows = self.db.search_by_text(self.query, top_k=self.limit)
        except Exception as exc:
            self.result.finished.emit(
                self.generation, [], str(exc) or type(exc).__name__
            )
        else:
            self.result.finished.emit(self.generation, rows, "")


class LibrarySearch(QObject):
    completed = Signal(object)
    failed = Signal(str)

    def __init__(self, dialog):
        super().__init__(dialog)
        self.generation = 0
        self.job = None
        dialog.finished.connect(self.cancel)

    def cancel(self):
        self.generation += 1
        if self.job:
            self.job.cancelled = True
            self.job = None

    def start(self, db, query, limit):
        self.cancel()
        self.job = _Search(db, query, limit, self.generation)
        self.job.result.finished.connect(self._receive, Qt.QueuedConnection)
        _pool.start(self.job)

    @Slot(int, object, str)
    def _receive(self, generation, rows, error):
        if generation != self.generation:
            return
        self.job = None
        if error:
            self.failed.emit(error)
        else:
            self.completed.emit(rows)
