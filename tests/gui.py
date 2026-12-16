import time


def until(app, predicate):
    end = time.monotonic() + 6
    while not predicate():
        app.processEvents()
        time.sleep(0.005)
        assert time.monotonic() < end
