import time

NUM_SCALES = 14


def cfg_schedule(cfg, fastervar):
    schedule = [cfg] * NUM_SCALES
    if fastervar:
        schedule[-2:] = [0, 0]  # hardcoded in the authors' sample_fastervar.py
    return schedule


class StageTimer:
    """Splits one call into named inner stages; whatever is left is the AR loop."""

    def __init__(self, sync, clock=time.perf_counter):
        self.sync, self.clock, self.stages = sync, clock, {}

    def _timed(self, fn, *args, **kwargs):
        self.sync()
        start = self.clock()
        result = fn(*args, **kwargs)
        self.sync()
        return result, (self.clock() - start) * 1000

    def wrap(self, obj, method, name):
        original = getattr(obj, method)

        def wrapper(*args, **kwargs):
            result, ms = self._timed(original, *args, **kwargs)
            self.stages[name] = self.stages.get(name, 0.0) + ms
            return result

        setattr(obj, method, wrapper)

    def run(self, fn, *args, **kwargs):
        self.stages = {}
        result, total = self._timed(fn, *args, **kwargs)
        return result, {**self.stages, "ar": total - sum(self.stages.values()), "total": total}
