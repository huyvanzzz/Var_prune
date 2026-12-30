import importlib.util
from pathlib import Path

SCRIPT = Path(__file__).parent.parent / "kaggle" / "kaggle_probe.py"


def _probe():
    spec = importlib.util.spec_from_file_location("kaggle_probe", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_fastervar_schedule_matches_authors_script():
    # sample_fastervar.py: cfg = [cfg] * 14, then cfg[-2] = cfg[-1] = 0
    assert _probe().cfg_schedule(4.5, fastervar=True) == [4.5] * 12 + [0, 0]


def test_base_schedule_keeps_cfg_at_every_scale():
    assert _probe().cfg_schedule(4.5, fastervar=False) == [4.5] * 14


def test_ar_time_excludes_wrapped_stages():
    now = [0.0]

    class Part:
        def work(self, seconds):
            now[0] += seconds
            return "result"

    part = Part()
    timer = _probe().StageTimer(sync=lambda: None, clock=lambda: now[0])
    timer.wrap(part, "work", "vae")

    def whole():
        now[0] += 1.0
        return part.work(0.25)

    result, ms = timer.run(whole)
    assert result == "result"
    assert ms == {"vae": 250.0, "ar": 1000.0, "total": 1250.0}
