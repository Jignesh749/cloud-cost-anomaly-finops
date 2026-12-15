import numpy as np
import pandas as pd

from finops.core import daily_costs, detect, rightsizing, score


def _series(values, start="2026-01-01"):
    d = pd.date_range(start, periods=len(values), freq="D")
    return pd.DataFrame({"date": d, "team": "t", "service": "compute", "cost": values})


def test_detects_persistent_spike_after_two_days():
    rng = np.random.default_rng(0)
    v = 1000 * rng.lognormal(0, 0.04, 60)
    v[45:] += 800
    a = detect(_series(v))
    assert len(a) == 1 and a.date.iloc[0] == pd.Timestamp("2026-01-01") + pd.Timedelta(days=46)


def test_ignores_one_day_blip_and_small_dollars():
    rng = np.random.default_rng(1)
    v = 1000 * rng.lognormal(0, 0.04, 60)
    v[40] += 900                       # one-day blip
    assert detect(_series(v)).empty
    small = 100 * rng.lognormal(0, 0.04, 60)
    small[40:] *= 2                    # doubles, but only ~$100/day
    assert detect(_series(small)).empty


def test_full_year_catches_all_injected_anomalies():
    df, truth = daily_costs()
    s = score(truth, detect(df))
    assert s.detected_after_days.notna().all() and (s.detected_after_days <= 2).all()


def test_rightsizing_never_recommends_downsizing_busy_instances():
    inv = rightsizing()
    busy = inv[(inv.p95_cpu > 60) | (inv.p95_mem > 70)]
    assert (busy.recommendation == "keep").all()
    assert (inv.monthly_saving >= 0).all()
