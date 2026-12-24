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


# --- FOCUS input -----------------------------------------------------------------------------
import json

import pytest

from finops.focus import add_commitment_purchases, from_focus, to_focus


def test_focus_round_trip_gives_identical_alerts():
    df, truth = daily_costs()
    back = from_focus(to_focus(df))
    back["team"] = back.team.str.replace("acct-", "", regex=False)
    pd.testing.assert_frame_equal(detect(back).reset_index(drop=True), detect(df).reset_index(drop=True))


def test_focus_hourly_rows_aggregate_to_days_and_untagged_is_kept():
    hours = pd.date_range("2026-03-01", periods=48, freq="h", tz="UTC")
    f = pd.DataFrame({"ChargePeriodStart": hours, "ChargeCategory": "Usage", "ServiceName": "compute",
                      "EffectiveCost": 1.0, "BillingCurrency": "USD",
                      "Tags": [json.dumps({"team": "ml"}) if i % 2 else None for i in range(48)]})
    d = from_focus(f)
    assert set(d.team) == {"ml", "untagged"} and len(d) == 4 and (d.cost == 12.0).all()


def test_focus_skips_purchase_tax_and_credit_rows():
    f = pd.DataFrame({"ChargePeriodStart": ["2026-03-01"] * 4, "ServiceName": "compute",
                      "ChargeCategory": ["Usage", "Purchase", "Tax", "Credit"],
                      "EffectiveCost": [100.0, 0.0, 13.0, -50.0], "Tags": [json.dumps({"team": "a"})] * 4})
    assert from_focus(f).cost.tolist() == [100.0]


def test_focus_refuses_mixed_currencies_unless_one_is_chosen():
    f = pd.DataFrame({"ChargePeriodStart": ["2026-03-01", "2026-03-01"], "ChargeCategory": "Usage",
                      "ServiceName": "compute", "EffectiveCost": [10.0, 99.0], "BillingCurrency": ["CAD", "USD"]})
    with pytest.raises(ValueError, match="currencies"):
        from_focus(f)
    assert from_focus(f, currency="CAD").cost.tolist() == [10.0]


def test_upfront_commitment_is_not_a_leak_on_effective_cost():
    df, truth = daily_costs()
    real = add_commitment_purchases(to_focus(df))
    assert (real.ChargeCategory == "Purchase").sum() == 5
    d = from_focus(real)                        # defaults: EffectiveCost, Usage rows only
    d["team"] = d.team.str.replace("acct-", "", regex=False)
    alerts = detect(d)
    hits = alerts.merge(truth[["team", "service", "start"]], on=["team", "service"])
    assert len(alerts) == len(hits[hits.date >= hits.start]) == len(truth)
