"""Read and write FOCUS (FinOps Open Cost and Usage Specification) cost-and-usage data.

AWS, Azure, GCP and Oracle now publish billing exports in FOCUS columns, so the detector can
run on any of them through one adapter instead of one parser per cloud. Only standard FOCUS
columns are used (no provider ``x_`` extensions):

    ChargePeriodStart, ChargeCategory, EffectiveCost / BilledCost, BillingCurrency,
    ServiceName, ServiceCategory, SubAccountId, Tags

Two choices matter for anomaly detection and are made explicit here:

* **Cost column.** ``EffectiveCost`` (amortized: upfront commitment purchases spread over the
  usage they cover) is the default. ``BilledCost`` puts a whole reserved-instance or
  savings-plan purchase on one day, which looks exactly like a leak.
* **Charge category.** Only ``Usage`` rows are monitored by default. ``Purchase``, ``Tax``,
  ``Credit`` and ``Adjustment`` rows are real money but not consumption, and a credit or a
  quarterly tax line should not page an engineer.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

SERVICE_CATEGORY = {
    "compute": "Compute", "storage": "Storage", "database": "Databases", "data_transfer": "Networking",
    "kubernetes": "Compute", "ml_gpu": "AI and Machine Learning", "logging": "Management and Governance",
}
REQUIRED = ["ChargePeriodStart", "ChargeCategory", "ServiceName"]


def _tag(value, key: str):
    if isinstance(value, dict):
        return value.get(key)
    if isinstance(value, str) and value.strip():
        try:
            return json.loads(value).get(key)
        except (ValueError, AttributeError):
            return None
    return None


def from_focus(focus: pd.DataFrame, team_tag: str = "team", cost_column: str = "EffectiveCost",
               categories: tuple[str, ...] = ("Usage",), currency: str | None = None) -> pd.DataFrame:
    """FOCUS rows (hourly or daily) -> the detector's daily ``date, team, service, cost`` frame.

    Team comes from the ``team_tag`` key of the ``Tags`` JSON object, falling back to
    ``SubAccountId`` and then ``"untagged"`` so unallocated spend is still watched.
    A file with several billing currencies is refused unless ``currency`` picks one: summing
    CAD and USD (or cloud credits, which FOCUS 1.5 says need not carry an ISO code) silently
    corrupts every baseline.
    """
    missing = [c for c in REQUIRED + [cost_column] if c not in focus.columns]
    if missing:
        raise ValueError(f"not a FOCUS cost-and-usage frame, missing columns: {missing}")
    f = focus[focus.ChargeCategory.isin(categories)].copy()
    if "BillingCurrency" in f.columns:
        if currency is not None:
            f = f[f.BillingCurrency == currency]
        elif f.BillingCurrency.nunique(dropna=False) > 1:
            raise ValueError(f"several billing currencies {sorted(map(str, f.BillingCurrency.unique()))}; pass currency=")
    team = f["Tags"].map(lambda t: _tag(t, team_tag)) if "Tags" in f.columns else pd.Series(None, index=f.index)
    if "SubAccountId" in f.columns:
        team = team.fillna(f["SubAccountId"])
    f["team"] = team.fillna("untagged").astype(str)
    f["date"] = pd.to_datetime(f.ChargePeriodStart, utc=True).dt.tz_localize(None).dt.floor("D")
    f["service"] = f.ServiceName.astype(str)
    f["cost"] = pd.to_numeric(f[cost_column], errors="coerce").fillna(0.0)
    s = f.groupby(["team", "service", "date"]).cost.sum()
    if s.empty:
        return pd.DataFrame(columns=["date", "team", "service", "cost"])
    # A series with no charge on a day is a zero-cost day, not a missing one.
    days = pd.date_range(f.date.min(), f.date.max(), freq="D")
    idx = pd.MultiIndex.from_tuples([(t, sv, d) for t, sv in s.index.droplevel("date").unique() for d in days],
                                    names=["team", "service", "date"])
    out = s.reindex(idx, fill_value=0.0).round(2).reset_index()
    return out[["date", "team", "service", "cost"]]


def to_focus(df: pd.DataFrame, currency: str = "CAD", provider: str = "SyntheticCloud") -> pd.DataFrame:
    """The synthetic daily bill written as FOCUS Usage rows (one row per team, service, day)."""
    start = pd.to_datetime(df.date).dt.tz_localize("UTC")
    return pd.DataFrame({
        "ChargePeriodStart": start, "ChargePeriodEnd": start + pd.Timedelta(days=1),
        "ChargeCategory": "Usage", "ChargeClass": None, "ProviderName": provider,
        "ServiceName": df.service.values, "ServiceCategory": df.service.map(SERVICE_CATEGORY).values,
        "SubAccountId": "acct-" + df.team.values, "BilledCost": df.cost.values, "EffectiveCost": df.cost.values,
        "BillingCurrency": currency, "Tags": [json.dumps({"team": t}) for t in df.team],
    })


def add_commitment_purchases(focus: pd.DataFrame, seed: int = 3) -> pd.DataFrame:
    """Make the synthetic FOCUS bill look like a real one: each team buys a one-year, all-upfront
    compute commitment on a random day. From that day the covered Usage rows show
    ``BilledCost = 0`` (prepaid) while ``EffectiveCost`` keeps the amortized cost, and a single
    ``Purchase`` row carries the upfront payment. Monthly tax rows are added too."""
    rng = np.random.default_rng(seed)
    f = focus.copy()
    extra = []
    for team in sorted(f.SubAccountId.unique()):
        m = (f.SubAccountId == team) & (f.ServiceName == "compute")
        days = f.loc[m, "ChargePeriodStart"].sort_values()
        buy = days.iloc[int(rng.integers(90, 240))]
        covered = m & (f.ChargePeriodStart >= buy)
        daily = f.loc[m & (f.ChargePeriodStart < buy), "EffectiveCost"].tail(28).mean() * 0.7  # 70% coverage
        f.loc[covered, "BilledCost"] = (f.loc[covered, "EffectiveCost"] - daily).clip(lower=0).round(2)
        extra.append({"ChargePeriodStart": buy, "ChargePeriodEnd": buy + pd.Timedelta(days=365),
                      "ChargeCategory": "Purchase", "ServiceName": "compute", "SubAccountId": team,
                      "BilledCost": round(daily * 365, 2), "EffectiveCost": 0.0,
                      "Tags": f.loc[m, "Tags"].iloc[0]})
    months = pd.to_datetime(f.ChargePeriodStart).dt.tz_localize(None).dt.to_period("M")
    for (team, month), g in f.groupby([f.SubAccountId, months]):
        when = month.to_timestamp(how="end").normalize().tz_localize("UTC")
        extra.append({"ChargePeriodStart": when, "ChargePeriodEnd": when + pd.Timedelta(days=1),
                      "ChargeCategory": "Tax", "ServiceName": "compute", "SubAccountId": team,
                      "BilledCost": round(g.BilledCost.sum() * 0.13, 2), "EffectiveCost": round(g.EffectiveCost.sum() * 0.13, 2),
                      "Tags": g.Tags.iloc[0]})
    extra = pd.DataFrame(extra).assign(BillingCurrency=f.BillingCurrency.iloc[0], ProviderName=f.ProviderName.iloc[0])
    return pd.concat([f, extra], ignore_index=True)


def read_focus(path: str | Path) -> pd.DataFrame:
    """Load a FOCUS export from CSV (optionally gzipped) or Parquet."""
    p = Path(path)
    if p.suffix == ".parquet":
        return pd.read_parquet(p)
    return pd.read_csv(p)
