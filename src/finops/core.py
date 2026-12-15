"""Synthetic cloud bill, anomaly detection, budget-alert baseline and savings recommendations."""
from __future__ import annotations

import numpy as np
import pandas as pd

SERVICES = {"compute": 2600, "storage": 900, "database": 1400, "data_transfer": 350, "kubernetes": 1800, "ml_gpu": 700, "logging": 300}
TEAMS = ["checkout", "search", "data-platform", "ml", "internal-tools"]
ANOMALIES = [
    ("runaway_gpu_training", "ml", "ml_gpu", 3.5),            # a training job left running
    ("forgotten_dev_cluster", "internal-tools", "kubernetes", 0.9),
    ("egress_spike", "search", "data_transfer", 4.0),          # a misrouted backup copying cross-region
    ("debug_logging_left_on", "checkout", "logging", 2.5),
    ("autoscaling_misconfig", "checkout", "compute", 0.8),
    ("orphaned_snapshots", "data-platform", "storage", 0.6),
]


def daily_costs(days: int = 365, seed: int = 8) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Daily cost per (team, service). Weekday cycles, steady growth, month-end batch jobs,
    noise, and six injected anomalies that persist until someone notices."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2026-01-01", periods=days, freq="D")
    rows = []
    shares = rng.dirichlet(np.ones(len(TEAMS)) * 2, len(SERVICES))
    for (svc, base), share in zip(SERVICES.items(), shares):
        for team, s in zip(TEAMS, share):
            level = base * s * 5
            for i, d in enumerate(dates):
                wk = 0.82 if d.dayofweek >= 5 and svc in ("compute", "kubernetes", "database") else 1.0
                month_end = 1.25 if d.day >= 28 and svc in ("database", "data_transfer") else 1.0
                cost = level * (1 + 0.0012 * i) * wk * month_end * rng.lognormal(0, 0.06)
                rows.append({"date": d, "team": team, "service": svc, "cost": cost})
    df = pd.DataFrame(rows)
    truth = []
    for k, (name, team, svc, mult) in enumerate(ANOMALIES):
        start = 60 + k * 45 + int(rng.integers(0, 15))
        m = (df.team == team) & (df.service == svc) & (df.date >= dates[start])
        level = df.loc[m, "cost"].iloc[:7].mean()
        df.loc[m, "cost"] += level * mult * rng.lognormal(0, 0.05, m.sum())
        truth.append({"anomaly": name, "team": team, "service": svc, "start": dates[start], "extra_per_day": level * mult})
    df["cost"] = df.cost.round(2)
    return df, pd.DataFrame(truth)


def detect(df: pd.DataFrame, min_dollars: float = 150.0, z: float = 4.0, window: int = 28, persist: int = 2,
           spread_floor: float = 0.08) -> pd.DataFrame:
    """Per (team, service): compare each day with the same weekday over the trailing window
    (median, with a robust spread floor). Alert only when the excess is statistically unusual,
    worth a person's time (>= min_dollars/day) and persists for `persist` consecutive days
    (real leaks persist; one-day blips are noise). Each series alerts once per episode."""
    alerts = []
    for (team, svc), g in df.groupby(["team", "service"]):
        g = g.sort_values("date").reset_index(drop=True)
        active, streak = False, 0
        for i in range(window, len(g)):
            hist = g.iloc[i - window:i]
            same = hist[hist.date.dt.dayofweek == g.date[i].dayofweek].cost
            med = same.median()
            spread = max(1.4826 * (same - med).abs().median(), spread_floor * med)
            dom = g.date[i].day
            expected = med * (1.25 if dom >= 28 and svc in ("database", "data_transfer") and g.date[i - 7].day < 28 else 1.0)
            excess = g.cost[i] - expected
            unusual = excess / spread > z and excess >= min_dollars
            streak = streak + 1 if unusual else 0
            if unusual and streak >= persist:
                if not active:
                    alerts.append({"date": g.date[i], "team": team, "service": svc, "expected": round(expected, 2),
                                   "actual": g.cost[i], "excess_per_day": round(excess, 2)})
                active = True
            elif excess / spread < z / 2:
                active = False
    return pd.DataFrame(alerts)


def budget_alerts(df: pd.DataFrame, monthly_budget_by_team: pd.Series, threshold: float = 1.0) -> pd.DataFrame:
    """What most teams have: an email when the team's month-to-date spend passes its budget."""
    d = df.groupby(["team", "date"]).cost.sum().reset_index()
    d["month"] = d.date.dt.to_period("M")
    d["mtd"] = d.groupby(["team", "month"]).cost.cumsum()
    d = d.merge(monthly_budget_by_team.rename("budget"), left_on="team", right_index=True)
    hit = d[d.mtd > d.budget * threshold]
    return hit.groupby(["team", "month"]).date.min().reset_index()


def score(truth: pd.DataFrame, alerts: pd.DataFrame, by_team: bool = False, horizon_days: int = 365) -> pd.DataFrame:
    """For each injected anomaly: days until first matching alert and dollars wasted until then
    (assume it is fixed 2 days after the alert)."""
    rows = []
    end = truth.start.max() + pd.Timedelta(days=horizon_days)
    for t in truth.itertuples():
        m = alerts.team == t.team
        if not by_team:
            m &= alerts.service == t.service
        hits = alerts[m & (alerts.date >= t.start)].date
        if len(hits):
            delay = (hits.min() - t.start).days
        else:
            delay = None
        leak_days = (delay + 2) if delay is not None else 60   # undetected: assume found at next quarterly review
        rows.append({"anomaly": t.anomaly, "detected_after_days": delay, "wasted_cad": round(t.extra_per_day * leak_days)})
    return pd.DataFrame(rows)


def rightsizing(n: int = 400, seed: int = 9) -> pd.DataFrame:
    """Instance inventory with 14-day utilisation; recommend one size down when p95 CPU and memory
    stay low, and flag idle resources. Savings use on-demand prices (illustrative)."""
    rng = np.random.default_rng(seed)
    sizes = {"large": 0.19, "xlarge": 0.38, "2xlarge": 0.77, "4xlarge": 1.54}
    order = list(sizes)
    size = rng.choice(order, n, p=[0.35, 0.35, 0.2, 0.1])
    p95_cpu = np.clip(rng.beta(2, 4, n) * 100, 1, 100)
    p95_mem = np.clip(rng.beta(2.5, 3, n) * 100, 1, 100)
    idle = rng.random(n) < 0.06
    p95_cpu[idle], p95_mem[idle] = rng.uniform(0, 3, idle.sum()), rng.uniform(2, 8, idle.sum())
    inv = pd.DataFrame({"instance": [f"i-{i:05x}" for i in range(n)], "team": rng.choice(TEAMS, n), "size": size,
                        "hourly": [sizes[s] for s in size], "p95_cpu": p95_cpu.round(1), "p95_mem": p95_mem.round(1)})
    rec, save = [], []
    for r in inv.itertuples():
        if r.p95_cpu < 5 and r.p95_mem < 10:
            rec.append("stop or delete (idle)")
            save.append(r.hourly * 730)
        elif r.p95_cpu < 35 and r.p95_mem < 45 and r.size != "large":
            smaller = order[order.index(r.size) - 1]
            rec.append(f"downsize to {smaller}")
            save.append((r.hourly - sizes[smaller]) * 730)
        else:
            rec.append("keep")
            save.append(0.0)
    inv["recommendation"], inv["monthly_saving"] = rec, np.round(save, 2)
    return inv
