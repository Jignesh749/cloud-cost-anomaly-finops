"""Replay a year of cloud spend: anomaly detection vs budget alerts, plus rightsizing savings."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .core import budget_alerts, daily_costs, detect, rightsizing, score


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--min-dollars", type=float, default=150.0, help="smallest daily excess worth an alert")
    ap.add_argument("--z", type=float, default=4.0)
    ap.add_argument("--out", default="reports")
    a = ap.parse_args(argv)

    df, truth = daily_costs()
    alerts = detect(df, a.min_dollars, a.z)
    # budgets set at the start of the year: first quarter's average month + 15% headroom
    q1 = df[df.date < "2026-04-01"].groupby("team").cost.sum() / 3
    budget = budget_alerts(df, q1 * 1.15)

    s_det = score(truth, alerts)
    s_bud = score(truth, budget.rename(columns={"date": "date"}), by_team=True)
    true_hits = alerts.merge(truth[["team", "service"]], on=["team", "service"])
    true_hits = true_hits[true_hits.apply(lambda r: r.date >= truth[(truth.team == r.team) & (truth.service == r.service)].start.iloc[0], axis=1)]
    inv = rightsizing()

    report = {
        "annual_spend_cad": round(df.cost.sum()), "series_monitored": int(df.groupby(["team", "service"]).ngroups),
        "anomaly_detector": {"alerts_total": len(alerts), "alerts_on_real_anomalies": len(true_hits),
                             "false_alerts": len(alerts) - len(true_hits),
                             "anomalies": s_det.to_dict(orient="records"), "total_wasted_cad": int(s_det.wasted_cad.sum())},
        "budget_alerts": {"anomalies": s_bud.to_dict(orient="records"), "total_wasted_cad": int(s_bud.wasted_cad.sum())},
        "rightsizing": {"instances": len(inv), "recommendations": inv.recommendation.str.split(" ").str[0].value_counts().to_dict(),
                        "monthly_saving_cad": round(inv.monthly_saving.sum()), "annual_saving_cad": round(inv.monthly_saving.sum() * 12)},
    }
    out = Path(a.out)
    out.mkdir(exist_ok=True)
    alerts.to_csv(out / "cost_alerts.csv", index=False)
    inv[inv.recommendation != "keep"].sort_values("monthly_saving", ascending=False).to_csv(out / "rightsizing.csv", index=False)
    (out / "report.json").write_text(json.dumps(report, indent=2, default=str))
    print(json.dumps(report, indent=2, default=str))


if __name__ == "__main__":
    main()
