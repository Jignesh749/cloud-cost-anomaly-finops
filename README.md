# Cloud Cost Anomaly Detection & Savings (FinOps)

Watches a company's daily cloud bill per team and service, flags cost leaks **the day after they start** (a runaway GPU job, a forgotten dev cluster, a misrouted backup copying data across regions), and finds rightsizing and idle-resource savings in the instance inventory.

## The problem

Cloud bills are one of the fastest-growing costs in tech, banking and retail, and much of the waste comes from small mistakes nobody notices for weeks. Most teams' only safety net is a **monthly budget alert**: an email when month-to-date spend passes the budget. By then a runaway job has often been burning money for three weeks. FinOps teams need alerts that are fast, tied to a team and service, and quiet enough that people don't mute them.

## Approach

| Part | Detail |
|---|---|
| Bill | One year of daily cost for 5 teams × 7 services (35 series, ≈ $18.9M/yr): weekday cycles, steady growth, month-end batch jobs, noise, and **6 injected leaks** that persist until fixed |
| Detector | Per series: same-weekday median over the trailing 4 weeks with a robust spread. An alert needs the excess to be **unusual, ≥ $150/day, and present 2 days in a row**, then fires once per episode, naming the team and service |
| Baseline | Team budget alerts (Q1 average + 15% headroom), the usual setup in cloud consoles |
| Scoring | Days from leak start to first alert, and dollars wasted (assuming a fix 2 days after the alert; undetected leaks found at a 60-day review) |
| Rightsizing | 400 instances with 14-day p95 CPU and memory: idle → stop/delete; low use → one size down |

## Results

| Leak | Budget alert: days to detect | **Detector: days to detect** |
|---|---|---|
| Runaway GPU training job | 25 | **1** |
| Forgotten dev Kubernetes cluster | 31 | **1** |
| Cross-region egress spike | 23 | **1** |
| Debug logging left on | 2 | **1** |
| Autoscaling misconfiguration | 20 | **1** |
| Orphaned storage snapshots | 10 | **1** |
| **Money wasted before the fix** | **$153,641** | **$20,858** |

- **Same leaks, 86% less money wasted**, with **zero false alerts** across 35 series and a full year.
- That quietness came from one design change. The first version alerted on any single unusual day and produced **36 false alerts** (ordinary noise against only four same-weekday data points). Requiring two consecutive unusual days removed every false alert, at the cost of one day of detection delay. A unit test pins this behaviour.
- **Rightsizing:** 22 idle instances to stop and 68 to downsize, worth **≈ $27.7k a month ($332k a year)**. Ranked list in `reports/rightsizing.csv`.

Limitations: leaks smaller than about $150/day or under ~25% of a series' normal cost are deliberately not alerted, and should be caught by monthly showback reports instead. Prices in the rightsizing model are illustrative on-demand rates. Reserved and savings-plan coverage would change the dollar figures.

## Run it

```bash
pip install -e ".[dev]"
cloud-cost-anomaly-finops --min-dollars 150 --z 4
pytest -q
```

## In production: FOCUS input

AWS, Azure, Google Cloud and Oracle all export billing in **FOCUS** (the FinOps Foundation's open cost-and-usage format), so the detector reads FOCUS directly instead of needing one parser per cloud:

```bash
cloud-cost-anomaly-finops --focus focus_export.parquet --team-tag team      # or a .csv
cloud-cost-anomaly-finops --export-focus focus_demo.csv                     # write the synthetic bill as FOCUS to try it
```

`finops.focus.from_focus` uses only standard columns (`ChargePeriodStart`, `ChargeCategory`, `EffectiveCost`/`BilledCost`, `BillingCurrency`, `ServiceName`, `SubAccountId`, `Tags`) and makes three choices explicit:

| Choice | Default | Why |
|---|---|---|
| Cost column | `EffectiveCost` (amortized) | `BilledCost` puts a whole upfront commitment on the purchase day and zeroes the usage it covers |
| Rows monitored | `ChargeCategory == "Usage"` | purchases, tax, credits and adjustments are real money but not consumption; they belong in showback, not in an on-call alert |
| Currencies | refuse a mixed file unless `--currency` picks one | summing CAD with USD, or with cloud credits (which FOCUS 1.5 allows to carry no ISO code), corrupts every baseline |

Team comes from the `Tags` key you name, then `SubAccountId`, then `untagged`, so unallocated spend is still watched. Hourly rows are summed to days.

**Check on the synthetic bill.** Writing the year out as FOCUS and reading it back gives exactly the same alerts. Adding what a real export contains (each team buys a one-year, all-upfront compute commitment covering 70% of its compute, plus monthly tax rows) changes nothing on the defaults: 6 of 6 leaks caught in 1 day, 0 false alerts. Monitoring `BilledCost` over all charge categories instead produces 1 false alert, a commitment purchase. It is only one because the two-day persistence rule already absorbs one-day spikes.

Utilisation for rightsizing comes from CloudWatch, Azure Monitor or Cloud Monitoring. Post alerts to the owning team's Slack channel with a link to the resource.

## Tech

Python · pandas · NumPy · FOCUS billing data · robust statistics (median/MAD) · persistence-filtered anomaly detection · pytest · GitHub Actions
