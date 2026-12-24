# Changelog

## 2026-12-24
- Read FOCUS cost-and-usage exports (`--focus`, `finops.focus.from_focus`): amortized `EffectiveCost` and Usage rows by default, team from tags, refuses mixed billing currencies.
- `--export-focus` writes the synthetic bill as FOCUS, with upfront commitment purchases and tax rows, so the adapter can be tried end to end.
- Tests: FOCUS round trip gives identical alerts; hourly rows, untagged spend, non-usage rows, mixed currencies, and a commitment purchase that must not alert.
