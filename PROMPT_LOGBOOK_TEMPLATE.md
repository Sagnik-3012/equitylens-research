# EquityLens — AI Prompt Logbook

Use this log to record prompts/workflows that materially affected project development or interpretation. Keep the original prompt, AI output summary, verification step and whether the output was accepted or changed.

| Date | Task / module | Exact prompt or instruction | AI output / code contribution | Verification performed | Accepted / modified / rejected | Notes |
|---|---|---|---|---|---|---|
| YYYY-MM-DD | Financial mapping |  |  | Reconciled selected output to source statements |  |  |
| YYYY-MM-DD | Anomaly screening |  |  | Checked input coverage, model requirements and flagged periods |  |  |
| YYYY-MM-DD | Dashboard interpretation |  |  | Confirmed every value against provider data and calculation file |  |  |

## Reliability checks to record

- Confirm the provider symbol is the intended exchange/security.
- Record financial period, frequency, accounting basis and original unit.
- Recompute selected ratios independently in a spreadsheet or Python.
- Compare annual totals with available quarterly sums; investigate differences rather than force a match.
- Review every alert against underlying line items; an anomaly is not proof of fraud.
- Record when a model could not run because required fields/history were missing.
- Keep API keys, access tokens and other credentials out of this log.
