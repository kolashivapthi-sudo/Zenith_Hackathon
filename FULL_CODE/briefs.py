"""Phase 5: regional weekly briefs, routing table, precision statement.

Reads only pack data plus our submission files (no training, fast):
  data/feedback.csv, store_master.csv, week_calendar.csv, issue_taxonomy.csv
  submission/R5_predictions.csv, submission/R5_emerging_flags.csv, score.json

Writes:
  FULL_CODE/output/briefs/<week>_<region>.md   one-page brief per region/week
  FULL_CODE/output/routing.csv                issue -> owner -> escalation
  FULL_CODE/output/precision_statement.md     quotable precision statement

De-dup: identical texts are counted once per (week, region, issue type), so the
same incident reported through several channels shows as one issue with
multiple evidence quotes (the pack's stretch goal).
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from store_resolver import build_store_tables, resolve_store_ids  # noqa: E402
from store_normalization import regional_normalised_volume  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent / "output"
BRIEFS = OUT / "briefs"

SEV_W = {"low": 1, "medium": 2, "high": 3, "critical": 4}
ESCALATION = {"critical": "Immediate escalation (same day)",
              "high": "Priority escalation (24h)",
              "medium": "Department queue (this week)",
              "low": "Batch review (routine cycle)"}


def main() -> None:
    fb = pd.read_csv(ROOT / "data" / "feedback.csv", dtype=str,
                     keep_default_na=False)
    stores = pd.read_csv(ROOT / "data" / "store_master.csv", dtype=str,
                         keep_default_na=False)
    cal = pd.read_csv(ROOT / "data" / "week_calendar.csv", dtype=str,
                      keep_default_na=False)
    tax = pd.read_csv(ROOT / "data" / "issue_taxonomy.csv", dtype=str,
                      keep_default_na=False)
    pred = pd.read_csv(ROOT / "submission" / "R5_predictions.csv", dtype=str,
                       keep_default_na=False)
    flags = pd.read_csv(ROOT / "submission" / "R5_emerging_flags.csv", dtype=str,
                        keep_default_na=False)

    owner = dict(zip(tax.issue_type_id, tax.owner_function))
    tname = dict(zip(tax.issue_type_id, tax.issue_type))

    res = resolve_store_ids(fb, build_store_tables(stores))
    res["created_at"] = pd.to_datetime(res.created_at)
    monday = res.created_at - pd.to_timedelta(res.created_at.dt.day_of_week, unit="D")
    res["week_start"] = monday.dt.strftime("%Y-%m-%d")
    res["norm"] = res.text.str.lower().str.slice(0, 400)
    m = res.merge(pred, on="feedback_id", how="left")
    m = m.merge(stores[["store_id", "region", "store_name",
                        "size_sqft", "avg_weekly_footfall"]],
                left_on="store_id_eff", right_on="store_id", how="left")
    flag_keys = set(zip(flags.as_of_week_start, flags.store_id, flags.issue_type_id))

    OUT.mkdir(parents=True, exist_ok=True)
    BRIEFS.mkdir(parents=True, exist_ok=True)

    weeks = list(cal.week_start)
    regions = sorted(stores.region.unique())
    prev_counts: dict[str, int] = {}

    def regional_metrics(frame: pd.DataFrame) -> pd.DataFrame:
        counts = (frame.groupby(["issue_type_id", "store_id_eff"]).norm
                  .nunique().rename("n").reset_index())
        return regional_normalised_volume(counts, stores)

    for wi, ws in enumerate(weeks):
        wk = m[(m.week_start == ws) & (m.actionable == "1")
               & m.issue_type_id.str.startswith("IT")]
        prev = (m[(m.week_start == weeks[wi - 1]) & (m.actionable == "1")
                  & m.issue_type_id.str.startswith("IT")]
                if wi else wk.iloc[0:0])
        wk_metrics = regional_metrics(wk)
        prev_metrics = regional_metrics(prev)
        for region in regions:
            wkr = wk[wk.region == region]
            cur = wkr.groupby("issue_type_id").norm.nunique()
            cur_metrics = (wk_metrics[wk_metrics.region == region]
                           .set_index("issue_type_id"))
            old_metrics = (prev_metrics[prev_metrics.region == region]
                           .set_index("issue_type_id"))
            ranked = []
            for it, n in cur.items():
                sev = wkr[wkr.issue_type_id == it].severity.iloc[0]
                hit_rows = wkr[wkr.issue_type_id == it]
                stores_hit = sorted(hit_rows.store_name.dropna().unique())
                metric = cur_metrics.loc[it] if it in cur_metrics.index else None
                old_metric = old_metrics.loc[it] if it in old_metrics.index else None
                volume_parts = []
                if metric is not None and pd.notna(metric.footfall_rate_per_10k):
                    volume_parts.append(
                        f"{metric.footfall_rate_per_10k:.1f} per 10k average "
                        f"weekly footfall ({metric.footfall_count:.0f} reports / "
                        f"{metric.footfall_exposure:.0f} visits)"
                    )
                if metric is not None and pd.notna(metric.square_feet_rate_per_10k):
                    volume_parts.append(
                        f"{metric.square_feet_rate_per_10k:.1f} per 10k sq ft "
                        f"({metric.square_feet_count:.0f} reports / "
                        f"{metric.square_feet_exposure:.0f} sq ft; stores without "
                        "footfall metadata)"
                    )
                if metric is not None and metric.raw_fallback_count > 0:
                    volume_parts.append(
                        f"{metric.raw_fallback_count:.0f} raw-count fallback "
                        "reports (no usable exposure)"
                    )
                volume_text = f"{n} distinct reports"
                if volume_parts:
                    volume_text += "; " + "; ".join(volume_parts)
                else:
                    volume_text += "; no usable exposure denominator"

                emerging = any((ws, s, it) in flag_keys
                               for s in wkr[wkr.issue_type_id == it].store_id_eff)
                ratio, trend_basis = None, None
                if metric is not None and old_metric is not None:
                    for rate_col, basis in (
                        ("footfall_rate_per_10k", "average weekly footfall"),
                        ("square_feet_rate_per_10k", "square footage"),
                    ):
                        current_rate = metric[rate_col]
                        previous_rate = old_metric[rate_col]
                        if pd.notna(current_rate) and pd.notna(previous_rate):
                            trend_basis = basis
                            if previous_rate > 0:
                                ratio = current_rate / previous_rate
                            break
                arrow = "new" if ratio is None else (
                    "UP" if ratio >= 1.2 else ("DOWN" if ratio <= 0.8 else "FLAT"))
                quotes = (wkr[wkr.issue_type_id == it]
                          .sort_values("norm").norm.head(2).tolist())
                ranked.append((n * SEV_W.get(sev, 1), it, n, sev,
                               stores_hit, arrow, emerging, quotes, volume_text,
                               trend_basis))
            ranked.sort(key=lambda r: (-r[0], r[1]))
            end = cal.loc[cal.week_start == ws, "week_end"].iloc[0]
            lines = [f"# {region} Region — weekly brief ({ws} to {end})", "",
                     "Top issues this week (severity-weighted by distinct reports; "
                     "exposure metrics are shown separately):", ""]
            for i, (_, it, n, sev, hits, arrow, emerging, quotes,
                    volume_text, trend_basis) in enumerate(ranked[:5], 1):
                lines.append(f"{i}. **{tname.get(it, it)}** ({it}) — {volume_text}; "
                             f"severity {sev}; stores: {len(hits)}"
                             f"{' (' + ', '.join(hits[:3]) + ')' if hits else ''}; "
                             f"trend {arrow} vs last week"
                             f"{' (same metric: ' + trend_basis + ')' if trend_basis else ''}"
                             f"{' — **EMERGING: escalate now**' if emerging else ''}")
                lines.append(f"   - Owner: {owner.get(it, '?')} | "
                             f"{ESCALATION.get(sev, '')}")
                for q in quotes:
                    lines.append(f"   - Evidence: \"{q[:160]}\"")
            lines += ["", "Non-top issues are batched into the department queues; "
                     "non-actionable feedback (praise/chatter/spam) creates no ticket.",
                     "Escalation rule: critical same-day, high 24h, medium weekly "
                     "queue, low routine batch; safety/allergen/hygiene/misconduct "
                     "classes are high by policy floor regardless of volume."]
            (BRIEFS / f"{ws}_{region}.md").write_text("\n".join(lines),
                                                       encoding="utf-8")
            prev_counts[region] = len(wkr)

    rout = pd.DataFrame([{
        "issue_type_id": r.issue_type_id,
        "issue_type": r.issue_type,
        "owner_function": r.owner_function,
        "policy_severity_floor": r.policy_severity_floor,
        "escalation_if_critical": ESCALATION["critical"],
        "escalation_if_high": ESCALATION["high"],
        "escalation_if_medium": ESCALATION["medium"],
        "escalation_if_low": ESCALATION["low"],
    } for r in tax.itertuples()])
    rout.to_csv(OUT / "routing.csv", index=False)

    ps = ["# Precision statement (from evaluate.py on public labels)", ""]
    try:
        import json
        s = json.loads((ROOT / "score.json").read_text(encoding="utf-8"))
        p = s["precision_statement"]
        ps += [
            f"- Of {p['escalated_records']} records we escalated as actionable, "
            f"{p['escalated_truly_actionable']*100:.1f}% truly were actionable.",
            f"- Of {p['escalated_high_or_critical']} records we escalated as "
            f"actionable AND high/critical, "
            f"{p['escalated_high_or_critical_truly_actionable']*100:.1f}% truly "
            f"were actionable.",
            f"- Recall of true high/critical records: "
            f"{p['recall_of_true_high_or_critical']*100:.1f}%.",
            f"- Primary score {s['primary_score']:.4f} "
            f"(classification {s['classification_score']:.4f}, "
            f"lead {s['lead_score']:.4f}).",
        ]
    except Exception as e:  # noqa: BLE001
        ps.append(f"score.json not readable ({e!r}); run evaluate.py first.")
    (OUT / "precision_statement.md").write_text("\n".join(ps), encoding="utf-8")
    n_briefs = len(list(BRIEFS.glob("*.md")))
    print(f"wrote {n_briefs} briefs, routing.csv, precision_statement.md under {OUT}")


if __name__ == "__main__":
    main()
