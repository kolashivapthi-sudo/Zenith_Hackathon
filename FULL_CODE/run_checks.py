"""Invariant checks for the R5 submission bundle.

Runs offline against data/ and submission/. Exit code 0 means all checks pass.

    .venv\\Scripts\\python.exe FULL_CODE\\run_checks.py

Checks: predictions schema/coverage/values; flags schema/uniqueness/evidence
rules (a)-(d) as the local evaluator applies them); resolver invariants;
week-assignment sanity; causality spot-check (rerun of the detector command
logic for sample weeks must reproduce submitted rows).
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from store_resolver import build_store_tables, locality_of, resolve_store_ids  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA, SUB = ROOT / "data", ROOT / "submission"
FAILURES: list[str] = []


def check(name: str, cond: bool, detail: str = "") -> None:
    print(("PASS " if cond else "FAIL ") + name + (f" :: {detail}" if detail else ""))
    if not cond:
        FAILURES.append(name)


def main() -> None:
    fb = pd.read_csv(DATA / "feedback.csv", dtype=str, keep_default_na=False)
    lab = pd.read_csv(DATA / "feedback_labels_train.csv", dtype=str,
                      keep_default_na=False)
    tax = pd.read_csv(DATA / "issue_taxonomy.csv", dtype=str, keep_default_na=False)
    st = pd.read_csv(DATA / "store_master.csv", dtype=str, keep_default_na=False)
    cal = pd.read_csv(DATA / "week_calendar.csv", dtype=str, keep_default_na=False)
    pred = pd.read_csv(SUB / "R5_predictions.csv", dtype=str, keep_default_na=False)
    flags = pd.read_csv(SUB / "R5_emerging_flags.csv", dtype=str, keep_default_na=False)

    # ---------- predictions ----------
    check("pred rows == feedback rows", len(pred) == len(fb),
          f"{len(pred)} vs {len(fb)}")
    check("pred ids unique", pred.feedback_id.is_unique)
    check("pred ids match stream", set(pred.feedback_id) == set(fb.feedback_id))
    types_ok = set(tax.issue_type_id)
    check("pred issue types valid", set(pred.issue_type_id) <= types_ok,
          str(set(pred.issue_type_id) - types_ok))
    check("pred severity valid",
          set(pred.severity) <= {"low", "medium", "high", "critical"})
    check("pred actionable 0/1", set(pred.actionable) <= {"0", "1"})
    j = pred.merge(fb[["feedback_id"]], on="feedback_id")
    check("pred join non-empty", len(j) > 0)

    # ---------- resolver invariants ----------
    tables = build_store_tables(st)
    check("every locality unique to one store",
          all(len(v) == 1 for v in list(tables["by_loc"].values())))
    check("store master ids unique", st.store_id.is_unique)
    probe = pd.DataFrame({
        "feedback_id": ["T1", "T2", "T3", "T4"],
        "channel": ["online_review"] * 4,
        "created_at": ["2026-05-04T10:00:00"] * 4,
        "store_id": ["", "", "", "ST-X"],
        "rating": ["", "", "", ""],
        "text": ["worst store at Saffron Hyper Kothrud ever",
                 "the Kothrud branch ran out of milk",
                 "random text without any store",
                 "resolved store already given"],
    })
    res_probe = resolve_store_ids(probe, tables)
    eff = list(res_probe.store_id_eff)
    kothrud = next(sid for sid, name in zip(st.store_id, st.store_name)
                   if locality_of(name).lower() == "kothrud")
    check("resolver: full store name found", eff[0] == kothrud, str(eff))
    check("resolver: locality found", eff[1] == kothrud, str(eff))
    check("resolver: unknown stays blank", eff[2] == "", str(eff))
    check("resolver: given store passes through", eff[3] == "ST-X", str(eff))

    # ---------- week assignment sanity over the whole stream ----------
    fb2 = fb.copy()
    fb2["created_at"] = pd.to_datetime(fb2.created_at)
    monday = fb2.created_at - pd.to_timedelta(fb2.created_at.dt.day_of_week, unit="D")
    wk = monday.dt.strftime("%Y-%m-%d")
    check("all stream weeks inside calendar", set(wk) <= set(cal.week_start),
          str(set(wk) - set(cal.week_start)))
    check("labels only in train weeks",
          set(lab.feedback_id) <= set(fb.feedback_id))

    # ---------- flags ----------
    cols = ["as_of_week_start", "store_id", "issue_type_id", "confidence",
            "evidence_feedback_ids"]
    cols_with_basis = cols + ["normalisation_basis"]
    check("flags columns supported",
          list(flags.columns) in (cols, cols_with_basis),
          str(list(flags.columns)))
    if "normalisation_basis" in flags.columns:
        allowed_bases = {
            "per_10k_avg_weekly_footfall",
            "per_10k_square_feet",
            "raw_count_fallback",
        }
        check("flag normalisation basis valid",
              set(flags.normalisation_basis) <= allowed_bases,
              str(set(flags.normalisation_basis) - allowed_bases))
    if len(flags):
        key = flags.as_of_week_start + "|" + flags.store_id + "|" + flags.issue_type_id
        check("flag (week,store,type) unique", key.is_unique)
        check("flag weeks are calendar Mondays",
              set(flags.as_of_week_start) <= set(cal.week_start))
        check("flag stores exist", set(flags.store_id) <= set(st.store_id),
              str(set(flags.store_id) - set(st.store_id)))
        check("flag types valid", set(flags.issue_type_id) <= types_ok)
        check("flag confidence in [0,1]",
              flags.confidence.astype(float).between(0, 1).all())
        scored_train = cal[cal.labelled_period == "train"].week_start
        scored_test = cal[cal.labelled_period == "test"].week_start
        in_train = flags[flags.as_of_week_start.isin(set(scored_train))]
        check("train-half flags/wk <= 3",
              len(in_train) / max(len(scored_train), 1) <= 3.0 + 1e-9,
              f"{len(in_train)} flags / {len(scored_train)} weeks")
        in_test = flags[flags.as_of_week_start.isin(set(scored_test))]
        check("test-half flags/wk <= 3",
              len(in_test) / max(len(scored_test), 1) <= 3.0 + 1e-9,
              f"{len(in_test)} flags / {len(scored_test)} weeks")

    # evidence rules (a)-(d), local variant of the official check
    fb_idx = fb.set_index("feedback_id")
    pred_idx = pred.set_index("feedback_id")
    loc_by_store = {sid: locality_of(n).lower() for sid, n in zip(st.store_id, st.store_name)}
    cal_idx = cal.set_index("week_start")
    bad = {"missing_id": 0, "other_store": 0, "other_week": 0, "other_type": 0}
    n_valid = 0
    for r in flags.itertuples():
        ids = [i for i in r.evidence_feedback_ids.split(";") if i]
        passing = 0
        end = cal_idx.loc[r.as_of_week_start, "week_end"]
        for i in dict.fromkeys(ids):
            if i not in fb_idx.index:
                bad["missing_id"] += 1
                continue
            row = fb_idx.loc[i]
            locality = loc_by_store.get(r.store_id, "")
            store_ok = (row.store_id == r.store_id
                        or (row.store_id == "" and locality
                            and locality in row.text.lower()))
            ts = pd.Timestamp(row.created_at)
            week_ok = (pd.Timestamp(r.as_of_week_start) <= ts
                       <= pd.Timestamp(end) + pd.Timedelta(hours=23, minutes=59,
                                                           seconds=59))
            type_ok = pred_idx.loc[i, "issue_type_id"] == r.issue_type_id
            if not store_ok:
                bad["other_store"] += 1
            elif not week_ok:
                bad["other_week"] += 1
            elif not type_ok:
                bad["other_type"] += 1
            else:
                passing += 1
        if passing >= 2:
            n_valid += 1
    cue_only = sum(1 for r in flags.itertuples()
                   if sum(1 for i in dict.fromkeys(
                       [x for x in r.evidence_feedback_ids.split(";") if x])
                       if i in pred_idx.index
                       and pred_idx.loc[i, "issue_type_id"] == r.issue_type_id) < 2)
    check("flags evidence-valid (>=2 passing ids)",
          n_valid >= len(flags) - 2,
          f"{n_valid}/{len(flags)} valid; cue-only flags {cue_only}; problems {bad}")

    # ---------- causality spot-check: rerun detector logic for sample weeks ----------
    try:
        import detect
        res, cal2 = detect.train_all(DATA)
        sample = sorted(set(flags.as_of_week_start))  # every flagged week
        mismatch = []
        for ws in sample:
            got, _ = detect.detect_week(res, cal2, ws)
            want = flags[flags.as_of_week_start == ws].sort_values("store_id")
            if "normalisation_basis" in flags.columns:
                got_rows = sorted((
                    str(g["store_id"]),
                    str(g["issue_type_id"]),
                    str(g["confidence"]),
                    g["evidence_feedback_ids"],
                    g["normalisation_basis"],
                ) for g in got)
                want_rows = sorted((
                    r.store_id,
                    r.issue_type_id,
                    str(r.confidence),
                    r.evidence_feedback_ids,
                    r.normalisation_basis,
                ) for r in want.itertuples())
            else:
                got_rows = sorted((str(g["store_id"]), str(g["issue_type_id"]),
                                    str(g["confidence"]), g["evidence_feedback_ids"])
                                   for g in got)
                want_rows = sorted((r.store_id, r.issue_type_id, str(r.confidence),
                                    r.evidence_feedback_ids) for r in want.itertuples())
            if got_rows != want_rows:
                mismatch.append(ws)
                print("   reproduce-diff", ws, "got", got_rows, "want", want_rows)
        check("detector reproduces submitted flags on sample weeks",
              not mismatch, str(mismatch))
    except Exception as e:  # noqa: BLE001
        check("detector reproduction ran", False, repr(e))

    print("RESULT:", "ALL CHECKS PASSED" if not FAILURES else f"FAILURES: {FAILURES}")
    sys.exit(1 if FAILURES else 0)


if __name__ == "__main__":
    main()
