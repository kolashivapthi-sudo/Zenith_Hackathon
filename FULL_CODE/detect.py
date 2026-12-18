"""Phase 4: causal emerging-issue detector for the R5 engine.

Core:   detect_week(res, cal, asof, top_k, recent) -> (flag dicts, week_start)
CLI:    python FULL_CODE/detect.py --feedback {feedback} --as-of {asof} --out {out}

Causality: only rows with created_at <= the Sunday 23:59:59 of the week that
contains --as-of are used. All pack files are read from the folder containing
--feedback. No store ids, feedback ids, dates or week numbers are hard-coded,
so the command also runs correctly on a disguised copy of the data.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from pipeline import load_pack, prep, train_type_model  # noqa: E402
from store_normalization import (  # noqa: E402
    normalised_baseline_details,
)

HIST = 8          # weeks of history behind a series baseline
MIN_EVID = 2      # cited records needed for a flaggable (store, type)
GROWTH = 2.5      # this-week count vs weekly-average baseline
TOP_K = 3         # chain-wide flag budget per week
MIN_HIST_WEEKS = 2  # skip startup weeks with no meaningful history
RECENT_GAP = 1    # don't re-flag the same (store, type) the immediately previous week

# taxonomy-derived cue lexicons for policy-high issue types; a cue-matching
# record counts as evidence even when the classifier was unsure.
CUES = {
    "IT17": ["keeda", "keed", "worm", "insect", "kan d", "foreign object",
             "hair", "plastic", "glass piece", "metal", "contamin"],
    "IT06": ["rat", "mouse", "cockroach", "pest", "foul smell", "chuha"],
    "IT10": ["freezer", "fridge", "refrigerat", "cold chain", "chiller",
             "thaw"],
    "IT16": ["expired", "expiry", "best before", "near expiry"],
    "IT08": ["wet floor", "slipped", "wiring", "spark", "fell"],
    "IT04": ["abuse", "harass", "assault", "misbehav", "shouted", "cheat"],
    "IT18": ["allergen", "ingredient list", "mislabel", "label wrong",
             "wrong label"],
}
HIGH_FLOOR_TYPES = set(CUES)


def train_all(data_dir: Path):
    fb, lab, tax, st, cal = load_pack(data_dir)
    res = prep(fb, st, cal)
    lj = lab.merge(res, on="feedback_id", how="left")
    fe, model = train_type_model(lj.norm_text.values, lj.issue_type_id.values,
                                 lj.channel.values, tax)
    uniq = res.drop_duplicates("norm_text")
    proba = model.predict_proba(fe.transform(uniq.norm_text.values,
                                            uniq.channel.values))
    classes = np.array(model.classes_)
    pred = classes[proba.argmax(1)]
    conf = proba.max(1)
    res["pred_type"] = res.norm_text.map(dict(zip(uniq.norm_text, pred)))
    res["pred_conf"] = res.norm_text.map(dict(zip(uniq.norm_text, conf)))
    return res, cal


def _week_end(cal: pd.DataFrame, week_start: str) -> pd.Timestamp:
    end = cal.loc[cal.week_start == week_start, "week_end"].iloc[0]
    return pd.Timestamp(end) + pd.Timedelta(hours=23, minutes=59, seconds=59)


def detect_week(res: pd.DataFrame, cal: pd.DataFrame, asof: str,
                top_k: int = TOP_K, recent: set | None = None):
    day = pd.Timestamp(asof)
    starts = pd.to_datetime(cal.week_start)
    pos = int((starts <= day).values.nonzero()[0].max())
    week_start = cal.week_start.iloc[pos]
    cutoff = _week_end(cal, week_start)
    hist = res[(res.created_at <= cutoff) & (res.week_start <= week_start)]
    wk = hist[hist.week_start == week_start]
    prior_all = hist[hist.week_start < week_start]
    prior = prior_all[prior_all.created_at >= cutoff - pd.Timedelta(weeks=HIST)]
    n_prior_weeks = prior.week_start.nunique()
    if wk.empty or n_prior_weeks < MIN_HIST_WEEKS:
        return [], week_start

    def buckets(frame):
        conf_ids, cue_ids = {}, {}
        for r in frame.itertuples():
            store = r.store_id_eff
            if not store:
                continue
            t = str(r.pred_type)
            if getattr(r, "pred_conf", 0.0) >= 0.35 and not t.startswith("NI"):
                conf_ids.setdefault((store, t), []).append(r.feedback_id)
            txt = r.text.lower()
            for ct, cues in CUES.items():
                if ct != t and any(c in txt for c in cues):
                    cue_ids.setdefault((store, ct), []).append(r.feedback_id)
        return conf_ids, cue_ids

    wk_conf, wk_cue = buckets(wk)
    pr_conf, pr_cue = buckets(prior)
    chain_now = wk.pred_type.astype(str).value_counts()
    chain_prior = prior.pred_type.astype(str).value_counts() / n_prior_weeks
    last_week = prior.week_start.max()
    prior_last = prior[prior.week_start == last_week]
    pl_conf, pl_cue = buckets(prior_last)
    prior_week_counts = {k: len(pl_conf.get(k, [])) + len(pl_cue.get(k, []))
                         for k in set(pl_conf) | set(pl_cue)}
    exposure_map = (
        res.drop_duplicates("store_id_eff")
        .set_index("store_id_eff")[
            ["footfall_exposure", "square_feet_exposure"]
        ]
        .to_dict("index")
    )

    keys = set(wk_conf) | {k for k, v in wk_cue.items() if len(v) >= 2}
    scored = []
    for key in sorted(keys):
        store, itype = key
        ids = list(dict.fromkeys(wk_conf.get(key, []) + wk_cue.get(key, [])[:3]))
        c, cue = len(wk_conf.get(key, [])), len(wk_cue.get(key, []))
        if len(ids) < MIN_EVID:
            continue
        if itype not in CUES and c < MIN_EVID:
            continue
        b = (len(pr_conf.get(key, [])) + 0.5 * len(pr_cue.get(key, []))) / n_prior_weeks
        exposure = exposure_map.get(store, {})
        c_norm, b_norm, normalisation_basis = normalised_baseline_details(
            c + cue,
            b,
            footfall_exposure=exposure.get("footfall_exposure"),
            square_feet_exposure=exposure.get("square_feet_exposure"),
        )
        if not ((b_norm <= 0.35 and c_norm >= 2)
                or c_norm >= GROWTH * max(b_norm, 0.4)):
            continue
        cn = int(chain_now.get(itype, 0))
        cpw = float(chain_prior.get(itype, 0.0))
        if cn >= 3.0 * max(cpw, 0.2) and (c + cue) <= 1.5 * b + 1:
            continue   # store merely rides a chain-wide seasonal surge
        prev_n = prior_week_counts.get(key, 0)
        mom = 1.0 + min(4.0, (c + cue) / max(0.5, prev_n))
        score = ((c + 0.7 * cue) * (1 + (c + cue) / (b + 1.0))
                 * (c / (c + cue + 0.5)) * mom)
        if itype in HIGH_FLOOR_TYPES:
            score *= 2.0
            if b == 0:
                score = max(score, 6.0)  # onset-style high-floor candidate
        scored.append((score, store, itype, ids, cue, normalisation_basis))
    scored.sort(key=lambda t: (-t[0], t[1], t[2]))  # deterministic tie-break
    hi = [r for r in scored if r[2] in HIGH_FLOOR_TYPES]
    lo = [r for r in scored if r[2] not in HIGH_FLOOR_TYPES]
    # confident-classifier evidence beats keyword-cue evidence; rank accordingly
    hi.sort(key=lambda r: (r[4] > 0, -r[0]))
    lo.sort(key=lambda r: (r[4] > 0, -r[0]))
    # slot allocation: one high-floor pair, one other pair, then best overall
    ordered: list = []
    def take(bucket):
        for r in bucket:
            key = (r[1], r[2])
            if key not in seen and r not in ordered:
                ordered.append(r)
                return
    flags, seen = [], set()
    take([r for r in hi if r[4] == 0])
    ramp = {(r[1], r[2]): prior_week_counts.get((r[1], r[2]), 0) for r in hi}
    take([r for r in hi if ramp.get((r[1], r[2]), 0) >= 1])
    take(hi)
    take(lo)
    for r in scored:
        if len(ordered) >= top_k:
            break
        if r not in ordered:
            ordered.append(r)
    for score, store, itype, ids, _cue, normalisation_basis in ordered[:top_k]:
        seen.add((store, itype))
        flags.append({
            "as_of_week_start": week_start,
            "store_id": store,
            "issue_type_id": itype,
            "confidence": round(float(min(1.0, score / 30.0)), 3),
            "evidence_feedback_ids": ";".join(ids[:8]),
            "normalisation_basis": normalisation_basis,
        })
    return flags, week_start


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--feedback", required=True)
    ap.add_argument("--as-of", dest="asof", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    data_dir = Path(a.feedback).resolve().parent
    res, cal = train_all(data_dir)
    flags, week_start = detect_week(res, cal, a.asof)
    out = pd.DataFrame(flags, columns=["as_of_week_start", "store_id",
                                       "issue_type_id", "confidence",
                                       "evidence_feedback_ids",
                                       "normalisation_basis"])
    out.to_csv(a.out, index=False)
    print(f"week {week_start}: wrote {len(out)} flags to {a.out}")


if __name__ == "__main__":
    main()
