"""Phase 3: classifier, severity/actionable rules, submission predictions.

Reusable pieces (detector imports these too):
  load_pack(data_dir)          -> feedback, labels, taxonomy, stores, calendar
  prep(fb, stores, calendar)    -> resolved frame with week_start + store_id_eff
  normalise(texts)              -> cleaned texts
  make_features(texts, channels, fit) -> sparse matrix
  train_type_model(labels_text, labels_y, weights) -> fitted vectorizers+LR

CLI:
  python FULL_CODE/pipeline.py --data data
trains on ALL public labels, writes submission/R5_predictions.csv, and first
reports a time-based validation score (train weeks 1-9, validate weeks 10-13).
Reads only files inside --data. No ids/dates/weeks are hard-coded.
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from store_resolver import build_store_tables, resolve_store_ids  # noqa: E402
from actionability import classify_actionable  # noqa: E402
from store_normalization import add_store_exposure  # noqa: E402

SEV_ORDER = ["low", "medium", "high", "critical"]
CHANNELS = ["online_review", "in_app", "staff_shift_note", "call_centre_ticket"]
CRITICAL_CUES = [
    "allergic reaction", "hospital", "ambulance", "swelling", "difficulty breathing",
    "vomit", "food poisoning", "rat bit", "bite", "injur", "bleeding", "fell on",
    "slipped and fell", "shock", "burn ", "assault", "hit me", "touched me",
    "harass", "abusive language", "cheated", "not declared", "undeclared",
]
LIFT_CUES = ["again", "every week", "repeated", "3rd time", "third time", "daily",
             "always", "since last"]

JARGON = {
    "frzr": "freezer", "fridge not cooling": "refrigerator not cooling",
    "oos": "out of stock", "grn": "goods receipt note", "fefo": "expired first",
    "amc": "maintenance contract", "pos": "billing machine", "sm ": "store manager ",
    " chilled ": " chilled ", "ind ": "indent ",
}

_word_re = re.compile(r"[^a-z0-9\s]")


def normalise(texts: pd.Series) -> pd.Series:
    t = texts.fillna("").str.lower().str.replace(_word_re, " ", regex=True)
    t = t.str.replace(r"\s+", " ", regex=True).str.strip()
    for k, v in JARGON.items():
        t = t.str.replace(k, v, regex=False)
    return t


def load_pack(data_dir: Path):
    fb = pd.read_csv(data_dir / "feedback.csv", dtype=str, keep_default_na=False)
    lab = pd.read_csv(data_dir / "feedback_labels_train.csv", dtype=str, keep_default_na=False)
    tax = pd.read_csv(data_dir / "issue_taxonomy.csv", dtype=str, keep_default_na=False)
    st = pd.read_csv(data_dir / "store_master.csv", dtype=str, keep_default_na=False)
    cal = pd.read_csv(data_dir / "week_calendar.csv", dtype=str, keep_default_na=False)
    return fb, lab, tax, st, cal


def prep(fb: pd.DataFrame, stores: pd.DataFrame, cal: pd.DataFrame) -> pd.DataFrame:
    tables = build_store_tables(stores)
    res = resolve_store_ids(fb, tables)
    exposed_stores = add_store_exposure(stores).set_index("store_id")
    for column in (
        "footfall_exposure",
        "square_feet_exposure",
        "store_exposure",
        "exposure_basis",
    ):
        res[column] = res.store_id_eff.map(exposed_stores[column].to_dict())
    res["exposure_basis"] = res["exposure_basis"].fillna("unavailable")
    res["created_at"] = pd.to_datetime(res.created_at)
    monday = res.created_at - pd.to_timedelta(res.created_at.dt.weekday, unit="D")
    res["week_start"] = monday.dt.strftime("%Y-%m-%d")
    assert res.week_start.isin(set(cal.week_start)).all()
    res["norm_text"] = normalise(res.text)
    res["known_store"] = (res.store_id_eff != "").astype(int)
    return res


def _hstack(texts, channels):
    ch = pd.Series(list(channels)).values
    return np.column_stack([(ch == c).astype(int) for c in CHANNELS])


class Features:
    def __init__(self):
        self.w = TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True)
        self.c = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2,
                                  sublinear_tf=True, max_features=300000)

    def fit_transform(self, texts, channels):
        A = self.w.fit_transform(texts)
        B = self.c.fit_transform(texts)
        X = sp.hstack([A, B, sp.csr_matrix(_hstack(texts, channels))], format="csr")
        return X

    def transform(self, texts, channels):
        A = self.w.transform(texts)
        B = self.c.transform(texts)
        return sp.hstack([A, B, sp.csr_matrix(_hstack(texts, channels))], format="csr")


def pseudo_rows(tax: pd.DataFrame):
    rows = []
    for r in tax.itertuples():
        ex = re.split(r"[|;\n]", getattr(r, "examples", "") or "")
        for e in ex:
            e = e.strip().strip('"').strip()
            if len(e) > 15:
                rows.append((normalise(pd.Series([e]))[0], r.issue_type_id))
    return rows


def train_type_model(texts, ys, chans, tax, weights=None):
    fe = Features()
    X = fe.fit_transform(list(texts), chans)
    ys = list(ys)
    sw = np.array([3.0] * len(ys)) if weights is None else np.asarray(weights, float)
    rows = pseudo_rows(tax)
    if rows:
        Xt = fe.transform([r[0] for r in rows],
                           pd.Series(["staff_shift_note"] * len(rows)))
        X = sp.vstack([X, Xt])
        ys = ys + [r[1] for r in rows]
        sw = np.concatenate([sw, np.full(len(rows), 1.0)])
    model = LogisticRegression(max_iter=4000, C=4.0, class_weight="balanced")
    model.fit(X, ys, sample_weight=sw)
    return fe, model


def fit_actionable(texts, ys, chans):
    fe = Features()
    X = fe.fit_transform(texts, chans)
    m = LogisticRegression(max_iter=4000, C=1.0, class_weight="balanced")
    m.fit(X, ys)
    return fe, m


def severity_floor_map(tax):
    return dict(zip(tax.issue_type_id, tax.policy_severity_floor))


def apply_severity(pred_types, floors, modes, texts_norm, known):
    sev = []
    for t, txt in zip(pred_types, texts_norm):
        base = modes.get(t, "low")
        s = max(base, floors.get(t, "low"), key=lambda x: SEV_ORDER.index(x))
        if any(c in txt for c in CRITICAL_CUES):
            s = "critical"
        elif any(c in txt for c in LIFT_CUES) and s != "critical":
            s = SEV_ORDER[min(SEV_ORDER.index(s) + 1, 2)]
        sev.append(s)
    return sev


def classify_texts(texts, store_ids=None, channels=None, data_dir=None):
    """Classify external feedback rows with the exact production pipeline.

    Additive helper used only by the app's Ingest page: it trains the same
    issue-type model on the public labels, reuses the same store resolver,
    severity floors/modes/cue rules and actionable routability rule, and returns
    one row per input record with issue_type_id, severity, actionable.
    """
    root = Path(data_dir) if data_dir else Path(__file__).resolve().parents[1] / "data"
    if not root.exists():
        raise FileNotFoundError("pack data folder not available for classification")
    key = str(root)
    cache = classify_texts.__dict__.setdefault("_bundle", {})
    if key not in cache:
        fb, lab, tax, stores, cal = load_pack(root)
        res = prep(fb, stores, cal)
        lj = lab.merge(res, on="feedback_id", how="left")
        fe, model = train_type_model(lj.norm_text.values, lj.issue_type_id.values,
                                     lj.channel.values, tax)
        modes = (lj.groupby("issue_type_id").severity
                 .agg(lambda s: s.value_counts().index[0]).to_dict())
        cache[key] = (fe, model, severity_floor_map(tax), modes,
                      build_store_tables(stores), set(stores.store_id),
                      fit_actionable(lj.norm_text.values,
                                     lj.actionable.astype(int).values,
                                     lj.channel.values))
    fe, model, floors, modes, tables, known_ids, fa = cache[key]

    frame = pd.DataFrame({
        "feedback_id": [f"ING-{i}" for i in range(len(texts))],
        "channel": channels if channels is not None
        else ["online_review"] * len(texts),
        "created_at": ["2026-01-01T00:00:00"] * len(texts),
        "store_id": list(store_ids) if store_ids is not None
        else [""] * len(texts),
        "rating": [""] * len(texts),
        "text": list(texts),
    })
    resolved = resolve_store_ids(frame, tables)
    norm = normalise(resolved.text)
    uniq = pd.DataFrame({"norm_text": norm}).drop_duplicates("norm_text")
    uniq_ch = pd.Series(["online_review"] * len(uniq))
    proba = model.predict_proba(fe.transform(uniq.norm_text.values, uniq_ch))
    classes = list(model.classes_)
    pred = [classes[i] for i in proba.argmax(1)]
    pmap = dict(zip(uniq.norm_text, pred))
    pa_uniq = fa[1].predict_proba(fa[0].transform(uniq.norm_text.values,
                                                  uniq_ch))[:, 1]
    pmap_a = dict(zip(uniq.norm_text, pa_uniq))
    types = [pmap[t] for t in norm]
    sevs = apply_severity(types, floors, modes, norm,
                          (resolved.store_id_eff != "").astype(int).values)
    acts = [classify_actionable(p, txt, sid != "", float(pmap_a[txt]))
            ["actionable"]
            for p, txt, sid in zip(types, norm, resolved.store_id_eff)]
    return pd.DataFrame({"issue_type_id": types, "severity": sevs,
                         "actionable": acts})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="submission/R5_predictions.csv")
    a = ap.parse_args()
    data = Path(a.data)
    fb, lab, tax, st, cal = load_pack(data)
    res = prep(fb, st, cal)
    lj = lab.merge(res, on="feedback_id", how="left")
    floors = severity_floor_map(tax)

    # ---------- time-based validation ----------
    week_rank = {w: i for i, w in enumerate(sorted(cal.week_start))}
    lj["wr"] = lj.week_start.map(week_rank)
    cut = sorted(week_rank.values())[6]  # ~first 7 weeks train, rest validate
    tr, va = lj[lj.wr <= cut], lj[lj.wr > cut]
    fe, model = train_type_model(tr.norm_text.values, tr.issue_type_id.values,
                                 tr.channel.values, tax)
    pred_va = model.predict(fe.transform(va.norm_text.values, va.channel.values))
    modes = (tr.groupby("issue_type_id").severity
             .agg(lambda s: s.value_counts().index[0]).to_dict())
    sev_va = apply_severity(pred_va, floors, modes, va.norm_text.values,
                            va.known_store.values)
    fa, fa_m = fit_actionable(tr.norm_text.values, tr.actionable.astype(int).values,
                              tr.channel.values)
    act_va_probs = fa_m.predict_proba(
        fa.transform(va.norm_text.values, va.channel.values)
    )[:, 1]
    act_va = [
        classify_actionable(p, txt, bool(k), float(q))["actionable"]
        for p, txt, k, q in zip(
            pred_va, va.norm_text.values, va.known_store.values, act_va_probs
        )
    ]
    cls = (0.5 * f1_score(va.issue_type_id, pred_va, average="macro")
           + 0.25 * f1_score(va.severity, sev_va, average="weighted")
           + 0.25 * f1_score(va.actionable.astype(int), act_va))
    print("VALIDATION rows", len(va),
          "type_macroF1", round(f1_score(va.issue_type_id, pred_va, average="macro"), 4),
          "sev_wF1", round(f1_score(va.severity, sev_va, average="weighted"), 4),
          "act_F1", round(f1_score(va.actionable.astype(int), act_va), 4),
          "composite", round(cls, 4))

    # ---------- final fit on all labels, predict whole stream ----------
    fe, model = train_type_model(lj.norm_text.values, lj.issue_type_id.values,
                                 lj.channel.values, tax)
    modes = (lj.groupby("issue_type_id").severity
             .agg(lambda s: s.value_counts().index[0]).to_dict())
    fa, fa_m = fit_actionable(lj.norm_text.values, lj.actionable.astype(int).values,
                              lj.channel.values)
    uniq = res.drop_duplicates("norm_text").copy()
    pred_u = model.predict(fe.transform(uniq.norm_text.values, uniq.channel.values))
    act_u = fa_m.predict_proba(fa.transform(uniq.norm_text.values,
                                            uniq.channel.values))[:, 1]
    mapping = dict(zip(uniq.norm_text, zip(pred_u, act_u)))
    pt = res.norm_text.map(lambda k: mapping[k][0]).values
    pa = res.norm_text.map(lambda k: mapping[k][1]).values
    sev = apply_severity(pt, floors, modes, res.norm_text.values, res.known_store.values)
    act = [
        classify_actionable(p, txt, bool(k), float(q))["actionable"]
        for p, txt, k, q in zip(
            pt, res.norm_text.values, res.known_store.values, pa
        )
    ]
    out = pd.DataFrame({"feedback_id": res.feedback_id, "issue_type_id": pt,
                        "severity": sev, "actionable": act})
    out.to_csv(a.out, index=False)
    print("WROTE", a.out, len(out), "distinct types", out.issue_type_id.nunique())


if __name__ == "__main__":
    main()
