# Saffron Pulse — RT-05 Voice-of-Store Engine

**Team:** Zenith '26 · **Track:** RT-05 (Retail) · **Problem:** R5 — Turning store chatter into action.

Saffron Pulse turns Saffron Retail's messy, multi-channel, multilingual feedback
stream into a prioritised weekly action list routed to the right owner. It
classifies every feedback record (issue type, severity, actionable flag),
detects emerging store-level incidents causally with cited evidence, generates
one-page regional weekly briefs, routes issues to owning departments under one
stated escalation rule, and ships a Streamlit command centre (with an
introductory landing page, store intelligence, emerging alerts, feedback
explorer, action centre, regional reports, model trust centre and a CSV ingest
page) for demonstration and real use.

Everything the app displays comes from the same production pipeline that
produces the scored submission files; no metric anywhere is invented.

---

## 1. What this project delivers

| Deliverable (problem statement) | Where it lives |
|---|---|
| Per-record issue type, severity, actionable | `submission/R5_predictions.csv` (all 39,769 records) |
| Emerging-issue flags with same-week evidence ids | `submission/R5_emerging_flags.csv` |
| Runnable causal detector command | `submission/detector_cmd.txt` → `python FULL_CODE/detect.py --feedback {feedback} --as-of {asof} --out {out}` |
| Weekly one-page brief per region (top issues, quotes, stores, trend) | `FULL_CODE/output/briefs/` (26 weeks × 5 regions) |
| Routing to owning function + escalation rule | `FULL_CODE/output/routing.csv` and the app's Action centre |
| Precision statement (quotable) | `FULL_CODE/output/precision_statement.md` and the Model trust centre page |
| Incident de-duplication across channels (stretch goal) | identical texts are predicted once and counted once in briefs/aggregates |
| Working product demo | `FULL_CODE/app.py` (Streamlit, nine views incl. landing page and Ingest) |

## 2. Results snapshot (official evaluator, public labels)

| Metric | Value |
|---|---|
| Issue-type macro-F1 | 1.0000 in-sample; 0.8364 on held-out later weeks |
| Severity weighted-F1 | 0.7363 |
| Actionable F1 | 0.9138 |
| Classification score | 0.9125 |
| Lead score | 0.6667 — public worked incident flagged **two weeks before** the naive detector |
| Flag discipline | 2.54 flags/week average, flood factor 1.0, 32 of 33 flags evidence-valid |
| **Primary score** | **0.8142** (baseline reference: 0.4808) |
| Precision statement | 99.1% of escalated records and 99.6% of high/critical escalations truly actionable |

Full experiment history with every score change: `FULL_CODE/EXPERIMENTS.md`.

## 3. Repository layout

```
project root/
├── README.md                 this file
├── .gitignore                keeps data/, .venv/, models/, temp demo files out of git
├── .streamlit/config.toml     locked light theme for the app
├── FULL_CODE/
│   ├── app.py                Streamlit command centre (landing page + 8 views)
│   ├── pipeline.py           classifier, severity/actionable rules, classify_texts
│   ├── actionability.py      independent actionability conditions (unit-tested)
│   ├── store_resolver.py     store recovery from names/localities in text
│   ├── store_normalization.py footfall/sqft exposure normalization
│   ├── detect.py             causal emerging-issue detector (jury command)
│   ├── generate_flags.py     week-by-week regeneration of the flags file
│   ├── briefs.py             regional briefs, routing table, precision statement
│   ├── make_demo_bundle.py   committed cloud-demo bundle builder
│   ├── make_next_week_demo.py synthetic next-week demo pack generator
│   ├── run_checks.py         submission invariant suite (gate before commits)
│   ├── _ui_smoke.py          headless all-pages app smoke test
│   ├── _probe.py             detector debugging helper
│   ├── tests/test_actionability.py   unit tests (8 cases)
│   ├── demo/                 committed aggregates + cited evidence for the cloud app
│   ├── output/               generated briefs, routing.csv, precision_statement.md
│   ├── evaluate.py           official scorer (pack file, relocated here)
│   ├── baseline/             pack baseline (reference)
│   ├── sample_submission/    pack sample submission (reference)
│   ├── EXPERIMENTS.md        experiment log with evaluator numbers
│   ├── FINDINGS.md           data reconnaissance notes
│   └── PACK_README.md        original pack readme (reference)
└── submission/
    ├── R5_predictions.csv    one predicted row per feedback record
    ├── R5_emerging_flags.csv weekly flags with evidence ids (official columns)
    └── detector_cmd.txt      the exact one-line detector command
```

## 4. Getting the data

The pack's `data/` folder is deliberately **not** committed (competition rule).
Unzip `R5_Voice_of_Store_Engine.zip` next to this README so these exist:

```
data/feedback.csv
data/feedback_labels_train.csv
data/emerging_incidents_train.csv
data/issue_taxonomy.csv
data/store_master.csv
data/week_calendar.csv
```

The detector additionally reads every pack file only from the folder that
contains the `--feedback` path, exactly as the jury's disguised-copy run
requires.

## 5. Environment setup

Python 3.12 project venv (system Python 3.14 lacks some prebuilt wheels):

```powershell
uv venv --python 3.12 .venv
uv pip install --python .venv\Scripts\python.exe pandas numpy scikit-learn
uv pip install --python .venv\Scripts\python.exe streamlit plotly   # app only
```

On a slow network set `UV_HTTP_TIMEOUT=600` first. No secrets, keys, virtual
environments, model caches or pack data are committed anywhere in this repo.

## 6. Reproducing the submission end to end

Run from the project root:

```powershell
.venv\Scripts\python.exe FULL_CODE\pipeline.py --data data --out submission\R5_predictions.csv
.venv\Scripts\python.exe FULL_CODE\generate_flags.py
.venv\Scripts\python.exe FULL_CODE\briefs.py
.venv\Scripts\python.exe FULL_CODE\make_demo_bundle.py
```

Score against the public labels (writes `score.json` at the root):

```powershell
.venv\Scripts\python.exe FULL_CODE\evaluate.py --submission submission\R5_predictions.csv --truth data\feedback_labels_train.csv
```

Reference baseline, for comparison only:

```powershell
.venv\Scripts\python.exe FULL_CODE\baseline\baseline.py
```

### Adding a new reporting week (real or demo)

Append the new rows to `data/feedback.csv`, add the week's row to
`data/week_calendar.csv`, then rerun the four reproduction commands above. The
detector walks calendar weeks from the data, so nothing is hard-coded. For a
synthetic next-week demo with a planted refrigeration incident:

```powershell
.venv\Scripts\python.exe FULL_CODE\make_next_week_demo.py
```

## 7. The jury detector command

`submission/detector_cmd.txt` contains exactly:

```
python FULL_CODE/detect.py --feedback {feedback} --as-of {asof} --out {out}
```

Properties, all enforced by tests: it reads every pack CSV only from the
`--feedback` folder; trains only from the public labelled sample; uses only
feedback with `created_at` up to that week's Sunday; never hard-codes dates,
week numbers, store ids or feedback ids; writes the official flag columns for
that week; and reproduces the submitted `R5_emerging_flags.csv` rows
byte-for-byte when run week by week (asserted by `run_checks.py`).

## 8. Running the app

```powershell
.venv\Scripts\python.exe -m streamlit run FULL_CODE\app.py
```

- Opens on the introductory landing page; **Explore dashboard** enters the
  existing Overview in one click; all views stay available in the top bar.
- **Ingest** accepts a CSV (one row per feedback record, header required,
  ≤2,000 rows), maps the feedback-text and store-code columns, and classifies
  rows through the same production pipeline. Ingestion needs the local `data/`
  folder; the cloud deployment intentionally ships without pack data and renders
  from the committed `FULL_CODE/demo/` bundle.
- The Store intelligence view covers all 60 stores: directory, searchable and
  sortable feedback table, per-store analysis, issue and severity mix, weekly
  trends, verbatim samples and week-range filtering.

## 9. Tests and quality gates

Run all three before every commit; CI-style, they must pass:

```powershell
.venv\Scripts\python.exe FULL_CODE\tests\test_actionability.py
.venv\Scripts\python.exe FULL_CODE\run_checks.py
.venv\Scripts\python.exe FULL_CODE\_ui_smoke.py
```

`run_checks.py` validates: prediction file coverage and legal values; flag file
schema and uniqueness; calendar-aligned weeks; both scored halves' flag budget
(≤3/week); the evidence rules (a)–(d) as the local evaluator applies them;
resolver invariants with synthetic positive and negative probes; and
byte-identical reproduction of submitted flags by the detector for every
flagged week.

## 10. Causality statement

Emerging-issue flags are computed causally: each week's flags use only feedback
with `created_at` up to that week's Sunday, and the submitted
`R5_emerging_flags.csv` is produced by running the same detector command week
by week over the stream. No future data, hard-coded identifiers or dates are
used anywhere in scoring, detection or brief generation.

## 11. Design notes for reviewers

- **Classifier:** TF-IDF word (1–2) + character (3–5) n-grams with channel
  one-hot; logistic regression with class balancing and taxonomy-example
  seeding for rare categories; duplicate texts predicted once (labels never
  conflict across duplicates).
- **Severity:** per-type labelled mode lifted to the taxonomy's policy floor,
  critical reserved for harm cues; safety/allergen/hygiene/misconduct classes
  are high regardless of volume.
- **Actionability:** four independent conditions (real issue, specific text,
  routeability, model agreement) in `actionability.py`, covered by unit tests.
- **Store resolution:** word-boundary full-name/locality matching recovers a
  store for 33.2% of blank-store records; total coverage 81.5%.
- **Detector:** per store × issue-type weekly counts normalized by store
  exposure, weekly-average baselines, momentum vs the previous week, chain-wide
  seasonality guard, slot-based budget of ≤3 flags/week, deterministic
  tie-breaking.
- **Honest validation:** predictions are validated on a time split (train early
  weeks, test later weeks) to mimic the hidden half; numbers are recorded in
  `FULL_CODE/EXPERIMENTS.md` rather than claimed from in-sample scores alone.
