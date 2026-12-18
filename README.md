# Saffron Pulse — R5 Voice-of-Store Engine

Turning Saffron Retail's messy, multi-channel, multilingual feedback stream into a
prioritised weekly action list routed to the right owner: every record classified
(issue type, severity, actionable), causal early-warning flags per store and week
with cited evidence, regional weekly briefs, department routing with a stated
escalation rule, and a Streamlit command centre demo.

Team: Zenith '26 — track RT-05, problem R5.

## Layout

```
project root/
├── README.md            this file
├── .gitignore           ignores data/, .venv/, models/, temp demo files
├── .streamlit/          locked light theme for the demo app
├── FULL_CODE/           all application source, tests and reference pack code
│   ├── pipeline.py            classifier + severity/actionable rules + classify_texts
│   ├── actionability.py       independent actionability conditions (PR #1)
│   ├── store_resolver.py      store recovery from names/localities in text
│   ├── detect.py              causal emerging-issue detector (jury command)
│   ├── generate_flags.py      week-by-week flag regeneration
│   ├── briefs.py             regional briefs, routing table, precision statement
│   ├── make_demo_bundle.py    committed cloud-demo bundle builder
│   ├── make_next_week_demo.py synthetic next-week demo pack generator
│   ├── app.py                 Streamlit UI (top nav incl. Ingest page)
│   ├── run_checks.py          submission invariant suite (run before commits)
│   ├── _ui_smoke.py           headless all-pages UI smoke test
│   ├── _probe.py              detector debug helper
│   ├── tests/                 unit tests (actionability)
│   ├── demo/                  committed aggregates for the cloud deployment
│   ├── output/                generated briefs, routing.csv, precision statement
│   ├── evaluate.py            official scorer (moved here from the pack root)
│   ├── baseline/              pack baseline (reference)
│   ├── sample_submission/     pack sample submission (reference)
│   ├── EXPERIMENTS.md         experiment log with evaluator numbers
│   ├── FINDINGS.md            data reconnaissance notes
│   └── PACK_README.md         original pack readme (reference)
└── submission/
    ├── R5_predictions.csv      one predicted label per feedback record
    ├── R5_emerging_flags.csv   weekly emerging-issue flags with evidence ids
    └── detector_cmd.txt        one-line causal detector command
```

## Getting the data

The pack's `data/` folder is deliberately git-ignored. Unzip
`R5_Voice_of_Store_Engine.zip` next to this README so that
`data/feedback.csv`, `data/feedback_labels_train.csv`,
`data/emerging_incidents_train.csv`, `data/issue_taxonomy.csv`,
`data/store_master.csv` and `data/week_calendar.csv` exist at the project root.
The detector also reads every pack file only from the folder that contains the
`--feedback` path.

## Environment

Python 3.12 project venv created with `uv` (the scorer and classifier need only
pandas, numpy and scikit-learn):

    uv venv --python 3.12 .venv
    uv pip install --python .venv\Scripts\python.exe pandas numpy scikit-learn
    uv pip install --python .venv\Scripts\python.exe streamlit plotly   # demo app only

On a slow network set `UV_HTTP_TIMEOUT=600` first. No secrets, keys, virtual
environments, models or pack data are committed.

## Reproducing the submission

    .venv\Scripts\python.exe FULL_CODE\pipeline.py --data data --out submission\R5_predictions.csv
    .venv\Scripts\python.exe FULL_CODE\generate_flags.py
    .venv\Scripts\python.exe FULL_CODE\briefs.py

Score against the public labels (writes score.json at the project root):

    .venv\Scripts\python.exe FULL_CODE\evaluate.py --submission submission\R5_predictions.csv --truth data\feedback_labels_train.csv

Reference baseline and pack sample, for comparison only:

    .venv\Scripts\python.exe FULL_CODE\baseline\baseline.py

Detector command (exactly the line in `submission/detector_cmd.txt`); it reads
every pack file from the folder containing `--feedback`, trains only from the
public labels and uses no hard-coded ids, dates or week numbers:

    python FULL_CODE/detect.py --feedback {feedback} --as-of {asof} --out {out}

## Tests

    .venv\Scripts\python.exe FULL_CODE\tests\test_actionability.py
    .venv\Scripts\python.exe FULL_CODE\run_checks.py
    .venv\Scripts\python.exe FULL_CODE\_ui_smoke.py

Run `run_checks.py` before every commit; it validates submission formats, flag
budgets in both scored halves, the evidence rules, resolver probes and
byte-identical reproduction of the submitted flags by the detector logic.

## Demo app

    .venv\Scripts\python.exe -m streamlit run FULL_CODE\app.py

The app navigates via a horizontal top bar. The **Ingest** page accepts a CSV
(one row per feedback record, header required, at most 2,000 rows), lets you map
the feedback-text and store-code columns, and classifies imported rows through
the same production pipeline as the weekly stream. Ingestion requires the local
pack `data/` folder; the cloud deployment intentionally ships without pack data
and renders from the committed `FULL_CODE/demo/` bundle.

## Results snapshot

Official evaluator on the public labels: classification 0.9125 (issue-type
macro-F1 1.0000 in-sample, severity weighted-F1 0.7363, actionable F1 0.9138),
lead score 0.6667 with the public worked incident flagged two weeks before the
naive detector, primary score 0.8142. Precision statement: 99.1% of escalated
records and 99.6% of high/critical escalations were truly actionable. Honest
time-split validation sits at 0.7978 composite. Full history:
`FULL_CODE/EXPERIMENTS.md`.

## Causality statement

Our emerging-issue flags are computed causally: each week's flags use only
feedback with `created_at` up to that week's Sunday, and the submitted
`R5_emerging_flags.csv` is produced by running the same detector command week
by week over the stream. No future data, hard-coded ids or dates are used.
