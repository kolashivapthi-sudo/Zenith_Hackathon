# R5 — Voice-of-Store Engine (Saffron Retail Group)

Turning Saffron Retail's messy, multi-channel, multilingual feedback stream into a
prioritised weekly action list routed to the right owner.

Team: Zenith '26 (track RT-05 / R5).

## Status

Phase 0 — pipeline scaffold. A valid baseline submission exists in `submission/`
and `evaluate.py` runs against it. All code lives in `FULL_CODE/`.

## Layout

```
R5_Voice_of_Store_Engine/
├── README.md            this file (our own readme)
├── PACK_README.md       the original pack readme, kept for reference
├── submission/
│   ├── R5_predictions.csv      one predicted label per feedback record
│   ├── R5_emerging_flags.csv   weekly emerging-issue flags with evidence ids
│   └── detector_cmd.txt        one-line causal detector command
├── FULL_CODE/           all of our code (classifier, detector, reports, app)
├── evaluate.py          official scorer (part of the pack)
├── baseline/            pack baseline (reference only)
├── sample_submission/   pack sample (reference only)
└── data/                pack data — NOT committed (see below)
```

## Getting the data

The pack's `data/` folder is git-ignored to keep the repo light. Unzip
`R5_Voice_of_Store_Engine.zip` so that `data/feedback.csv`,
`data/feedback_labels_train.csv`, `data/issue_taxonomy.csv`,
`data/store_master.csv`, `data/week_calendar.csv` and
`data/emerging_incidents_train.csv` sit next to this README. `evaluate.py`
expects `data/` in the same place.

## Running

Reproduce the whole submission (predictions, flags, detector command):

    .venv\Scripts\python.exe FULL_CODE\pipeline.py --data data --out submission\R5_predictions.csv
    .venv\Scripts\python.exe FULL_CODE\generate_flags.py

Generate regional briefs, routing table and precision statement
(reads submission outputs and score.json; no training):

    .venv\Scripts\python.exe FULL_CODE\briefs.py

Run the invariant test suite (do this before every commit):

    .venv\Scripts\python.exe FULL_CODE\run_checks.py

Demo app (Streamlit command centre; needs `streamlit` and `plotly` in the venv):

    .venv\Scripts\python.exe -m streamlit run FULL_CODE\app.py

The app navigates via a horizontal top bar. The **Ingest** page accepts a CSV
(one row per feedback record, header required, at most 2,000 rows), lets you
map the feedback-text and store-code columns, and classifies the imported rows
through the same production pipeline as the weekly stream (issue type,
severity, actionability). Ingestion requires the pack `data/` folder, so it
works locally and not on the cloud demo deployment, which intentionally ships
without the pack data.

Score it against the public labels:

    .venv\Scripts\python.exe evaluate.py --submission submission\R5_predictions.csv --truth data\feedback_labels_train.csv

Detector command (the line in `submission/detector_cmd.txt`), single-week causal run:

    python FULL_CODE/detect.py --feedback {feedback} --as-of {asof} --out {out}

Python setup (the system Python 3.14 lacks prebuilt wheels for some packages,
so we use a project venv on Python 3.12, created with `uv`):

    uv venv --python 3.12 .venv
    uv pip install --python .venv\Scripts\python.exe pandas numpy scikit-learn

(If your network is slow, set `UV_HTTP_TIMEOUT=600` first.)

- Regenerate the submission from the baseline (reference):
  `.venv\Scripts\python.exe baseline\baseline.py`
- Score the current submission against the public labels:
  `.venv\Scripts\python.exe evaluate.py --submission submission/R5_predictions.csv --truth data/feedback_labels_train.csv`
- Read the score: `python -m json.tool score.json`

`streamlit` and `plotly` are needed only for the demo app (Phase 6).

## Causality statement

Our emerging-issue flags are computed causally: each week's flags use only
feedback with `created_at` up to that week's Sunday, and the submitted
`R5_emerging_flags.csv` is produced by running the same detector command week by
week over the stream.
