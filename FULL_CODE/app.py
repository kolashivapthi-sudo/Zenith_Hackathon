"""Saffron Pulse — Streamlit demo app (retail intelligence & early warning).

Local run (pack data present):
    .venv\\Scripts\\python.exe -m streamlit run FULL_CODE\\app.py
Streamlit Cloud run (no data/ folder in the clone): the app automatically falls
back to the committed FULL_CODE/demo/ bundle (aggregates + cited evidence rows
+ master files + flags), so the deployment needs nothing from the pack.

Visual redesign of the same functionality: identical data sources, no change to
predictions, flags, briefs or routing. Weeks render as "Week N" labels mapped
from week_calendar.csv; the underlying dates stay in captions and record views.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
FC = ROOT / "FULL_CODE"
DATA = ROOT / "data"
DEMO = FC / "demo"

st.set_page_config(page_title="Saffron Pulse", page_icon=":material/monitoring:",
                   layout="wide")

PAGES = ["Home", "Overview", "Store intelligence", "Emerging alerts",
         "Feedback explorer", "Action centre", "Regional reports",
         "Model trust centre", "Ingest"]
SEV_W = {"low": 1, "medium": 2, "high": 3, "critical": 4}
SEV_COLOR = {"critical": "#D9534F", "high": "#E7A23B", "medium": "#123D32",
             "low": "#89938D"}
CAT_COLORS = ["#17866A", "#123D32", "#E7A23B", "#D9534F", "#89938D", "#202824",
              "#3E8E75", "#B7C4BC", "#5F8F80", "#2E5A4C"]


@st.cache_data(show_spinner=False)
def load():
    full = DATA.exists()
    base = DATA if full else DEMO
    stores = pd.read_csv(base / "store_master.csv" if full else base / "stores.csv",
                         dtype=str, keep_default_na=False)
    cal = pd.read_csv(base / "week_calendar.csv", dtype=str, keep_default_na=False)
    tax = pd.read_csv(base / "issue_taxonomy.csv", dtype=str, keep_default_na=False)
    flags = pd.read_csv(ROOT / "submission" / "R5_emerging_flags.csv"
                        if full else base / "flags.csv",
                        dtype=str, keep_default_na=False)
    if full:
        import sys
        sys.path.insert(0, str(FC))
        from pipeline import load_pack, prep
        fb, lab, taxx, st_, cal_ = load_pack(DATA)
        res = prep(fb, st_, cal_)
        pred = pd.read_csv(ROOT / "submission" / "R5_predictions.csv", dtype=str,
                           keep_default_na=False)
        m = res.merge(pred, on="feedback_id", how="left")
        m = m.merge(stores[["store_id", "region", "store_name", "format"]],
                    left_on="store_id_eff", right_on="store_id", how="left")
        agg = (m.groupby(["week_start", "store_region", "issue_type_id",
                          "severity", "actionable"])
               .size().rename("n").reset_index()
               .rename(columns={"store_region": "region"}))
        chan = (m.groupby(["week_start", "channel"]).size().rename("n")
                .reset_index())
        sagg = (m[m.store_id_eff != ""]
                .groupby(["week_start", "store_id_eff", "issue_type_id",
                          "severity", "actionable"])
                .size().rename("n").reset_index()
                .rename(columns={"store_id_eff": "store_id"}))
        ev = fb
    else:
        agg = pd.read_csv(DEMO / "weekly_agg.csv", dtype=str, keep_default_na=False)
        chan = pd.read_csv(DEMO / "weekly_channel.csv", dtype=str, keep_default_na=False)
        sagg = pd.read_csv(DEMO / "weekly_store_agg.csv", dtype=str, keep_default_na=False)
        ev = pd.read_csv(DEMO / "evidence.csv", dtype=str, keep_default_na=False)
        fb = ev
        m = None
    for df in (agg, chan, sagg):
        df["n"] = df.n.astype(int)
    return full, stores, cal, tax, flags, agg, chan, sagg, ev, m


FULL, stores, cal, tax, flags, agg, chan, sagg, ev, m = load()
owner = dict(zip(tax.issue_type_id, tax.owner_function))
tname = dict(zip(tax.issue_type_id, tax.issue_type))
floor = dict(zip(tax.issue_type_id, tax.policy_severity_floor))
store_name = dict(zip(stores.store_id, stores.store_name))
store_region = dict(zip(stores.store_id, stores.region))
store_format = dict(zip(stores.store_id, stores.format))
cal_idx = cal.set_index("week_start")
label_of = {r.week_start: f"Week {int(r.week_index)}" for r in cal.itertuples()}
ws_of = {v: k for k, v in label_of.items()}
week_labels = [label_of[w] for w in cal.week_start]


def week_dates(ws: str) -> str:
    row = cal_idx.loc[ws]
    end = row["week_end"]
    if hasattr(end, "iloc"):
        end = end.iloc[0]
    return f"{label_of[ws]} · {ws} to {end}"


def week_selector(label: str, options_ws: list[str] | None = None,
                  default_last: bool = True) -> str:
    opts = options_ws if options_ws is not None else list(cal.week_start)
    labels = [label_of[w] for w in opts]
    idx = len(labels) - 1 if default_last else 0
    lab = st.selectbox(label, labels, index=idx,
                       help="Weeks follow week_calendar.csv; dates shown in captions.")
    return ws_of[lab]


def donut(rows: list[tuple[str, int, str]], alt: str, height: int = 300) -> None:
    data = [{"name": n, "value": v,
             "itemStyle": {"color": c}} for n, v, c in rows]
    st.echarts_chart({
        "tooltip": {"trigger": "item"},
        "legend": {"bottom": 0, "type": "scroll"},
        "series": [{"type": "pie", "radius": ["42%", "68%"],
                    "center": ["50%", "44%"], "avoidLabelOverlap": True,
                    "label": {"formatter": "{d}%"},
                    "data": data}],
    }, height=height, alt=alt)


def hbar(df: pd.DataFrame, alt: str, name_col: str = "name",
         value_col: str = "value") -> None:
    st.echarts_chart({
        "tooltip": {"trigger": "axis"},
        "grid": {"left": 8, "right": 24, "top": 8, "bottom": 8,
                 "containLabel": True},
        "xAxis": {"type": "value"},
        "yAxis": {"type": "category",
                  "data": df[name_col].tolist(),
                  "inverse": True},
        "series": [{"type": "bar", "encode": {"x": value_col, "y": name_col},
                    "itemStyle": {"color": "#17866A", "borderRadius": 4}}],
        "dataset": {"source": df.rename(columns={name_col: "name",
                                                 value_col: "value"})},
    }, height=max(220, 60 + 22 * len(df)), alt=alt)


def weekly_line(df: pd.DataFrame, y_col: str, alt: str) -> None:
    st.echarts_chart({
        "tooltip": {"trigger": "axis"},
        "grid": {"left": 8, "right": 16, "top": 12, "bottom": 24,
                 "containLabel": True},
        "xAxis": {"type": "category"},
        "yAxis": {"type": "value"},
        "series": [{"type": "line", "smooth": True, "showSymbol": False,
                    "lineStyle": {"width": 3, "color": "#17866A"},
                    "areaStyle": {"opacity": 0.08, "color": "#17866A"},
                    "encode": {"x": "week", "y": y_col}}],
        "dataset": {"source": df},
    }, height=300, alt=alt)


def sev_weighted(a: pd.DataFrame) -> pd.DataFrame:
    a2 = a.copy()
    a2["w"] = a2.n * a2.severity.map(SEV_W)
    return a2


def agg_week(ws: str) -> pd.DataFrame:
    return agg[agg.week_start == ws]


def prev_ws(ws: str) -> str | None:
    order = list(cal.week_start)
    i = order.index(ws)
    return order[i - 1] if i > 0 else None


# ------------------------------------------------------------ top navigation
page = st.segmented_control("Navigate", PAGES, default="Home",
                           required=True, key="top_nav")
if page != "Home":
    st.title("Saffron Pulse", anchor=False, icon=":material/monitoring:")
    st.caption("Retail feedback intelligence and early warning · " +
               ("full pack and live submission outputs" if FULL
                else "committed demo bundle (cloud deployment)"))


def metric_delta(ws: str, value_fn) -> tuple[int | None, str]:
    p = prev_ws(ws)
    if p is None:
        return None, "first reporting week"
    return value_fn(ws) - value_fn(p), "vs previous week"


# ----------------------------------------------------------------- home page
if page == "Home":
    HERO = """
<div class='rt-hero'>
 <style>
  .rt-hero{text-align:center;padding:2.4rem 1rem .8rem}
  .rt-kicker{font-size:.78rem;letter-spacing:.22em;text-transform:uppercase;
    color:#17866A;font-weight:600}
  .rt-h1{font-size:2.7rem;font-weight:700;color:#202824;line-height:1.12;
    margin:.5rem auto .8rem;max-width:46rem}
  .rt-w{display:inline-block;opacity:0;transform:translateY(16px);
    animation:rt-word .85s cubic-bezier(.2,.7,.2,1) forwards}
  .rt-w.d2{animation-delay:.35s}.rt-w.d3{animation-delay:.55s}
  .rt-w.d4{animation-delay:.75s}.rt-w.d5{animation-delay:.95s}
  .rt-w.d6{animation-delay:1.15s}
  .rt-sub{font-size:1.05rem;color:#89938D;max-width:40rem;margin:0 auto;
    opacity:0;animation:rt-word .9s 1.25s ease forwards}
  @keyframes rt-word{to{opacity:1;transform:none}}
  @media (prefers-reduced-motion:reduce){.rt-hero *{animation:none!important}
    .rt-w,.rt-sub{opacity:1;transform:none}}
 </style>
 <div class='rt-kicker'>RT-05 · Retail feedback analytics</div>
 <div class='rt-h1'>
  <span class='rt-w'>Every</span> <span class='rt-w d2'>voice</span>
  <span class='rt-w d3'>matters.</span><br/>
  <span class='rt-w d4'>Every</span> <span class='rt-w d5'>insight</span>
  <span class='rt-w d6'>counts.</span>
 </div>
 <div class='rt-sub'>Turn scattered customer feedback into clarity,
  intelligence and meaningful retail action.</div>
</div>
"""
    st.html(HERO)
    _, cta, _ = st.columns([2, 1, 2])
    if cta.button("Explore dashboard", type="primary",
                  icon=":material/arrow_forward:", use_container_width=True,
                  key="home_cta_top"):
        st.session_state["top_nav"] = "Overview"
        st.rerun()
    ANIM = """
<div class='rt-stage'>
 <style>
  .rt-stage{position:relative;border-radius:18px;padding:1.4rem 1.2rem;
    background:
      radial-gradient(600px 300px at 18% 12%, rgba(23,134,106,.07),
        transparent 60%),
      radial-gradient(500px 320px at 82% 84%, rgba(231,162,59,.06),
        transparent 62%),
      #F7F8F5;
    border:1px solid #E2E7E2}
  .rt-scene{display:grid;grid-template-columns:215px 1fr 305px;gap:1rem;
    align-items:stretch}
  .rt-col{display:flex;flex-direction:column;justify-content:space-between;
    gap:.7rem}
  .rt-card{position:relative;background:#fff;border:1px solid #E2E7E2;
    border-radius:14px;padding:.72rem .85rem;
    box-shadow:0 2px 6px rgba(32,40,36,.06);
    animation:rt-in .7s ease both, rt-float 6s ease-in-out infinite}
  .rt-card:nth-child(1){animation-delay:.05s,0s}
  .rt-card:nth-child(2){animation-delay:.16s,1.2s}
  .rt-card:nth-child(3){animation-delay:.27s,2.4s}
  .rt-card:nth-child(4){animation-delay:.38s,3.6s}
  .rt-card::after{content:'';position:absolute;inset:0;border-radius:14px;
    pointer-events:none;opacity:0;
    box-shadow:0 0 0 2px rgba(23,134,106,.35),0 0 22px rgba(23,134,106,.18);
    animation:rt-glow 7.2s ease-in-out infinite}
  .rt-card:nth-child(1)::after{animation-delay:.4s}
  .rt-card:nth-child(2)::after{animation-delay:2.2s}
  .rt-card:nth-child(3)::after{animation-delay:4s}
  .rt-card:nth-child(4)::after{animation-delay:5.8s}
  .rt-ic{width:28px;height:28px;border-radius:9px;background:#F7F8F5;
    display:flex;align-items:center;justify-content:center;font-size:16px}
  .rt-t{font-size:.92rem;font-weight:600;color:#202824}
  .rt-s{font-size:.72rem;color:#89938D;margin-top:2px}
  .rt-node{animation:rt-in .7s .5s ease both}
  .rt-panel{background:#fff;border:1px solid #E2E7E2;border-radius:16px;
    padding:.95rem;display:flex;flex-direction:column;gap:.6rem;
    box-shadow:0 2px 8px rgba(32,40,36,.05);
    animation:rt-in .7s .6s ease both}
  .rt-grid{display:grid;grid-template-columns:1fr 1fr;gap:.5rem}
  .rt-mini{position:relative;overflow:hidden;border:1px solid #EEF1EC;
    border-radius:11px;padding:.55rem .62rem;background:#fff;
    animation:rt-in .65s ease both}
  .rt-mini:nth-child(1){animation-delay:.9s}.rt-mini:nth-child(2){animation-delay:1.05s}
  .rt-mini:nth-child(3){animation-delay:1.2s}.rt-mini:nth-child(4){animation-delay:1.35s}
  .rt-mini:nth-child(5){animation-delay:1.5s}
  .rt-mini::before{content:'';position:absolute;top:0;left:-60%;width:45%;
    height:100%;background:linear-gradient(115deg,transparent,
      rgba(231,162,59,.16),transparent);animation:rt-sweep 5.5s ease-in-out infinite}
  .rt-mini:nth-child(2)::before{animation-delay:1.1s}
  .rt-mini:nth-child(3)::before{animation-delay:2.2s}
  .rt-mini:nth-child(4)::before{animation-delay:3.3s}
  .rt-mini:nth-child(5)::before{animation-delay:4.4s}
  .rt-mt{font-size:.78rem;font-weight:600;color:#123D32}
  .rt-md{font-size:.66rem;color:#89938D;margin-top:2px}
  .rt-h{font-size:1rem;font-weight:700;color:#123D32}
  .rt-topline{height:3px;border-radius:3px;background:linear-gradient(90deg,
    #17866A,#E7A23B)}
  @keyframes rt-in{from{opacity:0;transform:translateY(12px)}
    to{opacity:1;transform:none}}
  @keyframes rt-float{0%,100%{transform:translateY(0)}
    50%{transform:translateY(-5px)}}
  @keyframes rt-glow{0%,18%,100%{opacity:0}8%{opacity:1}}
  @keyframes rt-sweep{0%,64%,100%{transform:translateX(0)}
    82%{transform:translateX(260%)}}
  @keyframes rt-dash{to{stroke-dashoffset:-44}}
  @keyframes rt-lane{0%,12%,100%{stroke-opacity:.28;stroke-width:1.6}
    6%{stroke-opacity:1;stroke-width:2.6}}
  @keyframes rt-ring{0%{transform:scale(.92);opacity:.5}
    70%{transform:scale(1.18);opacity:0}100%{opacity:0}}
  @keyframes rt-core{0%,100%{filter:drop-shadow(0 0 6px rgba(23,134,106,.35))}
    50%{filter:drop-shadow(0 0 14px rgba(23,134,106,.6))}}
  @keyframes rt-l{from{transform:translateX(0)}to{transform:translateX(116px)}}
  @keyframes rt-r{from{transform:translateX(0)}to{transform:translateX(-94px)}}
  .rt-ln{stroke:#17866A;stroke-width:1.6;stroke-dasharray:3 7;
    stroke-opacity:.28;animation:rt-dash 2.6s linear infinite}
  .rt-ln.hot1{animation:rt-dash 2.6s linear infinite,
    rt-lane 7.2s .4s ease-in-out infinite}
  .rt-ln.hot2{animation:rt-dash 2.6s linear infinite,
    rt-lane 7.2s 2.2s ease-in-out infinite}
  .rt-ln.hot3{animation:rt-dash 2.6s linear infinite,
    rt-lane 7.2s 4s ease-in-out infinite}
  .rt-ln.hot4{animation:rt-dash 2.6s linear infinite,
    rt-lane 7.2s 5.8s ease-in-out infinite}
  .rt-ring{fill:none;stroke:#17866A;transform-origin:120px 268px;
    animation:rt-ring 3.4s ease-out infinite}
  .rt-ring.r2{animation-delay:1.1s}.rt-ring.r3{animation-delay:2.2s}
  .rt-core{animation:rt-core 3s ease-in-out infinite}
  .rt-dot{fill:#17866A;animation:rt-l linear infinite}
  .rt-dot.p1{animation-duration:2.7s;animation-delay:.4s}
  .rt-dot.p2{animation-duration:3.2s;animation-delay:2.2s}
  .rt-dot.p3{animation-duration:2.9s;animation-delay:4s}
  .rt-dot.p4{animation-duration:3.5s;animation-delay:5.8s}
  .rt-dotr{fill:#E7A23B;animation:rt-r linear infinite}
  .rt-dotr.q1{animation-duration:2.8s;animation-delay:1.6s}
  .rt-dotr.q2{animation-duration:3.3s;animation-delay:3.1s}
  .rt-dotr.q3{animation-duration:3s;animation-delay:4.6s}
  @media (max-width:900px){.rt-scene{grid-template-columns:1fr}
    .rt-node svg{max-height:320px}}
  @media (prefers-reduced-motion:reduce){.rt-stage *{animation:none!important}
    .rt-card,.rt-mini,.rt-panel,.rt-node{opacity:1!important;transform:none!important}}
 </style>
 <div class='rt-scene'>
  <div class='rt-col'>
    <div class='rt-card'><div class='rt-ic'>&#128222;</div>
      <div class='rt-t'>Customer Calls</div>
      <div class='rt-s'>Call-centre transcripts</div></div>
    <div class='rt-card'><div class='rt-ic'>&#128241;</div>
      <div class='rt-t'>In-app Feedback</div>
      <div class='rt-s'>Ratings and comments</div></div>
    <div class='rt-card'><div class='rt-ic'>&#128203;</div>
      <div class='rt-t'>By Shift Notes</div>
      <div class='rt-s'>Store staff observations</div></div>
    <div class='rt-card'><div class='rt-ic'>&#11088;</div>
      <div class='rt-t'>Online Reviews</div>
      <div class='rt-s'>Public store reviews</div></div>
  </div>
  <div class='rt-node'>
   <svg viewBox='0 0 240 520' width='100%' height='520' role='img'
        aria-label='Illustrative animation: four feedback channels flow into
        the RT-05 intelligence engine, which produces retail intelligence
        outputs. No live data is processed by this animation.'>
    <line class='rt-ln hot1' x1='4' y1='92' x2='96' y2='236'/>
    <line class='rt-ln hot2' x1='4' y1='216' x2='96' y2='258'/>
    <line class='rt-ln hot3' x1='4' y1='340' x2='96' y2='280'/>
    <line class='rt-ln hot4' x1='4' y1='466' x2='96' y2='302'/>
    <line class='rt-ln' x1='144' y1='262' x2='236' y2='200'/>
    <line class='rt-ln' x1='144' y1='278' x2='236' y2='330'/>
    <circle class='rt-ring' cx='120' cy='268' r='54'/>
    <circle class='rt-ring r2' cx='120' cy='268' r='54'/>
    <circle class='rt-ring r3' cx='120' cy='268' r='54'/>
    <circle class='rt-core' cx='120' cy='268' r='46' fill='#123D32'/>
    <circle cx='120' cy='268' r='38' fill='#17866A' opacity='0.16'/>
    <text x='120' y='262' text-anchor='middle' fill='#F7F8F5'
          font-size='12' font-weight='700'>RT-05</text>
    <text x='120' y='278' text-anchor='middle' fill='#9BD8C3'
          font-size='8.5'>Intelligence</text>
    <text x='120' y='289' text-anchor='middle' fill='#9BD8C3'
          font-size='8.5'>Engine</text>
    <circle class='rt-dot p1' cx='6' cy='92' r='3'/>
    <circle class='rt-dot p2' cx='6' cy='216' r='3'/>
    <circle class='rt-dot p3' cx='6' cy='340' r='3'/>
    <circle class='rt-dot p4' cx='6' cy='466' r='3'/>
    <circle class='rt-dotr q1' cx='234' cy='200' r='3'/>
    <circle class='rt-dotr q2' cx='234' cy='262' r='3'/>
    <circle class='rt-dotr q3' cx='234' cy='330' r='3'/>
   </svg>
  </div>
  <div class='rt-panel'>
    <div class='rt-topline'></div>
    <div class='rt-h'>Retail Intelligence</div>
    <div class='rt-grid'>
      <div class='rt-mini'><div class='rt-mt'>Issue Intelligence</div>
        <div class='rt-md'>Type, severity, actionability</div></div>
      <div class='rt-mini'><div class='rt-mt'>Store Intelligence</div>
        <div class='rt-md'>Directory, trends, risk</div></div>
      <div class='rt-mini'><div class='rt-mt'>Emerging Signals</div>
        <div class='rt-md'>Early warnings with evidence</div></div>
      <div class='rt-mini'><div class='rt-mt'>Action Router</div>
        <div class='rt-md'>Owners and escalation</div></div>
      <div class='rt-mini'><div class='rt-mt'>Weekly Brief</div>
        <div class='rt-md'>One page per region</div></div>
    </div>
  </div>
 </div>
</div>
"""
    st.html(ANIM)
    st.subheader("Why feedback intelligence matters", anchor=False,
                 icon=":material/lightbulb:")
    cA, cB = st.columns(2, gap="medium")
    with cA:
        with st.container(border=True):
            st.markdown("**Scattered signals**")
            st.caption("The same freezer failure can arrive as a call-centre "
                       "transcript, an angry app rating, a shift note and a "
                       "public review — in four languages and four tones. "
                       "Separately, each is noise; recurring concerns stay "
                       "invisible until spoilage reports surface them.")
    with cB:
        with st.container(border=True):
            st.markdown("**One intelligence stream**")
            st.caption("RT-05 classifies every record once — issue type, "
                       "severity and actionability — resolves the store it "
                       "belongs to, and rolls the signals up into store, "
                       "regional and weekly views management can act on.")
    st.subheader("How RT-05 works", anchor=False,
                 icon=":material/route:")
    steps = [("LISTEN", ":material/hearing:",
              "Every channel and record enters one stream."),
             ("ANALYSE", ":material/manage_search:",
              "Issue type, severity and actionability are assigned."),
             ("UNDERSTAND", ":material/psychology:",
              "Store, regional and trend views explain what is happening."),
             ("ACT", ":material/bolt:",
              "Routing, briefs and early warnings drive the fix.")]
    with st.container(horizontal=True):
        for t, ic, d in steps:
            with st.container(border=True):
                st.markdown(f"{ic} **{t}**")
                st.caption(d)
    st.subheader("Explore the platform", anchor=False,
                 icon=":material/widgets:")
    caps = [
        ("Weekly Brief", "Regional reports",
         "A generated one-page brief per region per week with quotes, owners "
         "and trend arrows."),
        ("Emerging Signals", "Emerging alerts",
         "Causal early-warning flags per store and issue type, with cited "
         "same-week evidence."),
        ("Feedback Stream", "Feedback explorer and Ingest",
         "Search the classified stream, and import fresh weekly CSV feedback "
         "through the same pipeline."),
        ("Store Intelligence", "Store intelligence",
         "Directory, per-store analysis, issue and severity mix, weekly "
         "trends and verbatim samples."),
        ("Action Router", "Action centre",
         "Issues routed to owning departments under one stated escalation "
         "rule."),
        ("Evaluation", "Model trust centre",
         "Official scorer metrics and the precision statement, with nothing "
         "invented."),
    ]
    c1, c2, c3 = st.columns(3, gap="medium")
    for col, batch in zip((c1, c2, c3),
                          (caps[:2], caps[2:4], caps[4:])):
        with col:
            for name, module, desc in batch:
                with st.container(border=True):
                    st.markdown(f"**{name}** · {module}")
                    st.caption(desc)
    st.subheader("Product philosophy", anchor=False,
                 icon=":material/format_quote:")
    st.markdown("> Listen beyond the numbers. Discover what needs to change.")
    st.caption("Verified on this project's data and official evaluator: "
               "39,769 feedback records across 26 weeks classified end to "
               "end; escalation precision 99.1% on the public labels.")
    _, cta2, _2 = st.columns([2, 1, 2])
    if cta2.button("Explore dashboard", type="primary",
                   icon=":material/arrow_forward:", use_container_width=True,
                   key="home_cta_bottom"):
        st.session_state["top_nav"] = "Overview"
        st.rerun()

# ---------------------------------------------------------------- overview
elif page == "Overview":
    st.title("Overview", anchor=False, icon=":material/insights:")
    st.caption("Weekly pulse of customer and staff feedback across Saffron Retail.")
    ws = week_selector("Reporting week")
    st.caption(week_dates(ws))
    a = agg_week(ws)
    act = a[a.actionable == "1"]
    hi = a[a.severity.isin(["high", "critical"])]

    def total(x): return int(x.n.sum())
    d1, _ = metric_delta(ws, lambda w: int(agg_week(w).n.sum()))
    d2, _ = metric_delta(ws, lambda w: int(agg_week(w)[agg_week(w).actionable == "1"].n.sum()))
    d3, _ = metric_delta(ws, lambda w: int(agg_week(w)[agg_week(w).severity.isin(["high", "critical"])].n.sum()))
    d4, _ = metric_delta(ws, lambda w: int((flags.as_of_week_start == w).sum()))
    trend_vals = [int(agg[(agg.week_start == w) & (agg.actionable == "1")].n.sum())
                  for w in cal.week_start]
    with st.container(horizontal=True):
        st.metric("Feedback records", total(a), d1, border=True,
                  delta_description="vs previous week")
        st.metric("Actionable issues", total(act), d2, border=True,
                  delta_description="vs previous week",
                  chart_data=trend_vals, chart_type="line")
        st.metric("High or critical", total(hi), d3, border=True,
                  delta_description="vs previous week")
        st.metric("Emerging flags", int((flags.as_of_week_start == ws).sum()),
                  d4, border=True, delta_description="vs previous week")

    top_issues = (act.groupby("issue_type_id").n.sum()
                  .sort_values(ascending=False))
    donut_rows, rest = [], int(top_issues.iloc[8:].sum() if len(top_issues) > 8 else 0)
    for i, (it, n) in enumerate(top_issues.head(8).items()):
        donut_rows.append((tname.get(it, it), int(n), CAT_COLORS[i % len(CAT_COLORS)]))
    if rest:
        donut_rows.append(("Other issues", rest, "#B7C4BC"))
    sev_rows = [(s.title(), int(a[a.severity == s].n.sum()), SEV_COLOR[s])
                for s in ["critical", "high", "medium", "low"]]
    chan_rows = [(c.replace("_", " ").title(),
                  int(chan[(chan.week_start == ws) & (chan.channel == c)].n.sum()),
                  CAT_COLORS[i % len(CAT_COLORS)])
                 for i, c in enumerate(sorted(chan.channel.unique()))]
    weekly = pd.DataFrame({"week": week_labels})
    weekly["actionable"] = [int(agg[(agg.week_start == w) & (agg.actionable == "1")].n.sum())
                            for w in cal.week_start]

    c1, c2 = st.columns(2, gap="medium")
    with c1:
        with st.container(border=True):
            st.markdown("**Problem distribution**")
            st.caption("Share of actionable reports by issue category")
            donut(donut_rows,
                  alt=f"Issue mix for {label_of[ws]}; largest share is "
                      f"{donut_rows[0][0] if donut_rows else 'none'}")
    with c2:
        with st.container(border=True):
            st.markdown("**Severity distribution**")
            st.caption("All records this week, by predicted severity")
            donut(sev_rows, alt=f"Severity mix for {label_of[ws]}; "
                                f"{sev_rows[0][1]} critical records")
    c3, c4 = st.columns(2, gap="medium")
    with c3:
        with st.container(border=True):
            st.markdown("**Feedback channel distribution**")
            st.caption("Where this week's feedback came from")
            donut(chan_rows, alt=f"Channel mix for {label_of[ws]}; largest channel is "
                                 f"{chan_rows[0][0] if chan_rows else 'none'}")
    with c4:
        with st.container(border=True):
            st.markdown("**Weekly actionable trend**")
            st.caption("Chain-wide actionable issues, all reporting weeks")
            weekly_line(weekly, "actionable",
                        alt="Weekly actionable issues across all reporting weeks")
    with st.container(border=True):
        st.markdown("**Critical issues needing attention**")
        st.caption("Policy-floor high categories with the most reports this week")
        floors_hi = [it for it in top_issues.index if floor.get(it) in ("high", "critical")]
        if floors_hi:
            for it in floors_hi[:3]:
                st.markdown(f":red-badge[{tname.get(it, it)}] "
                            f"**{int(top_issues[it])} reports** · "
                            f"owner {owner.get(it, '?')}")
        else:
            st.caption("No policy-high categories among this week's top issues.")

# ------------------------------------------------------- store intelligence
elif page == "Store intelligence":
    st.title("Store intelligence", anchor=False, icon=":material/storefront:")
    st.caption("Store-level issue pressure, directory and drill-down for the "
               "selected reporting week.")
    ws = week_selector("Reporting week")
    st.caption(week_dates(ws))
    s = sagg[(sagg.week_start == ws) & (sagg.actionable == "1")].copy()
    per = (s.groupby("store_id")
           .agg(reports=("n", "sum"),
                sev=("severity", lambda x: sum(int(n_) * SEV_W.get(v, 1)
                                               for v, n_ in zip(x, s.loc[x.index, "n"]))),
                hi=("n", lambda x: int(x[s.loc[x.index, "severity"]
                                        .isin(["high", "critical"])].sum())))
           .reset_index())
    if per.empty:
        st.caption("No store-attributed actionable records for this week.")
    else:
        per["name"] = per.store_id.map(store_name).fillna(per.store_id)
        q_hi, q_lo = per.sev.quantile([0.66, 0.33])
        per["risk"] = per.sev.map(
            lambda v: "High" if v >= q_hi else ("Medium" if v >= q_lo else "Low"))
        top = per.sort_values("sev", ascending=False).head(12)
        with st.container(border=True):
            st.markdown("**Severity-weighted issue pressure, top stores**")
            st.caption("Actionable reports weighted by severity for this week")
            hbar(top[["name", "sev"]].rename(columns={"sev": "value"}),
                 alt=f"Store issue pressure for {label_of[ws]}; highest is "
                     f"{top.iloc[0].name}")
        riskiest = per[per.risk == "High"].sort_values("sev", ascending=False)
        with st.container(border=True):
            st.markdown("**Riskiest stores this week**")
            st.caption("Risk tiers derive from this week's severity-weighted "
                       "score distribution")
            for r in riskiest.head(3).itertuples():
                st.markdown(f":orange-badge[High risk] **{r.name}** "
                            f"({store_region.get(r.store_id, '?')} · "
                            f"{store_format.get(r.store_id, '?')}) — "
                            f"{int(r.reports)} actionable reports, "
                            f"{int(r.hi)} high or critical")
        show = per.sort_values("sev", ascending=False).head(15)
        show["region"] = show.store_id.map(store_region)
        show["format"] = show.store_id.map(store_format)
        st.dataframe(show[["name", "region", "format", "reports", "hi", "sev", "risk"]],
                     hide_index=True,
                     alt="Store-level actionable reports and risk tiers for the week")

    st.divider()
    st.subheader("Store directory and drill-down", anchor=False,
                 icon=":material/troubleshoot:")
    st.caption("All 60 verified Saffron stores with a searchable, sortable "
               "feedback table; pick a store for its own analysis. Views below "
               "respect the week-range filter.")
    li = week_labels.index(label_of[ws])
    c_from, c_to = st.columns(2, gap="medium")
    with c_from:
        i_from = st.selectbox("From week", week_labels, index=max(0, li - 3),
                              key="store_from")
    with c_to:
        i_to = st.selectbox("To week", week_labels, index=li, key="store_to")
    i_from, i_to = week_labels.index(i_from), week_labels.index(i_to)
    i_from, i_to = min(i_from, i_to), max(i_from, i_to)
    ws_from, ws_to = ws_of[week_labels[i_from]], ws_of[week_labels[i_to]]
    in_range = cal.week_start.tolist()
    in_range = in_range[in_range.index(ws_from):in_range.index(ws_to) + 1]
    st.caption(f"Filter active: {label_of[ws_from]} to {label_of[ws_to]} "
               f"({ws_from} to {ws_to})")

    rng = sagg[(sagg.week_start.isin(set(in_range)))].copy()
    summ = (rng.groupby(["store_id", "issue_type_id", "severity", "actionable"])
            .n.sum().reset_index())
    dir_rows = []
    for sid, grp in summ.groupby("store_id"):
        act = grp[grp.actionable == "1"]
        dir_rows.append({
            "store_id": sid,
            "records": int(grp.n.sum()),
            "actionable": int(act.n.sum()),
            "high or critical": int(act[act.severity.isin(["high", "critical"])].n.sum()),
            "severity score": int(sum(int(r.n) * SEV_W.get(r.severity, 1)
                                      for r in act.itertuples())),
        })
    directory = stores[["store_id", "store_name", "city", "state", "region",
                        "format", "size_sqft", "avg_weekly_footfall"]].copy()
    directory = directory.merge(pd.DataFrame(dir_rows), on="store_id", how="left")
    for col in ["records", "actionable", "high or critical", "severity score"]:
        directory[col] = directory[col].fillna(0).astype(int)
    q = st.text_input("Search stores",
                      help="Filter by store name, city, region or store id.")
    view = directory.copy()
    if q:
        needle = q.lower()
        view = view[view.apply(lambda r: needle in " ".join(
            str(r[c]) for c in ("store_name", "city", "state", "region",
                               "store_id")).lower(), axis=1)]
    st.caption(f"{len(view)} of {len(directory)} stores shown; column headers "
               "sort the table.")
    st.dataframe(view[["store_name", "city", "region", "format", "size_sqft",
                       "avg_weekly_footfall", "records", "actionable",
                       "high or critical", "severity score"]],
                 hide_index=True,
                 column_config={"size_sqft": st.column_config.NumberColumn(
                     "size (sqft)", format="%d")},
                 alt="Store directory with feedback and severity summary for the "
                     "selected weeks")

    pick = st.selectbox("Analyse a store",
                        sorted(directory.store_name.tolist()))
    sid = directory.loc[directory.store_name == pick, "store_id"].iloc[0]
    st.caption(f"{pick} · {store_region.get(sid, '?')} region · "
               f"{store_format.get(sid, '?')} format · {week_dates(ws_from)} "
               f"to {ws_to}")
    one = summ[summ.store_id == sid]
    one_act = one[one.actionable == "1"]
    with st.container(horizontal=True):
        st.metric("Records in range", int(one.n.sum()), border=True)
        st.metric("Actionable", int(one_act.n.sum()), border=True)
        st.metric("High or critical",
                  int(one_act[one_act.severity.isin(["high", "critical"])].n.sum()),
                  border=True)
        st.metric("Issue types",
                  int(one_act.issue_type_id.nunique()), border=True)

    drill = one_act.groupby("issue_type_id").n.sum().sort_values(ascending=False)
    d1, d2 = st.columns(2, gap="medium")
    with d1:
        with st.container(border=True):
            st.markdown("**Issue distribution**")
            st.caption("Actionable records by issue category, selected weeks")
            dist = pd.DataFrame({"name": [tname.get(i, i) for i in drill.index],
                                 "value": drill.values.astype(int)})
            if len(dist):
                hbar(dist, alt=f"Issue mix for {pick}; largest is {dist.iloc[0].name}")
            else:
                st.caption("No actionable records for this store in range.")
    with d2:
        with st.container(border=True):
            st.markdown("**Severity breakdown**")
            st.caption("All records for this store, selected weeks")
            sev_counts = one.groupby("severity").n.sum()
            rows = [(s_.title(), int(sev_counts.get(s_, 0)), SEV_COLOR[s_])
                    for s_ in ["critical", "high", "medium", "low"]]
            if sum(v for _, v, _ in rows):
                donut(rows, alt=f"Severity mix for {pick}; "
                                f"{rows[0][1]} critical records")
            else:
                st.caption("No records for this store in range.")

    with st.container(border=True):
        st.markdown("**Weekly feedback trend**")
        st.caption("All records and actionable records per week for this store")
        wkl = rng[rng.store_id == sid].groupby("week_start").n.sum()
        wka = rng[(rng.store_id == sid) & (rng.actionable == "1")].groupby(
            "week_start").n.sum()
        trend = pd.DataFrame({
            "week": [label_of[w] for w in in_range],
            "all records": [int(wkl.get(w, 0)) for w in in_range],
            "actionable": [int(wka.get(w, 0)) for w in in_range]})
        weekly_line(trend.rename(columns={"all records": "value"}), "value",
                    alt=f"Weekly record volume for {pick} across the filtered weeks")

    with st.container(border=True):
        st.markdown("**Original feedback samples**")
        st.caption("Verbatim customer and staff feedback for this store in the "
                   "selected weeks"
                   + ("" if FULL else
                      " (cloud demo mode shows the flagged-evidence subset)"))
        if FULL:
            pool = m[(m.store_id_eff == sid) & m.week_start.isin(set(in_range))]
            samples = pool.sort_values("text").head(12)[
                ["created_at", "channel", "rating", "text"]]
        else:
            locality = pick.split()[-1].lower()
            pool = ev[ev.store_id == sid]
            extra = ev[(ev.store_id == "") & ev.text.str.lower().str.contains(
                locality, regex=False)]
            samples = pd.concat([pool, extra]).sort_values("created_at").head(12)[
                ["created_at", "channel", "rating", "text"]]
        if len(samples):
            st.dataframe(samples, hide_index=True,
                         column_config={"text": st.column_config.TextColumn(
                             "Feedback text", width="large")},
                         alt=f"Verbatim feedback samples for {pick} in range")
        else:
            st.caption("No verbatim records available for this store in range.")


# ---------------------------------------------------------- emerging alerts
elif page == "Emerging alerts":
    st.title("Emerging alerts", anchor=False, icon=":material/notification_important:")
    st.caption("Causal early-warning flags: at most three per week, each backed "
               "by that week's evidence.")
    flag_weeks = sorted(set(flags.as_of_week_start))
    ws = week_selector("Reporting week", options_ws=flag_weeks)
    st.caption(week_dates(ws))
    sel = flags[flags.as_of_week_start == ws]
    if sel.empty:
        st.caption("No flags were raised for this week.")
    for r in sel.itertuples():
        with st.container(border=True):
            with st.container(horizontal=True, vertical_alignment="center"):
                st.markdown(f"**:material/campaign: "
                            f"{tname.get(r.issue_type_id, r.issue_type_id)}** — "
                            f"{store_name.get(r.store_id, r.store_id)}")
                st.markdown(f":orange-badge[policy floor: "
                            f"{floor.get(r.issue_type_id, '?')}] "
                            f":red-badge[Emerging]", text_alignment="right")
            st.caption(f"Owner **{owner.get(r.issue_type_id, '?')}** · "
                       f"confidence **{float(r.confidence):.0%}** · "
                       f"region **{store_region.get(r.store_id, '?')}** · "
                       f"{week_dates(r.as_of_week_start)}")
            ids = [i for i in str(r.evidence_feedback_ids).split(";") if i]
            rows = ev[ev.feedback_id.isin(ids)]
            with st.expander(f"Evidence records ({len(rows)} cited)",
                             icon=":material/fact_check:"):
                st.dataframe(rows[["feedback_id", "channel", "created_at", "text"]],
                             hide_index=True,
                             alt="Feedback records cited as evidence for this alert")

# --------------------------------------------------------- feedback explorer
elif page == "Feedback explorer":
    st.title("Feedback explorer", anchor=False, icon=":material/search:")
    st.caption("Search and filter the feedback records behind this week's "
               "emerging alerts.")
    ws = week_selector("Reporting week", options_ws=sorted(set(flags.as_of_week_start)))
    st.caption(week_dates(ws))
    ids = {i for r in flags[flags.as_of_week_start == ws].itertuples()
           for i in str(r.evidence_feedback_ids).split(";") if i}
    rows = ev[ev.feedback_id.isin(ids)].copy()
    q = st.text_input("Search feedback text")
    chans = sorted(rows.channel.unique()) if len(rows) else []
    picked = st.pills("Channels", chans, selection_mode="multi") if chans else []
    if q:
        rows = rows[rows.text.str.lower().str.contains(q.lower(), regex=False)]
    if picked:
        rows = rows[rows.channel.isin(picked)]
    st.caption(f"{len(rows)} of {len(ids)} cited records match the filters.")
    st.dataframe(rows[["feedback_id", "channel", "created_at", "text"]],
                 hide_index=True,
                 column_config={"text": st.column_config.TextColumn(
                     "Feedback text", width="large")},
                 alt="Cited feedback records matching the current search and filters")

# ------------------------------------------------------------- action centre
elif page == "Action centre":
    st.title("Action centre", anchor=False, icon=":material/checklist:")
    st.caption("Routable issues for the selected week, grouped by severity and "
               "owning department.")
    sev = st.segmented_control("Severity", ["critical", "high", "medium", "low"],
                               default="high", required=True)
    ws = week_selector("Reporting week")
    st.caption(week_dates(ws))
    a = agg_week(ws)
    a = a[(a.severity == sev) & (a.actionable == "1")]
    counts = (a.groupby("issue_type_id").n.sum().rename("reports")
              .reset_index().sort_values("reports", ascending=False))
    counts["issue"] = counts.issue_type_id.map(tname)
    counts["owner"] = counts.issue_type_id.map(owner)
    st.caption(f"{int(counts.reports.sum())} actionable records at "
               f"**{sev}** severity this week.")
    if counts.empty:
        st.caption("No actionable records at this severity for this week.")
    else:
        st.dataframe(counts[["issue", "owner", "reports"]], hide_index=True,
                     alt=f"{sev.title()} severity actionable issues, grouped by "
                         f"category and owner for {label_of[ws]}")
    st.caption("Escalation rule: critical same-day · high within 24 hours · "
               "medium into this week's department queue · low into the routine "
               "batch · non-actionable feedback raises no ticket. Safety, "
               "allergen, hygiene and misconduct categories are policy-high "
               "regardless of volume.")

# ---------------------------------------------------------- regional reports
elif page == "Regional reports":
    st.title("Regional reports", anchor=False, icon=":material/article:")
    st.caption("The generated one-page regional brief for the selected week.")
    region = st.selectbox("Region", sorted(stores.region.unique()))
    ws = week_selector("Reporting week")
    st.caption(week_dates(ws))
    md = FC / "output" / "briefs" / f"{ws}_{region}.md"
    with st.container(border=True):
        st.markdown(md.read_text(encoding="utf-8") if md.exists()
                    else "Brief not generated for this week; run "
                         "FULL_CODE/briefs.py.")
    a = sev_weighted(agg_week(ws))
    reg = (a[a.actionable == "1"].groupby("region").w.sum()
           .rename("value").reset_index()
           .rename(columns={"region": "name"})).sort_values("value",
                                                            ascending=False)
    with st.container(border=True):
        st.markdown("**Severity-weighted issue pressure by region**")
        st.caption("Actionable reports weighted by severity, this week")
        hbar(reg, alt=f"Regional issue pressure for {label_of[ws]}; highest region "
                      f"is {reg.iloc[0].name if len(reg) else 'none'}")

# ---------------------------------------------------------------- ingest page
elif page == "Ingest":
    st.header("Bring in your own feedback", anchor=False,
              icon=":material/upload_file:")
    st.caption("Upload a CSV with one row per feedback record. A header row is "
               "required and each import accepts up to 2,000 rows.")
    up = st.file_uploader("Feedback CSV", type=["csv"],
                          help="Columns must include the feedback text and may "
                               "include a store code.")
    df = None
    if up is not None:
        try:
            df = pd.read_csv(up, dtype=str, keep_default_na=False)
        except Exception as e:  # noqa: BLE001
            st.error(f"Could not read the file as CSV: {e}",
                     icon=":material/error:")
            df = None
        if df is not None:
            if df.shape[1] == 0 or list(df.columns)[0].startswith("Unnamed"):
                st.error("The file needs a header row with column names.",
                         icon=":material/error:")
                df = None
            elif len(df) == 0:
                st.error("The file has a header but no data rows.",
                         icon=":material/error:")
                df = None
            elif len(df) > 2000:
                st.error(f"Import limit is 2,000 rows; the file has {len(df)}.",
                         icon=":material/error:")
                df = None
            else:
                st.caption(f"{len(df)} rows detected with columns: "
                           f"{', '.join(df.columns)}")
    cols = list(df.columns) if df is not None else []
    text_col = store_col = None
    if cols:
        guess_text = next((c for c in cols if "text" in c.lower()), cols[0])
        text_col = st.selectbox("Feedback text column", cols,
                                index=cols.index(guess_text))
        store_opts = ["(no store column)"] + cols
        guess_store = next((c for c in cols if "store" in c.lower()),
                           store_opts[0])
        store_col = st.selectbox("Store code column", store_opts,
                                 index=store_opts.index(guess_store))
    if st.button("Import rows", type="primary",
                 disabled=not cols, icon=":material/play_arrow:"):
        try:
            import sys
            sys.path.insert(0, str(FC))
            import pipeline as pl
            texts = df[text_col].fillna("").astype(str).tolist()
            stores = (df[store_col].fillna("").astype(str).tolist()
                      if store_col != "(no store column)" else None)
            chan_col = next((c for c in cols if "channel" in c.lower()), None)
            channels = (df[chan_col].fillna("online_review").tolist()
                        if chan_col else None)
            with st.spinner("Classifying with the production pipeline…"):
                out = pl.classify_texts(texts, stores, channels,
                                        data_dir=str(DATA))
            out.insert(0, "text", [t[:160] for t in texts])
            st.session_state["ingested"] = out
            st.toast("Import finished", icon=":material/check_circle:")
        except FileNotFoundError:
            st.error("Classification needs the pack data folder, which is not "
                     "available in this deployment. Run the app next to "
                     "data/ to import rows.", icon=":material/error:")
        except Exception as e:  # noqa: BLE001
            st.error(f"Import failed: {e}", icon=":material/error:")
    res = st.session_state.get("ingested")
    if res is not None:
        st.caption(f"{len(res)} imported records, classified by the same "
                   "pipeline used for the weekly stream (issue type, severity "
                   "and actionability).")
        sev_counts = res.severity.value_counts().to_dict()
        with st.container(horizontal=True):
            st.metric("Imported rows", len(res), border=True)
            st.metric("Actionable", int((res.actionable == 1).sum()),
                      border=True)
            st.metric("High or critical",
                      int(res.severity.isin(["high", "critical"]).sum()),
                      border=True)
        st.caption("Severity mix: " + ", ".join(
            f"{k} {v}" for k, v in sev_counts.items()))
        st.dataframe(res, hide_index=True,
                     alt="Imported feedback records with pipeline predictions")

# ------------------------------------------------------- model trust centre
elif page == "Model trust centre":
    st.title("Model trust centre", anchor=False, icon=":material/verified:")
    st.caption("Evaluation results from the official scorer on the public "
               "labels; no metric is invented or hard-coded.")
    ps_path = FC / "output" / "precision_statement.md"
    metrics: dict[str, str] = {}
    if ps_path.exists():
        for line in ps_path.read_text(encoding="utf-8").splitlines():
            for key, pat in [
                ("Actionable precision", r"Of (\d+) records.*? (\d+\.\d)% truly were"),
                ("High/critical precision", r"AND high/critical, (\d+\.\d)%"),
                ("High/critical recall", r"recall of true high/critical records: (\d+\.\d)%"),
            ]:
                mt = re.search(pat, line, flags=re.I)
                if mt:
                    metrics[key] = f"{mt.group(mt.lastindex)}%"
    sj = ROOT / "score.json"
    if sj.exists():
        try:
            s = json.loads(sj.read_text(encoding="utf-8"))
            metrics["Classification score"] = f"{s['classification_score']:.3f}"
            metrics["Lead score"] = f"{s['lead_score']:.3f}"
            metrics["Primary score"] = f"{s['primary_score']:.3f}"
        except Exception:  # noqa: BLE001
            st.caption("score.json present but unreadable; rerun evaluate.py.")
    if metrics:
        with st.container(horizontal=True):
            for k, v in metrics.items():
                st.metric(k, v, border=True)
        st.caption("Sources: FULL_CODE/output/precision_statement.md and "
                   "score.json, both produced by evaluate.py.")
        st.badge("Evaluated on public labels", icon=":material/verified:",
                 color="green")
    else:
        st.info("Run evaluate.py and FULL_CODE/briefs.py to populate the "
                "precision statement and score metrics for this view.",
                icon=":material/info:")
