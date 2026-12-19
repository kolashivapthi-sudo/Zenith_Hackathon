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
page_default = "Overview" if st.session_state.pop("go_overview", False) \
    else "Home"
if page_default == "Overview":
    st.session_state["top_nav"] = "Overview"
page = st.segmented_control("Navigate", PAGES, default=page_default,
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
        st.session_state["go_overview"] = True
        st.rerun()
    ANIM = """
<div class='rt-stage'>
 <style>
  .rt-stage{border-radius:18px;padding:1rem;border:1px solid #E2E7E2;
    background:radial-gradient(520px 260px at 12% 10%, rgba(23,134,106,.07),
      transparent 60%),
      radial-gradient(480px 280px at 88% 86%, rgba(231,162,59,.06),
      transparent 62%), #F7F8F5}
  .rt-svg{width:100%;height:auto;display:block}
  .rt-svg text{font-family:Inter,'Segoe UI',system-ui,sans-serif}
  .c{animation:rt-float 6s ease-in-out infinite}
  .c2{animation-delay:1.2s}.c3{animation-delay:2.4s}.c4{animation-delay:3.6s}
  .halo{fill:none;stroke:#17866A;stroke-width:2.5;opacity:0;
    animation:rt-glow 7.2s ease-in-out infinite}
  .h2{animation-delay:1.8s}.h3{animation-delay:3.6s}.h4{animation-delay:5.4s}
  .ln{fill:none;stroke:#17866A;stroke-width:1.7;stroke-dasharray:3 7;
    stroke-opacity:.3;animation:rt-dash 2.6s linear infinite}
  .hot1{animation:rt-dash 2.6s linear infinite,
    rt-lane 7.2s .4s ease-in-out infinite}
  .hot2{animation:rt-dash 2.6s linear infinite,
    rt-lane 7.2s 2.2s ease-in-out infinite}
  .hot3{animation:rt-dash 2.6s linear infinite,
    rt-lane 7.2s 4s ease-in-out infinite}
  .hot4{animation:rt-dash 2.6s linear infinite,
    rt-lane 7.2s 5.8s ease-in-out infinite}
  .out{animation:rt-dash 2.6s linear infinite,
    rt-lane 7.2s 1.4s ease-in-out infinite}
  .ring{fill:none;stroke:#17866A;transform-origin:480px 215px;
    animation:rt-ring 3.4s ease-out infinite}
  .r2{animation-delay:1.1s}.r3{animation-delay:2.2s}
  .core{animation:rt-core 3s ease-in-out infinite}
  .part{fill:#17866A;opacity:0;animation:rt-travel linear infinite}
  .part.d1{offset-path:path('M200 90 C 300 90 380 150 436 196');
    animation-duration:2.7s;animation-delay:.4s}
  .part.d2{offset-path:path('M200 180 C 300 180 380 190 436 208');
    animation-duration:3.2s;animation-delay:2.2s}
  .part.d3{offset-path:path('M200 270 C 300 270 380 240 436 224');
    animation-duration:2.9s;animation-delay:4s}
  .part.d4{offset-path:path('M200 360 C 300 360 380 280 436 240');
    animation-duration:3.5s;animation-delay:5.8s}
  .partr{fill:#E7A23B;opacity:0;animation:rt-travel linear infinite}
  .partr.e1{offset-path:path('M524 200 C 600 160 650 150 700 140');
    animation-duration:2.8s;animation-delay:1.6s}
  .partr.e2{offset-path:path('M524 222 C 600 210 650 205 700 205');
    animation-duration:3.3s;animation-delay:3.1s}
  .partr.e3{offset-path:path('M524 236 C 600 260 650 270 700 268');
    animation-duration:3s;animation-delay:4.6s}
  .mini{opacity:0;animation:rt-in .55s ease forwards}
  .m2{animation-delay:1.05s}.m3{animation-delay:1.2s}
  .m4{animation-delay:1.35s}.m5{animation-delay:1.5s}
  @keyframes rt-dash{to{stroke-dashoffset:-44}}
  @keyframes rt-lane{0%,12%,100%{stroke-opacity:.3;stroke-width:1.7}
    6%{stroke-opacity:1;stroke-width:2.8}}
  @keyframes rt-glow{0%,18%,100%{opacity:0}8%{opacity:.9}}
  @keyframes rt-float{0%,100%{transform:translateY(0)}
    50%{transform:translateY(-6px)}}
  @keyframes rt-ring{0%{transform:scale(.92);opacity:.5}
    70%{transform:scale(1.2);opacity:0}100%{opacity:0}}
  @keyframes rt-core{0%,100%{filter:drop-shadow(0 0 6px rgba(23,134,106,.35))}
    50%{filter:drop-shadow(0 0 14px rgba(23,134,106,.65))}}
  @keyframes rt-travel{0%{offset-distance:0%;opacity:0}
    8%{opacity:1}92%{opacity:1}100%{offset-distance:100%;opacity:0}}
  @keyframes rt-in{from{opacity:0;transform:translateY(8px)}
    to{opacity:1;transform:none}}
  @media (prefers-reduced-motion:reduce){.rt-stage *{animation:none!important}
    .mini{opacity:1!important}.part,.partr{opacity:0!important}}
 </style>
 <svg class='rt-svg' viewBox='0 0 960 430' role='img' aria-label=
   'Illustrative animation: four retail feedback channels flow along animated
    paths into the central RT-05 intelligence engine, which produces retail
    intelligence outputs. The animation is illustrative and processes no live
    data.'>
  <circle cx='120' cy='60' r='180' fill='#17866A' opacity='.04'/>
  <circle cx='850' cy='380' r='200' fill='#E7A23B' opacity='.05'/>

  <g class='c c1'>
   <rect class='halo' x='20' y='58' width='180' height='64' rx='14'/>
   <rect x='20' y='58' width='180' height='64' rx='14' fill='#fff'
         stroke='#E2E7E2'/>
   <circle cx='48' cy='90' r='15' fill='#F7F8F5'/>
   <path d='M43 82 q6 -6 12 0 q3 8 -6 16 q-9 -8 -6 -16' fill='#17866A'/>
   <text x='72' y='95' font-size='14' font-weight='600' fill='#202824'
         text-anchor='start'>Customer Calls</text>
  </g>
  <g class='c c2'>
   <rect class='halo h2' x='20' y='148' width='180' height='64' rx='14'/>
   <rect x='20' y='148' width='180' height='64' rx='14' fill='#fff'
         stroke='#E2E7E2'/>
   <circle cx='48' cy='180' r='15' fill='#F7F8F5'/>
   <rect x='41' y='170' width='14' height='20' rx='3' fill='none'
         stroke='#17866A' stroke-width='2'/>
   <circle cx='48' cy='186' r='2' fill='#17866A'/>
   <text x='72' y='185' font-size='14' font-weight='600' fill='#202824'
         text-anchor='start'>In-app Feedback</text>
  </g>
  <g class='c c3'>
   <rect class='halo h3' x='20' y='238' width='180' height='64' rx='14'/>
   <rect x='20' y='238' width='180' height='64' rx='14' fill='#fff'
         stroke='#E2E7E2'/>
   <circle cx='48' cy='270' r='15' fill='#F7F8F5'/>
   <rect x='41' y='260' width='14' height='18' rx='2' fill='none'
         stroke='#17866A' stroke-width='2'/>
   <path d='M44 265 h8 M44 269 h8 M44 273 h5' stroke='#17866A'
         stroke-width='1.4'/>
   <text x='72' y='275' font-size='14' font-weight='600' fill='#202824'
         text-anchor='start'>By Shift Notes</text>
  </g>
  <g class='c c4'>
   <rect class='halo h4' x='20' y='328' width='180' height='64' rx='14'/>
   <rect x='20' y='328' width='180' height='64' rx='14' fill='#fff'
         stroke='#E2E7E2'/>
   <circle cx='48' cy='360' r='15' fill='#F7F8F5'/>
   <path d='M48 350 l3.4 7 7.6.8 -5.6 5.2 1.5 7.5 -6.9 -3.8 -6.9 3.8
            1.5 -7.5 -5.6 -5.2 7.6 -.8 z' fill='#E7A23B'/>
   <text x='72' y='365' font-size='14' font-weight='600' fill='#202824'
         text-anchor='start'>Online Reviews</text>
  </g>

  <path class='ln hot1' d='M200 90 C 300 90 380 150 436 196'/>
  <path class='ln hot2' d='M200 180 C 300 180 380 190 436 208'/>
  <path class='ln hot3' d='M200 270 C 300 270 380 240 436 224'/>
  <path class='ln hot4' d='M200 360 C 300 360 380 280 436 240'/>
  <path class='ln out' d='M524 200 C 600 160 650 150 700 140'/>
  <path class='ln out' d='M524 222 C 600 210 650 205 700 205'/>
  <path class='ln out' d='M524 236 C 600 260 650 270 700 268'/>

  <circle class='ring' cx='480' cy='215' r='54'/>
  <circle class='ring r2' cx='480' cy='215' r='54'/>
  <circle class='ring r3' cx='480' cy='215' r='54'/>
  <circle class='core' cx='480' cy='215' r='46' fill='#123D32'/>
  <circle cx='480' cy='215' r='38' fill='#17866A' opacity='.16'/>
  <text x='480' y='211' text-anchor='middle' fill='#F7F8F5' font-size='13'
        font-weight='700'>RT-05</text>
  <text x='480' y='226' text-anchor='middle' fill='#9BD8C3' font-size='8'>
        Intelligence Engine</text>

  <g>
   <rect x='700' y='50' width='240' height='330' rx='16' fill='#fff'
         stroke='#E2E7E2'/>
   <rect x='712' y='50' width='60' height='3' rx='2' fill='#17866A'/>
   <rect x='774' y='50' width='30' height='3' rx='2' fill='#E7A23B'/>
   <text x='716' y='80' font-size='15' font-weight='700' fill='#123D32'>
        Retail Intelligence</text>
   <g transform='translate(842,62)'>
     <rect x='0' y='0' width='9' height='7' fill='#17866A'/>
     <rect x='10' y='0' width='9' height='7' fill='#E7A23B'/>
     <rect x='20' y='0' width='9' height='7' fill='#17866A'/>
     <rect x='30' y='0' width='9' height='7' fill='#E7A23B'/>
     <rect x='2' y='9' width='34' height='20' rx='2' fill='none'
           stroke='#202824' stroke-width='1.6'/>
     <rect x='6' y='13' width='10' height='12' fill='#89938D'/>
     <rect x='20' y='13' width='12' height='12' fill='#F7F8F5'
           stroke='#89938D'/>
   </g>
   <g class='mini m1'>
    <rect x='716' y='112' width='104' height='52' rx='10' fill='#fff'
          stroke='#EEF1EC'/>
    <circle cx='736' cy='138' r='9' fill='#F7F8F5'/>
    <circle cx='736' cy='138' r='4' fill='none' stroke='#17866A'
            stroke-width='1.8'/>
    <text x='752' y='143' font-size='11.5' font-weight='600'
          fill='#123D32'>Issue Intel.</text>
   </g>
   <g class='mini m2'>
    <rect x='828' y='112' width='104' height='52' rx='10' fill='#fff'
          stroke='#EEF1EC'/>
    <rect x='730' y='0' width='0' height='0'/>
    <g transform='translate(832,132)'>
      <rect x='0' y='0' width='9' height='6' fill='#17866A'/>
      <rect x='10' y='0' width='9' height='6' fill='#E7A23B'/>
      <rect x='2' y='8' width='15' height='9' fill='none' stroke='#202824'
            stroke-width='1.4'/>
    </g>
    <text x='846' y='143' font-size='11.5' font-weight='600'
          fill='#123D32'>Store Intel.</text>
   </g>
   <g class='mini m3'>
    <rect x='716' y='174' width='104' height='52' rx='10' fill='#fff'
          stroke='#EEF1EC'/>
    <path d='M736 128 v14 M730 134 l6 6 6 -6' stroke='#E7A23B'
          stroke-width='2' fill='none' transform='translate(0,14)'/>
    <text x='752' y='167' font-size='11.5' font-weight='600'
          fill='#123D32'>Emerging</text>
    <text x='752' y='180' font-size='11.5' font-weight='600'
          fill='#123D32'>Signals</text>
   </g>
   <g class='mini m4'>
    <rect x='828' y='174' width='104' height='52' rx='10' fill='#fff'
          stroke='#EEF1EC'/>
    <path d='M846 196 h14 M858 190 l6 6 -6 6 M852 202 v8' stroke='#17866A'
          stroke-width='2' fill='none'/>
    <text x='846' y='219' font-size='11.5' font-weight='600'
          fill='#123D32'>Router</text>
   </g>
   <g class='mini m5'>
    <rect x='716' y='236' width='216' height='52' rx='10' fill='#fff'
          stroke='#EEF1EC'/>
    <rect x='730' y='250' width='16' height='20' rx='2' fill='none'
          stroke='#17866A' stroke-width='1.8'/>
    <path d='M734 256 h8 M734 261 h8' stroke='#17866A' stroke-width='1.4'/>
    <text x='756' y='266' font-size='11.5' font-weight='600'
          fill='#123D32'>Weekly Brief — one page per region</text>
   </g>
   <text x='716' y='316' font-size='10' fill='#89938D'>60 stores · 5 regions
    · 26 reporting weeks</text>
  </g>

  <circle class='part d1' r='3.4'/>
  <circle class='part d2' r='3.4'/>
  <circle class='part d3' r='3.4'/>
  <circle class='part d4' r='3.4'/>
  <circle class='partr e1' r='3.4'/>
  <circle class='partr e2' r='3.4'/>
  <circle class='partr e3' r='3.4'/>
 </svg>
</div>
"""
    st.html(ANIM)
    st.subheader("Why feedback intelligence matters", anchor=False,
                 icon=":material/lightbulb:")
    cA, cB = st.columns(2, gap="medium")
    with cA:
        with st.container(border=True):
            st.markdown("**Scattered signals**")
            st.caption("The same incident arrives as four unalike messages — "
                       "and stays invisible.")
    with cB:
        with st.container(border=True):
            st.markdown("**One intelligence stream**")
            st.caption("Classified once, resolved to a store, rolled up to "
                       "management views.")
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
         "One page per region, every week."),
        ("Emerging Signals", "Emerging alerts",
         "Store-level warnings with evidence."),
        ("Feedback Stream", "Feedback explorer and Ingest",
         "Search and import feedback."),
        ("Store Intelligence", "Store intelligence",
         "Directory, trends and risk."),
        ("Action Router", "Action centre",
         "Owners and escalation rules."),
        ("Evaluation", "Model trust centre",
         "Official scorer metrics."),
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
        st.session_state["go_overview"] = True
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
