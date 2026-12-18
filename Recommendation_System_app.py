from __future__ import annotations

import base64
import html
import re
import zipfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics.pairwise import cosine_similarity


# ---------------------------------------------------------------------
# Page setup and project paths
# ---------------------------------------------------------------------
st.set_page_config(page_title="Recommendation System", layout="wide", initial_sidebar_state="expanded")
BASE_DIR = Path(__file__).resolve().parent

MODEL_FILE = BASE_DIR / "book_recommender.pkl"
BOOKS_ZIP = BASE_DIR / "Books_compressed.zip"
RATINGS_FILE = BASE_DIR / "Ratings.csv"
USERS_FILE = BASE_DIR / "Users.csv"

COUNTS = [5, 10, 15, 20]
MAIN_PAGES = ["Project Overview", "Recommendation System"]
OVERVIEW_SECTIONS = [
    "Overview",
    "Exploration",
    "Model Building & Evaluation",
    "Project Outcome & Limitations",
]
RECOMMENDATION_FEATURES = [
    "Search & Discover",
    "Popular Books",
    "Similar Books",
    "Personalized Recommendations",
]


# ---------------------------------------------------------------------
# Visual design
# ---------------------------------------------------------------------
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@400;500;600;700&display=swap');

:root {
    --ink: #203633;
    --muted: #647875;
    --teal: #167f82;
    --teal-dark: #116d70;
    --line: rgba(77, 125, 119, .18);
    --glass: rgba(255,255,255,.58);
    --paper: rgba(255,255,255,.72);
}
html, body, [class*="css"], .stApp {
    font-family: 'DM Sans', sans-serif;
    color: var(--ink);
}
.stApp {
    background:
      radial-gradient(ellipse at 88% 2%, rgba(205,201,235,.72), transparent 36%),
      radial-gradient(ellipse at 15% 5%, rgba(216,235,207,.78), transparent 38%),
      linear-gradient(135deg, #dceee9 0%, #edf4f1 52%, #dce9eb 100%);
}
header[data-testid="stHeader"] { background: transparent; }
#MainMenu, footer { visibility: hidden; }
.block-container {
    max-width: 1320px;
    padding: 1.6rem 2.4rem 2rem;
}
[data-testid="stSidebar"] {
    background: rgba(249,252,249,.72);
    border-right: 1px solid rgba(255,255,255,.85);
}
[data-testid="stSidebar"] > div { padding-top: 1.6rem; }
.sidebar-brand {
    font-family: 'Manrope', sans-serif;
    font-size: 1.05rem;
    font-weight: 700;
    line-height: 1.35;
    color: var(--ink);
    margin: .25rem 0 1.6rem;
}
.sidebar-note {
    color: var(--muted);
    font-size: .72rem;
    letter-spacing: .08em;
    text-transform: uppercase;
    margin: 0 0 .65rem;
}
.stButton > button {
    border: 1px solid rgba(22,127,130,.24);
    border-radius: 8px;
    background: rgba(255,255,255,.56);
    color: var(--ink);
    min-height: 2.45rem;
    padding: .45rem .7rem;
    font-family: 'DM Sans', sans-serif;
    font-size: .84rem;
    font-weight: 500;
    line-height: 1.2;
    box-shadow: none;
    transition: background .15s ease, border-color .15s ease;
}
.stButton > button:hover {
    border-color: var(--teal);
    color: var(--teal-dark);
    background: rgba(255,255,255,.9);
}
.stButton > button[kind="primary"] {
    background: var(--teal);
    border-color: var(--teal);
    color: white;
}
.stButton > button[kind="primary"]:hover {
    background: var(--teal-dark);
    border-color: var(--teal-dark);
    color: white;
}
.st-key-sidebar_project button, .st-key-sidebar_recommend button {
    min-height: 2.65rem;
    text-align: left;
    justify-content: flex-start;
}
.project-header {
    display: flex;
    align-items: flex-start;
    justify-content: space-between;
    gap: 1.5rem;
    padding: .1rem 0 1.15rem;
    border-bottom: 1px solid var(--line);
    margin-bottom: 1.6rem;
}
.project-name {
    font-family: 'Manrope', sans-serif;
    font-size: clamp(1.45rem, 2.5vw, 2.05rem);
    font-weight: 700;
    letter-spacing: -.045em;
    line-height: 1.12;
    margin: 0;
    color: var(--ink);
}
.project-author {
    margin-top: .42rem;
    color: var(--muted);
    font-size: .82rem;
    letter-spacing: .015em;
}
.model-label {
    text-align: right;
    color: var(--teal-dark);
    font-family: 'DM Sans', sans-serif;
    font-size: .72rem;
    font-weight: 700;
    letter-spacing: .11em;
    text-transform: uppercase;
    white-space: nowrap;
    padding-top: .35rem;
}
h1, h2, h3, h4 {
    font-family: 'Manrope', sans-serif !important;
    color: var(--ink) !important;
    letter-spacing: -.025em;
}
h1 { font-size: 2rem !important; font-weight: 700 !important; }
h2 { font-size: 1.45rem !important; font-weight: 700 !important; }
h3 { font-size: 1.12rem !important; font-weight: 700 !important; }
p { color: #405a56; line-height: 1.72; }
.eyebrow {
    color: var(--teal-dark);
    font-size: .68rem;
    font-weight: 700;
    letter-spacing: .14em;
    text-transform: uppercase;
    margin-bottom: .5rem;
}
.lead {
    max-width: 850px;
    font-size: 1rem;
    line-height: 1.75;
    color: #49635f;
}
.section-nav {
    margin: .1rem 0 1.35rem;
}
.section-nav [data-testid="stHorizontalBlock"] { gap: .55rem; }
.section-nav .stButton > button {
    min-height: 2.35rem;
    font-size: .76rem;
    padding: .38rem .5rem;
    border-radius: 7px;
    letter-spacing: .005em;
}
.section-rule {
    border: 0;
    border-top: 1px solid var(--line);
    margin: .4rem 0 1.4rem;
}
.stats-grid {
    display: grid;
    grid-template-columns: repeat(3, minmax(0,1fr));
    gap: 14px;
    margin: 1.1rem 0 1.35rem;
}
.stat-card {
    padding: 1rem 1.15rem;
    border: 1px solid rgba(255,255,255,.86);
    border-radius: 13px;
    background: rgba(255,255,255,.48);
}
.stat-value {
    display: block;
    font-family: 'Manrope', sans-serif;
    color: var(--teal-dark);
    font-size: 1.65rem;
    font-weight: 700;
    letter-spacing: -.04em;
}
.stat-label {
    color: var(--muted);
    font-size: .78rem;
    margin-top: .12rem;
}
.home-copy {
    padding: .2rem .3rem .5rem 0;
}
.home-bottom {
    display: grid;
    grid-template-columns: minmax(190px, .75fr) minmax(0, 1.5fr);
    gap: 2.2rem;
    align-items: center;
    margin-top: 1.8rem;
    padding-top: 1.4rem;
    border-top: 1px solid var(--line);
}
.home-illustration {
    width: 100%;
    max-width: 270px;
    max-height: 260px;
    object-fit: contain;
    display: block;
    mix-blend-mode: multiply;
}
.home-closing {
    font-family: 'Manrope', sans-serif;
    font-size: 1.18rem;
    font-weight: 600;
    line-height: 1.55;
    color: var(--ink);
}
.home-closing span {
    display: block;
    margin-top: .55rem;
    font-family: 'DM Sans', sans-serif;
    font-size: .9rem;
    font-weight: 400;
    color: var(--muted);
}
.content-panel {
    background: rgba(255,255,255,.42);
    border: 1px solid rgba(255,255,255,.78);
    border-radius: 15px;
    padding: 1.35rem 1.5rem;
    margin: .6rem 0 1.2rem;
}
.content-section {
    padding: .25rem 0 1.25rem;
    border-bottom: 1px solid var(--line);
    margin-bottom: 1.2rem;
}
.content-section:last-child { border-bottom: 0; margin-bottom: 0; }
.section-number {
    color: var(--teal-dark);
    font-size: .7rem;
    font-weight: 700;
    letter-spacing: .12em;
    margin-bottom: .25rem;
}
.data-table {
    width: 100%;
    border-collapse: collapse;
    margin: .8rem 0 1.1rem;
    font-size: .86rem;
}
.data-table th {
    background: rgba(22,127,130,.08);
    color: #365550;
    text-align: left;
    font-size: .72rem;
    letter-spacing: .06em;
    text-transform: uppercase;
    font-weight: 700;
}
.data-table th, .data-table td {
    padding: .65rem .8rem;
    border-bottom: 1px solid var(--line);
    vertical-align: top;
}
.data-table td { color: #405a56; }
.chart-image {
    display: block;
    width: 100%;
    max-height: 490px;
    object-fit: contain;
    background: rgba(255,255,255,.55);
    border: 1px solid var(--line);
    border-radius: 10px;
    padding: .55rem;
    margin: .8rem 0 1.2rem;
}
.controls-panel {
    background: rgba(255,255,255,.46);
    border: 1px solid rgba(255,255,255,.82);
    border-radius: 13px;
    padding: .9rem 1.1rem .7rem;
    margin: .6rem 0 1rem;
}
.controls-panel [data-testid="stWidgetLabel"] p {
    color: #506965;
    font-size: .75rem;
    font-weight: 600;
}
div[data-baseweb="select"] > div,
div[data-baseweb="input"] > div {
    background: rgba(255,255,255,.72);
    border-color: rgba(77,125,119,.25);
    border-radius: 7px;
    min-height: 2.55rem;
}
.result-heading {
    font-family: 'Manrope', sans-serif;
    font-size: 1.05rem;
    font-weight: 700;
    color: var(--ink);
    margin: 1.3rem 0 .2rem;
}
.result-subheading {
    font-size: .8rem;
    color: var(--muted);
    margin-bottom: .8rem;
}
.book-grid {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 17px;
    margin: .8rem 0 1.5rem;
}
.book-card {
    min-width: 0;
    display: flex;
    flex-direction: column;
    padding: 13px 13px 14px;
    border: 1px solid rgba(255,255,255,.9);
    border-radius: 12px;
    background: rgba(255,255,255,.57);
}
.book-cover {
    height: 205px;
    display: flex;
    justify-content: center;
    align-items: center;
    margin-bottom: 12px;
    overflow: hidden;
}
.book-cover img {
    display: block;
    max-width: 100%;
    max-height: 100%;
    width: auto;
    height: auto;
    object-fit: contain;
    border-radius: 4px;
}
.cover-fallback {
    width: 118px;
    height: 168px;
    border: 1px dashed rgba(77,125,119,.35);
    border-radius: 5px;
    display: flex;
    align-items: center;
    justify-content: center;
    text-align: center;
    color: var(--muted);
    font-size: .74rem;
    padding: .5rem;
}
.book-title {
    font-family: 'Manrope', sans-serif;
    color: var(--ink);
    font-size: .9rem;
    line-height: 1.4;
    font-weight: 700;
    margin: 0 0 .35rem;
    min-height: 2.5em;
}
.book-author {
    color: #48625e;
    font-size: .78rem;
    line-height: 1.45;
    margin-bottom: .45rem;
    min-height: 2.2em;
}
.book-meta {
    color: var(--muted);
    font-size: .72rem;
    line-height: 1.55;
    overflow-wrap: anywhere;
}
.book-note {
    color: var(--teal-dark);
    font-size: .7rem;
    font-weight: 700;
    margin-top: .45rem;
}
.empty-state {
    padding: 1.2rem 1.3rem;
    border: 1px dashed rgba(77,125,119,.3);
    border-radius: 10px;
    color: var(--muted);
    background: rgba(255,255,255,.3);
    font-size: .88rem;
}
.footer {
    margin-top: 2.7rem;
    padding-top: 1rem;
    border-top: 1px solid var(--line);
    color: var(--muted);
    font-size: .72rem;
    text-align: center;
}
@media (max-width: 1000px) {
    .book-grid { grid-template-columns: repeat(3, minmax(0,1fr)); }
}
@media (max-width: 720px) {
    .block-container { padding: 1.1rem 1rem 1.5rem; }
    .project-header { gap: .7rem; }
    .model-label { font-size: .62rem; white-space: normal; max-width: 125px; }
    .stats-grid { grid-template-columns: 1fr; }
    .home-bottom { grid-template-columns: 1fr; gap: 1rem; }
    .home-illustration { max-height: 210px; margin: auto; }
    .book-grid { grid-template-columns: repeat(2, minmax(0,1fr)); gap: 11px; }
    .book-cover { height: 175px; }
}
@media (max-width: 420px) {
    .book-grid { grid-template-columns: 1fr 1fr; }
    .book-card { padding: 9px; }
    .book-cover { height: 145px; }
}

/* Refined editorial layout and accessible contrast */
:root {
  --ink:#1d342f; --muted:#526a63; --teal:#167f82; --teal-dark:#11676a;
  --line:rgba(48,93,80,.20); --glass:rgba(255,255,255,.48); --paper:rgba(255,255,255,.72);
}
html, body, [class*="css"], .stApp { color:#203a34!important; }
.stApp {
  background:radial-gradient(ellipse at 92% 0%,rgba(204,198,232,.58),transparent 36%),
    radial-gradient(ellipse at 8% 8%,rgba(194,225,185,.62),transparent 40%),
    linear-gradient(125deg,#e0efe2 0%,#eaf3ef 48%,#e2e8f3 100%);
}
[data-testid="stSidebar"] { background:rgba(247,251,246,.88); border-right:1px solid rgba(67,116,97,.16); }
.sidebar-brand { color:#1d342f!important; font-size:1.02rem; margin-bottom:1.35rem; }
.sidebar-note { color:#526a63!important; }
.stButton>button {
  background:rgba(255,255,255,.70)!important; color:#29443d!important;
  border:1px solid rgba(57,112,93,.28)!important; border-radius:9px!important;
  min-height:2.35rem; font-size:.82rem!important; font-weight:600!important;
  box-shadow:none!important; transition:all .16s ease;
}
.stButton>button:hover { color:#0f6668!important; border-color:#167f82!important; background:#f8fcf8!important; }
.stButton>button:focus:not(:active) { outline:2px solid rgba(22,127,130,.22)!important; outline-offset:1px; }
.project-header {
  align-items:center; padding:.15rem 0 1.1rem; margin-bottom:1.5rem;
  border-bottom:1px solid rgba(48,93,80,.2);
}
.project-name { color:#1d342f!important; font-size:clamp(1.8rem,3vw,2.55rem); font-weight:700; }
.model-label { color:#11676a!important; background:rgba(255,255,255,.32); border:1px solid rgba(22,127,130,.22);
  border-radius:6px; padding:.42rem .65rem; font-size:.68rem; }
h1,h2,h3,h4 { color:#1d342f!important; }
p { color:#354f47!important; }
.eyebrow { color:#126d6e!important; font-weight:700; letter-spacing:.13em; margin-bottom:.6rem; }
.lead { color:#3d5a50!important; border:0; background:transparent; padding:0; font-size:.98rem; }
.section-nav { margin:.15rem 0 1.1rem; }
.section-nav .stButton>button { min-height:2.3rem; font-size:.76rem!important; padding:.35rem .45rem; }
.section-rule { border-top:1px solid rgba(48,93,80,.2); margin:.45rem 0 1.3rem; }
.content-section {
  border-top:1px solid rgba(48,93,80,.18); border-bottom:0;
  margin:1.5rem 0 .45rem; padding:.95rem 0 .15rem;
}
.content-section h3 { margin:0!important; padding:0!important; line-height:1.3!important; font-size:1.18rem!important; font-weight:700!important; }
.content-section + p { margin-top:.25rem; }
.section-number { display:none!important; }
.process-step-title { color:#1d342f; font-size:1rem; font-weight:700; margin:1.05rem 0 .25rem; }
.stats-grid { gap:13px; margin:1rem 0 1.15rem; }
.stat-card { background:rgba(255,255,255,.53); border:1px solid rgba(255,255,255,.85); border-radius:12px; padding:1rem 1.15rem; }
.stat-value { color:#126d6e!important; font-size:1.7rem; }
.stat-label { color:#526a63!important; line-height:1.55; }
.data-table { background:rgba(255,255,255,.26); border:1px solid rgba(57,112,93,.14); border-radius:8px; overflow:hidden; }
.data-table th { background:rgba(22,127,130,.12)!important; color:#294b43!important; }
.data-table td { color:#354f47!important; }
.chart-frame { width:min(100%,780px); margin:1rem auto 1.35rem; padding:.75rem .9rem .55rem;
  background:rgba(255,255,255,.48); border:1px solid rgba(255,255,255,.85); border-radius:12px; }
.chart-image { display:block; width:100%; max-height:330px; object-fit:contain; margin:auto; }
.chart-frame figcaption { color:#526a63; font-size:.75rem; text-align:center; margin-top:.45rem; }
.home-bottom { grid-template-columns:minmax(230px,.85fr) minmax(0,1.5fr); gap:2.4rem; margin-top:1.6rem; }
.home-illustration { max-width:330px; max-height:300px; }
.home-closing { color:#1d342f!important; font-size:1.28rem; }
.home-closing span { color:#526a63!important; line-height:1.7; }
.controls-panel { background:transparent; border:0; border-radius:0; padding:0; margin:.25rem 0 .8rem; }
.result-heading { color:#1d342f!important; font-size:1.12rem; margin:1.2rem 0 .18rem; }
.result-subheading { color:#526a63!important; }
.book-grid { grid-template-columns:repeat(4,minmax(0,1fr)); gap:18px; }
.book-card { background:rgba(255,255,255,.60); border:1px solid rgba(255,255,255,.92); border-radius:13px;
  padding:15px 15px 16px; min-height:100%; }
.book-cover { height:230px; margin-bottom:14px; }
.book-cover img { max-height:100%; max-width:100%; object-fit:contain; }
.book-title { color:#1d342f!important; font-size:1rem; line-height:1.42; min-height:2.8em; }
.book-author { color:#3d5a50!important; font-size:.86rem; min-height:2.4em; }
.book-meta { color:#526a63!important; font-size:.79rem; line-height:1.65; }
.book-note { color:#11676a!important; font-size:.76rem; }
.empty-state { color:#526a63!important; background:rgba(255,255,255,.42); }
.footer { display:flex; justify-content:space-between; align-items:center; gap:1rem; flex-wrap:wrap;
  margin-top:2.5rem; padding:1rem 0 1.1rem; border-top:1px solid rgba(48,93,80,.2);
  color:#526a63!important; font-size:.7rem; text-align:left; }
[data-testid="stWidgetLabel"] p { color:#36554b!important; font-weight:600!important; }
input,textarea { color:#203a34!important; }
@media(max-width:1000px) { .book-grid{grid-template-columns:repeat(3,minmax(0,1fr));} }
@media(max-width:720px) {
 .project-header{align-items:flex-start}.model-label{white-space:normal;max-width:150px}
 .home-bottom{grid-template-columns:1fr;gap:1rem}.home-illustration{max-height:250px}
 .book-grid{grid-template-columns:repeat(2,minmax(0,1fr));gap:12px}.book-cover{height:190px}
 .footer{align-items:flex-start;flex-direction:column}
}
@media(max-width:420px){.book-grid{grid-template-columns:1fr 1fr}.book-cover{height:160px}.book-title{font-size:.88rem}}


/* Final visual pass: aqua/lavender glass dashboard */
:root {
  --ink:#203b38;
  --muted:#536d6b;
  --teal:#167f82;
  --teal-dark:#116d70;
  --line:rgba(56,104,104,.12);
}
.stApp {
  background:
    radial-gradient(ellipse at 92% 2%, rgba(194,190,230,.58), transparent 38%),
    radial-gradient(ellipse at 8% 8%, rgba(184,222,213,.72), transparent 42%),
    linear-gradient(125deg,#cfe5df 0%,#dce9e9 48%,#d9d9ec 100%) !important;
}
[data-testid="stSidebar"] {
  background:rgba(226,242,237,.76)!important;
  border-right:1px solid rgba(255,255,255,.64)!important;
  backdrop-filter:blur(18px);
}
.sidebar-brand {
  color:#203b38!important;
  font-size:1.08rem!important;
  font-weight:750!important;
  letter-spacing:-.02em;
}
.sidebar-note {
  color:#58716e!important;
  font-size:.73rem!important;
  letter-spacing:.12em!important;
}
.stButton>button {
  color:#294946!important;
  background:linear-gradient(135deg,rgba(249,253,251,.92),rgba(226,241,238,.88))!important;
  border:1px solid rgba(80,137,132,.27)!important;
  border-radius:11px!important;
  min-height:2.65rem!important;
  font-size:.86rem!important;
  font-weight:600!important;
  box-shadow:0 3px 12px rgba(55,101,100,.07)!important;
  transition:transform .16s ease, background .16s ease, border-color .16s ease!important;
}
.stButton>button:hover {
  color:#0e686b!important;
  background:linear-gradient(135deg,#ffffff,rgba(215,239,234,.98))!important;
  border-color:rgba(22,127,130,.65)!important;
  transform:translateY(-1px);
}
.st-key-sidebar_project button,
.st-key-sidebar_recommend button {
  min-height:3rem!important;
  justify-content:flex-start!important;
  text-align:left!important;
  padding-left:1rem!important;
}
.st-key-sidebar_project button[kind="primary"],
.st-key-sidebar_recommend button[kind="primary"] {
  background:linear-gradient(120deg,rgba(198,231,224,.98),rgba(222,222,241,.98))!important;
  color:#145f62!important;
  border:1px solid rgba(22,127,130,.5)!important;
}
.project-header {
  border-bottom:1px solid rgba(56,104,104,.13)!important;
  padding-bottom:1.25rem!important;
}
.project-name {
  color:#203b38!important;
  font-size:clamp(1.9rem,3.1vw,2.65rem)!important;
}
.model-label {
  color:#126d70!important;
  background:rgba(245,252,250,.52)!important;
  border:1px solid rgba(22,127,130,.22)!important;
  border-radius:9px!important;
  font-size:.72rem!important;
}
.eyebrow {
  color:#176f72!important;
  font-size:.78rem!important;
  font-weight:800!important;
  letter-spacing:.14em!important;
  line-height:1.5!important;
  margin-bottom:.7rem!important;
}
p, .stMarkdown p {
  color:#3d5754!important;
  font-size:.96rem;
  line-height:1.78!important;
}
h1,h2,h3,h4 {
  color:#203b38!important;
}
.lead {
  color:#405d59!important;
  font-size:1.03rem!important;
  line-height:1.8!important;
}
.section-nav .stButton>button {
  min-height:2.7rem!important;
  border-radius:10px!important;
  background:rgba(246,252,250,.74)!important;
  border-color:rgba(80,137,132,.24)!important;
  box-shadow:0 2px 9px rgba(55,101,100,.045)!important;
}
.section-rule {
  border:0!important;
  border-top:1px solid rgba(56,104,104,.11)!important;
  margin:1.15rem 0 1.7rem!important;
}
.content-section {
  border:0!important;
  margin:1.55rem 0 .35rem!important;
  padding:.15rem 0 .05rem!important;
}
.content-section h3 {
  color:#263f3c!important;
  font-size:1.22rem!important;
  font-weight:750!important;
  letter-spacing:-.025em!important;
  line-height:1.42!important;
}
.content-section h3:before {
  content:"";
  display:inline-block;
  width:7px;
  height:7px;
  margin:0 .65rem .13rem .02rem;
  border-radius:50%;
  background:#398f8d;
  box-shadow:0 0 0 4px rgba(57,143,141,.10);
}
.section-number { display:none!important; }
.process-step-title {
  color:#284642!important;
  font-size:1rem!important;
  font-weight:750!important;
  margin:1.25rem 0 .25rem!important;
}
.process-step-title:before {
  content:"•";
  color:#238486;
  font-size:1.25rem;
  margin-right:.55rem;
}
.stat-card {
  background:rgba(247,253,251,.56)!important;
  border:1px solid rgba(255,255,255,.78)!important;
  border-radius:15px!important;
  box-shadow:0 5px 18px rgba(62,105,103,.055)!important;
}
.stat-value {
  color:#176f72!important;
  font-size:1.8rem!important;
}
.stat-label {
  color:#536d6b!important;
  font-size:.82rem!important;
  line-height:1.55!important;
}
.content-panel, .controls-panel {
  background:rgba(247,253,251,.30)!important;
  border:1px solid rgba(255,255,255,.5)!important;
  border-radius:14px!important;
}
div[data-baseweb="select"] > div,
div[data-baseweb="input"] > div,
div[data-baseweb="textarea"] > div {
  background:rgba(250,253,252,.88)!important;
  border:1px solid rgba(67,119,116,.34)!important;
  border-radius:10px!important;
  min-height:2.75rem!important;
  box-shadow:0 2px 8px rgba(49,94,91,.045)!important;
}
div[data-baseweb="select"] > div:focus-within,
div[data-baseweb="input"] > div:focus-within {
  border-color:#23888a!important;
  box-shadow:0 0 0 3px rgba(35,136,138,.12)!important;
}
input, textarea, [data-baseweb="select"] input {
  color:#243f3c!important;
  font-size:.93rem!important;
}
[data-testid="stWidgetLabel"] p {
  color:#365a56!important;
  font-size:.84rem!important;
  font-weight:700!important;
}
[data-baseweb="popover"] [role="listbox"] {
  background:#f5fbf9!important;
  border:1px solid rgba(67,119,116,.22)!important;
  border-radius:11px!important;
  box-shadow:0 12px 28px rgba(39,77,75,.14)!important;
}
[data-baseweb="popover"] [role="option"] {
  color:#294946!important;
  font-size:.9rem!important;
}
.result-heading {
  color:#203b38!important;
  font-size:1.16rem!important;
  margin-top:1.4rem!important;
}
.result-subheading { color:#536d6b!important; }
.search-empty { margin-top:.45rem; }
.book-card {
  background:rgba(248,253,251,.72)!important;
  border:1px solid rgba(255,255,255,.82)!important;
  border-radius:16px!important;
  box-shadow:0 5px 18px rgba(62,105,103,.055)!important;
  padding:16px 16px 17px!important;
}
.book-cover {
  height:260px!important;
  margin-bottom:15px!important;
}
.book-cover img {
  max-height:250px!important;
  max-width:100%!important;
  object-fit:contain!important;
}
.book-title {
  color:#203b38!important;
  font-size:1.02rem!important;
  line-height:1.45!important;
}
.book-author { color:#405d59!important; }
.book-meta { color:#536d6b!important; }
.book-note { color:#176f72!important; }
.chart-frame {
  width:min(100%,900px)!important;
  background:rgba(247,253,251,.62)!important;
  border:1px solid rgba(255,255,255,.76)!important;
  border-radius:15px!important;
  box-shadow:0 4px 16px rgba(62,105,103,.05)!important;
}
.chart-image { max-height:420px!important; }
.footer {
  border-top:1px solid rgba(56,104,104,.12)!important;
  color:#536d6b!important;
}
@media(max-width:720px) {
  .eyebrow { font-size:.73rem!important; }
  .book-cover { height:215px!important; }
  .book-cover img { max-height:205px!important; }
  .content-section h3 { font-size:1.1rem!important; }
}


/* Final visual pass: compact editorial cards, quiet dividers and clear controls. */
.stats-grid {
  display:grid!important;
  grid-template-columns:repeat(3,minmax(0,1fr))!important;
  gap:18px!important;
  max-width:1040px!important;
  margin:1.1rem 0 1.35rem!important;
}
.stats-grid.stats-count-2 {
  grid-template-columns:repeat(2,minmax(0,330px))!important;
  max-width:690px!important;
}
.stat-card {
  min-width:0!important;
  padding:1rem 1.15rem!important;
  border-radius:14px!important;
  background:rgba(248,253,251,.58)!important;
  border:1px solid rgba(255,255,255,.86)!important;
  box-shadow:0 4px 14px rgba(62,105,103,.045)!important;
}
.intro-card-grid {
  display:grid;
  grid-template-columns:repeat(2,minmax(0,1fr));
  gap:20px;
  margin:1.25rem 0 1.65rem;
}
.intro-card {
  min-width:0;
  padding:1.35rem 1.45rem 1.4rem;
  background:rgba(248,253,251,.58);
  border:1px solid rgba(255,255,255,.88);
  border-radius:15px;
  box-shadow:0 4px 14px rgba(62,105,103,.045);
}
.intro-card-kicker {
  color:#477b75;
  font-size:.7rem;
  font-weight:700;
  letter-spacing:.14em;
  text-transform:uppercase;
  margin-bottom:.85rem;
}
.intro-card h3 {
  color:#203b38!important;
  font-family:'Manrope',sans-serif!important;
  font-size:1.2rem!important;
  line-height:1.38!important;
  margin:0 0 .75rem!important;
}
.intro-card p {
  color:#405d59!important;
  font-size:.91rem!important;
  line-height:1.72!important;
  margin:0!important;
}
.content-section {
  border-top:1px solid rgba(56,104,104,.13)!important;
  border-bottom:0!important;
  margin:1.5rem 0 .45rem!important;
  padding:.85rem 0 .12rem!important;
}
.content-section h3 {
  color:#263f3c!important;
  font-size:1.18rem!important;
  font-weight:700!important;
  line-height:1.4!important;
}
.section-rule {
  border:0!important;
  border-top:1px solid rgba(56,104,104,.13)!important;
  margin:1rem 0 1.55rem!important;
}
.book-grid {
  gap:22px!important;
  align-items:stretch!important;
  margin:1rem 0 1.6rem!important;
}
.book-card {
  background:rgba(248,253,251,.60)!important;
  border:1px solid rgba(255,255,255,.88)!important;
  border-radius:15px!important;
  padding:15px 16px 17px!important;
  box-shadow:0 4px 14px rgba(62,105,103,.04)!important;
}
.book-cover {
  height:275px!important;
  background:transparent!important;
  margin:0 0 14px!important;
  padding:3px 0!important;
  display:flex!important;
  align-items:center!important;
  justify-content:center!important;
  overflow:visible!important;
}
.book-cover img {
  display:block!important;
  height:255px!important;
  width:auto!important;
  max-height:255px!important;
  max-width:100%!important;
  object-fit:contain!important;
  border-radius:4px!important;
  box-shadow:0 5px 13px rgba(30,52,48,.12)!important;
}
.book-title { min-height:2.8em!important; }
.book-author { min-height:2.3em!important; }
.stButton>button {
  background:rgba(248,253,251,.86)!important;
  border:1px solid rgba(65,119,112,.28)!important;
  color:#29443f!important;
  border-radius:10px!important;
  box-shadow:0 2px 8px rgba(49,94,91,.045)!important;
}
.stButton>button:hover {
  background:rgba(226,242,237,.95)!important;
  border-color:rgba(35,128,126,.55)!important;
  color:#145f62!important;
}
.footer {
  font-size:.82rem!important;
  line-height:1.5!important;
  font-weight:500!important;
  padding:1.15rem 0 1.2rem!important;
  margin-top:2.3rem!important;
}
@media(max-width:850px) {
  .intro-card-grid { grid-template-columns:1fr; gap:14px; }
  .stats-grid { grid-template-columns:repeat(2,minmax(0,1fr))!important; }
  .stats-grid.stats-count-2 { grid-template-columns:repeat(2,minmax(0,1fr))!important; }
}
@media(max-width:720px) {
  .book-cover { height:230px!important; }
  .book-cover img { height:215px!important; max-height:215px!important; }
  .stats-grid, .stats-grid.stats-count-2 { grid-template-columns:1fr!important; max-width:100%!important; }
}


/* Final requested refinement: unified search, editorial cards and stronger illustration */
.intro-card-grid {
  gap:18px!important;
  margin:1.1rem 0 1.45rem!important;
}
.intro-card {
  min-height:100%!important;
  padding:1.25rem 1.35rem!important;
  background:rgba(248,253,251,.58)!important;
  border:1px solid rgba(255,255,255,.9)!important;
  border-radius:15px!important;
  box-shadow:0 4px 14px rgba(62,105,103,.045)!important;
}
.intro-card-kicker { color:#477b75!important; }
.process-card-grid {
  display:grid;
  grid-template-columns:repeat(2,minmax(0,1fr));
  gap:15px;
  margin:1.15rem 0 1.45rem;
}
.process-card {
  min-width:0;
  padding:1.1rem 1.2rem 1.15rem;
  background:rgba(248,253,251,.58);
  border:1px solid rgba(255,255,255,.9);
  border-radius:14px;
  box-shadow:0 4px 14px rgba(62,105,103,.04);
}
.process-card-index {
  display:inline-flex;
  align-items:center;
  justify-content:center;
  width:29px;
  height:29px;
  margin-bottom:.65rem;
  border-radius:9px;
  background:rgba(22,127,130,.10);
  color:#287d79;
  font-size:.72rem;
  font-weight:750;
  letter-spacing:.04em;
}
.process-card h4 {
  margin:0 0 .45rem!important;
  color:#203b38!important;
  font-family:'Manrope',sans-serif!important;
  font-size:1rem!important;
  line-height:1.4!important;
}
.process-card p {
  margin:0!important;
  color:#526a63!important;
  font-size:.86rem!important;
  line-height:1.65!important;
}
.home-bottom {
  grid-template-columns:minmax(270px,1fr) minmax(0,1.45fr)!important;
  gap:2.1rem!important;
}
.home-illustration {
  width:100%!important;
  max-width:420px!important;
  max-height:370px!important;
  height:auto!important;
  object-fit:contain!important;
  transform:scale(1.04);
  transform-origin:center;
}
.footer {
  font-size:.84rem!important;
  font-weight:550!important;
}
.st-key-catalogue_search_suggestions,
.st-key-similar_book_suggestions,
.st-key-new_reader_suggestions {
  margin-top:-1rem!important;
}
.st-key-catalogue_search_suggestions .stButton>button,
.st-key-similar_book_suggestions .stButton>button,
.st-key-new_reader_suggestions .stButton>button {
  min-height:2.65rem!important;
}
@media(max-width:850px) {
  .process-card-grid { grid-template-columns:1fr; gap:12px; }
}
@media(max-width:720px) {
  .home-bottom { grid-template-columns:1fr!important; }
  .home-illustration { max-width:360px!important; max-height:310px!important; margin:auto; }
}

</style>
"""


def md_table(headers, rows):
    header = "".join(f"<th>{html.escape(str(v))}</th>" for v in headers)
    body = "".join(
        "<tr>" + "".join(f"<td>{html.escape(str(v))}</td>" for v in row) + "</tr>"
        for row in rows
    )
    st.markdown(
        f'<table class="data-table"><thead><tr>{header}</tr></thead><tbody>{body}</tbody></table>',
        unsafe_allow_html=True,
    )


def stat_cards(items):
    cards = "".join(
        f'<div class="stat-card"><span class="stat-value">{html.escape(value)}</span>'
        f'<div class="stat-label">{html.escape(label)}</div></div>'
        for value, label in items
    )
    st.markdown(
        f'<div class="stats-grid stats-count-{len(items)}">{cards}</div>',
        unsafe_allow_html=True,
    )


def intro_cards(items):
    cards = "".join(
        '<article class="intro-card">'
        f'<div class="intro-card-kicker">{html.escape(kicker)}</div>'
        f'<h3>{html.escape(title)}</h3>'
        f'<p>{html.escape(body)}</p>'
        '</article>'
        for kicker, title, body in items
    )
    st.markdown(f'<div class="intro-card-grid">{cards}</div>', unsafe_allow_html=True)


def section_heading(number, title, intro=None):
    # Subsections use a single aligned heading; numbering is reserved for the
    # four main Project Overview sections.
    st.markdown(
        f'<div class="content-section"><h3>{html.escape(title)}</h3></div>',
        unsafe_allow_html=True,
    )
    if intro:
        st.write(intro)


def show_chart(filename, caption):
    path = BASE_DIR / filename
    if path.exists():
        image_data = base64.b64encode(path.read_bytes()).decode("ascii")
        suffix = path.suffix.lower().replace(".", "") or "png"
        st.markdown(
            f'<figure class="chart-frame"><img class="chart-image" '
            f'src="data:image/{suffix};base64,{image_data}" alt="{html.escape(caption, quote=True)}">'
            f'<figcaption>{html.escape(caption)}</figcaption></figure>',
            unsafe_allow_html=True,
        )
    else:
        st.caption(f"Visualization file not found: {filename}")


# ---------------------------------------------------------------------
# Project content: transcribed from the supplied idea document.
# The DOCX is a design/content reference only; the deployed app does not
# read or require that document.
# ---------------------------------------------------------------------
def render_overview():
    st.markdown('<div class="eyebrow">01&nbsp;&nbsp; Project background</div>', unsafe_allow_html=True)
    st.write(
        "This project focuses on building a book recommendation system that suggests books "
        "based on users' reading preferences and previous interactions. Using book information "
        "and user ratings, I explored different recommendation approaches to identify books "
        "that users may find interesting."
    )

    intro_cards([
        (
            "Understanding the problem",
            "Why is finding the right book difficult?",
            "With a large collection of books available, finding something worth reading can be difficult. Every reader has different interests, and going through thousands of titles takes time. A recommendation system makes discovery easier by identifying books that match a reader's interests.",
        ),
        (
            "The purpose",
            "What does this project aim to do?",
            "The goal is to recommend relevant books using reader preferences and existing rating patterns. I explored different recommendation techniques, compared their performance and selected the approach that provided the best overall results.",
        ),
    ])

    section_heading("03", "The dataset overview")
    st.write("This project uses three datasets, each providing different information required to build the recommendation system.")
    stat_cards([
        ("271,360", "Books: ISBN, title, author, publication year, publisher and image URLs"),
        ("278,858", "Users: user IDs and available demographic information"),
        ("1,149,780", "Ratings: scores from 1 to 10; 0 represents implicit feedback"),
    ])
    st.write(
        "The three datasets are connected through ISBN and User-ID, allowing book information, "
        "user details and their interactions to be combined."
    )


def render_exploration():
    st.markdown('<div class="eyebrow">02&nbsp;&nbsp; Data understanding and preparation</div>', unsafe_allow_html=True)
    st.write(
        "I started by exploring the three datasets to understand the information available, "
        "identify data quality issues and examine how users interact with books. After cleaning "
        "and combining the datasets, I explored rating patterns and prepared the data for building recommendation models."
    )

    section_heading("01", "First look at the data")
    st.write(
        "I checked the structure and dimensions of all three datasets, including column names, "
        "data types, unique values and statistical summaries."
    )
    stat_cards([
        ("271,360", "Books · 8 columns"),
        ("278,858", "Users · 3 columns"),
        ("1.15M", "Ratings · 3 columns"),
    ])
    st.write(
        "The shape and size attributes helped me understand the dimensions and total number of "
        "values. I used info() to inspect column types and non-null counts, describe(include='all') "
        "for statistical summaries, and unique values to understand the number of distinct users, books and categories."
    )

    section_heading("02", "Checking data quality")
    st.write(
        "Before combining the datasets, I checked for missing values, duplicate records and "
        "inconsistent entries. The Books dataset contained missing author, publisher and "
        "publication-year information. The Users dataset also had missing age values. I treated "
        "ages below 5 and above 100 as invalid, replaced them with missing values and used median imputation."
    )
    md_table(
        ["Issue identified", "Action taken"],
        [
            ["Missing book authors", "Replaced with Unknown"],
            ["Missing publishers", "Replaced with Unknown"],
            ["Invalid publication years", "Converted to missing values"],
            ["Publication year 0 or above 2026", "Treated as invalid"],
            ["ISBN formatting issues", "Standardised ISBN values"],
            ["Three identified invalid ISBN records", "Removed from the dataset"],
        ],
    )
    st.write("I also checked duplicate records in all three original datasets. No exact duplicate rows were found at this stage.")

    section_heading("03", "Understanding rating behaviour")
    st.write(
        "The Ratings dataset contains two types of feedback. Explicit ratings are directly "
        "provided by users on a scale of 1 to 10, while a rating of 0 represents an interaction without an explicit rating."
    )
    stat_cards([
        ("433,671", "Explicit ratings · 37.72%"),
        ("716,109", "Implicit interactions · 62.28%"),
        ("1,149,780", "Total ratings and interactions"),
    ])
    st.write(
        "I separated these two types of feedback to understand the available rating information. "
        "Explicit ratings provide direct information about users' preferences and were used by the recommendation models."
    )
    show_chart("rating_distribution.png", "Distribution of Explicit Book Ratings")

    section_heading("04", "Dataset merging and integration")
    st.write(
        "The three datasets contain different pieces of information, connected through ISBN and "
        "User-ID. I checked whether ISBN values in Ratings existed in Books and whether User-IDs matched Users."
    )
    stat_cards([("118,648", "Unmatched ISBN records"), ("0", "Unmatched User-IDs")])
    st.write(
        "I used inner joins to combine the datasets, retaining only records with matching book "
        "and user information. This produced a unified dataset containing ratings, book details and user information."
    )

    section_heading("05", "Final dataset validation")
    st.write("After merging, I checked the resulting dataset again to make sure integration had not introduced unexpected issues.")
    stat_cards([
        ("1,031,144", "Records after merging"),
        ("13", "Columns"),
        ("12 removed", "Exact duplicate rows · 0 remaining after cleaning"),
    ])
    st.write(
        "The merged dataset contained 12 exact duplicate rows, which I removed. I rechecked "
        "missing values and column types. Remaining missing publication years were retained "
        "because they did not prevent book records from being used in the recommendation process."
    )

    section_heading("06", "Exploring rating patterns")
    st.write(
        "The overall rating distribution showed that zero-rated interactions made up the largest "
        "portion of the dataset. I therefore examined explicit ratings separately. Among explicit "
        "ratings, 8 was the most frequently given rating, followed by 10, 7 and 9. Most explicit "
        "ratings were concentrated between 5 and 10."
    )

    section_heading("07", "Exploring books and users")
    st.write("I explored book-level and user-level statistics to understand which books received the most interactions and how activity was distributed across users.")
    md_table(
        ["Measure", "What it represents"],
        [
            ["Total Interactions", "Number of times the book appeared in the ratings data"],
            ["Rating Count", "Number of explicit ratings received"],
            ["Average Rating", "Average of its explicit ratings"],
        ],
    )
    show_chart("top_10_popular_books.png", "Top 10 Popular Books")
    st.write(
        "I also explored author and publisher distributions, active users, user age groups, "
        "interactions across age groups, average ratings by age group and the distribution of "
        "users across countries. Demographic information was not used directly by the final recommendation models."
    )

    section_heading("08", "Understanding user-book interactions")
    st.write(
        "A recommendation system relies on interactions between users and books. I examined "
        "the number of unique users, unique books and actual interactions in the merged dataset."
    )
    stat_cards([("92,106", "Unique users"), ("270,148", "Unique books")])
    st.markdown("**User-Book Matrix Sparsity**")
    stat_cards([("99.995856%", "Empty combinations"), ("0.004144%", "Occupied combinations")])
    show_chart("user_book_sparsity.png", "User-Book Matrix Sparsity")
    st.write(
        "The interaction matrix was extremely sparse. Most users had interacted with only a "
        "small fraction of the available books, creating a challenge for collaborative filtering "
        "because there was limited shared rating information to identify similar users and books."
    )

    section_heading("09", "Preparing book information for Content-Based Filtering")
    st.write(
        "For Content-Based Filtering, I selected ISBN, title, author, publisher and publication "
        "year. I standardised ISBN values, removed duplicate book records and handled missing "
        "text fields. I cleaned book titles and author names by converting them to lowercase, "
        "removing unnecessary characters and standardising spaces."
    )
    st.write(
        "Finally, I combined the book title, author and publisher into a single Content column. "
        "This combined text was used to create numerical book representations using TF-IDF."
    )

    section_heading("10", "Preparing data for recommendation models")
    st.write(
        "Before building the recommendation models, I prepared a common dataset using explicit "
        "ratings only and divided it into training and testing sets. For collaborative filtering, "
        "I applied a minimum threshold of five ratings to both users and books."
    )
    stat_cards([("307,072", "Training records before filtering"), ("76,769", "Testing records")])
    st.write(
        "After filtering, the collaborative-filtering training dataset contained 76,378 records "
        "from 5,076 users and 6,428 books. Eligible testing records were divided into validation "
        "and final testing datasets."
    )
    md_table(
        ["Dataset", "Records"],
        [["Training", "76,378"], ["Validation", "8,102"], ["Final Testing", "8,103"]],
    )
    st.write(
        "Finally, I created a sparse user-book interaction matrix and supporting dictionaries "
        "containing users' highly rated books and previously rated books. These structures were "
        "used by the recommendation models to generate suggestions and evaluate performance."
    )


def render_model_building():
    st.markdown('<div class="eyebrow">03&nbsp;&nbsp; Model building and evaluation</div>', unsafe_allow_html=True)
    st.write(
        "After preparing the datasets, I experimented with five recommendation approaches. "
        "Each uses a different method to identify books users might find interesting. I compared "
        "their performance to select the most suitable approach for the final recommendation system."
    )

    section_heading("01", "Models I explored")
    model_rows = [
        ["Popularity-Based Recommendation", "Recommends books based on how frequently they are interacted with, without considering individual preferences."],
        ["Content-Based Filtering", "Uses book titles, authors and publishers to identify similar books and build recommendations from reading preferences."],
        ["User-Based Collaborative Filtering", "Uses K-Nearest Neighbours to identify users with similar rating patterns and recommend books they rated highly."],
        ["Item-Based Collaborative Filtering", "Uses K-Nearest Neighbours to identify books that receive similar ratings from users."],
        ["Matrix Factorization (Truncated SVD)", "Reduces the user-book interaction matrix into latent factors to estimate user preferences."],
    ]
    md_table(["Approach", "How it works"], model_rows)

    section_heading("02", "Hyperparameter tuning")
    st.write("I experimented with different parameter settings for collaborative filtering and matrix factorization models.")
    md_table(
        ["Model", "Parameter values tested"],
        [
            ["User-Based KNN", "10, 20 and 30 neighbours"],
            ["Item-Based KNN", "10, 20 and 30 neighbours"],
            ["Truncated SVD", "20, 50 and 100 latent factors"],
        ],
    )

    section_heading("03", "Comparing model performance")
    st.write(
        "I evaluated all five approaches using Precision, Recall and F1-score. The evaluation "
        "was performed across 2,751 users, with the models generating up to 10 recommendations per user."
    )
    md_table(
        ["Model", "Precision", "Recall", "F1-score"],
        [
            ["Content-Based", "0.0165", "0.0829", "0.0254"],
            ["Matrix Factorization (SVD)", "0.0169", "0.0777", "0.0253"],
            ["User-Based KNN", "0.0122", "0.0573", "0.0184"],
            ["Item-Based KNN", "0.0120", "0.0513", "0.0178"],
            ["Popularity-Based", "0.0036", "0.0164", "0.0055"],
        ],
    )
    st.write(
        "Content-Based Filtering achieved the highest F1-score, while Matrix Factorization "
        "recorded slightly higher precision. Both approaches performed closely, whereas "
        "Popularity-Based recommendation had the lowest scores."
    )

    section_heading("04", "Selecting the final model")
    st.write(
        "I selected Content-Based Filtering as the final approach because it achieved the "
        "highest F1-score among the five models. Although Matrix Factorization had slightly "
        "higher precision, Content-Based Filtering provided a marginally better balance "
        "between precision and recall. It also uses book information and a user's existing reading preferences."
    )

    section_heading("05", "Understanding Content-Based Filtering")
    st.write(
        "Content-Based Filtering recommends books by comparing their characteristics with a "
        "user's reading preferences. Instead of depending on what similar users have read, it "
        "uses information about the books themselves. For this project, I used book titles, authors and publishers."
    )
    steps = [
        ("Preparing book information", "I selected title, author and publisher and combined them into a single text feature for each book."),
        ("Converting text into numerical features", "I used TF-IDF (Term Frequency-Inverse Document Frequency) to convert the combined book descriptions into numerical vectors. TF-IDF gives more importance to words that distinguish one book from another."),
        ("Building user preference profiles", "I selected books a user had rated 7 or higher and calculated the average of their TF-IDF vectors to represent the user's reading interests."),
        ("Finding similar books", "I compared the user profile with the TF-IDF vectors of all books using cosine similarity. A higher score indicates closer alignment with the user's preferences."),
        ("Generating recommendations", "I ranked books by similarity, excluded books the user had already rated and returned the highest-ranking remaining titles."),
        ("Testing the recommendation function", "I tested the function using User-ID 11676. It used the user's highly rated books to build a preference profile and returned similar books from the catalogue."),
    ]
    process_cards = "".join(
        '<article class="process-card">'
        f'<div class="process-card-index">{i:02d}</div>'
        f'<h4>{html.escape(title)}</h4>'
        f'<p>{html.escape(body)}</p>'
        '</article>'
        for i, (title, body) in enumerate(steps, 1)
    )
    st.markdown(
        f'<div class="process-card-grid">{process_cards}</div>',
        unsafe_allow_html=True,
    )

    st.write(
        "With Content-Based Filtering selected and the recommendation function implemented, "
        "the next step was to prepare the model data and integrate the recommendation process into the Streamlit application."
    )


def render_outcome():
    st.markdown('<div class="eyebrow">04&nbsp;&nbsp; Final outcome</div>', unsafe_allow_html=True)
    section_heading("01", "Final recommendation approach")
    st.write(
        "After comparing five recommendation approaches, I selected Content-Based Filtering "
        "based on its F1-score. It uses book information and a user's previous ratings to "
        "identify books that match their reading preferences. The recommendation function "
        "creates a profile from books a user rated 7 or higher, compares it with the available "
        "catalogue and returns the most similar books."
    )

    section_heading("02", "What the system can do")
    st.markdown("**Book-based recommendations**")
    st.write("Find books with content similar to a user's reading preferences.")
    st.markdown("**Personalised suggestions**")
    st.write("Use previously highly rated books to understand individual preferences.")
    st.markdown("**Book catalogue information**")
    st.write("Use book titles, authors, publishers and available cover images to support discovery.")

    section_heading("03", "Current limitations")
    st.write("Although the system can generate personalised recommendations, there are a few limitations to consider.")
    md_table(
        ["Limitation", "Explanation"],
        [
            ["New users", "Recommendations require existing rating history to understand user preferences. The app's new-reader flow lets a user select books they like to create an initial preference profile."],
            ["Limited book information", "The content model uses title, author and publisher rather than detailed descriptions or genres."],
            ["Sparse interactions", "Most possible user-book combinations have no recorded interaction, limiting the information available for recommendations."],
            ["Recommendation coverage", "The system can only recommend books available in its prepared catalogue."],
        ],
    )

    section_heading("04", "Closing")
    st.write(
        "This project helped me explore different recommendation techniques, compare their "
        "performance and develop a personalised book recommendation approach. The application "
        "brings this functionality into an interactive experience where readers can explore books and receive recommendations."
    )


# ---------------------------------------------------------------------
# Recommendation data and functions
# ---------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading the recommendation model and book catalogue...")
def load_data():
    if not MODEL_FILE.exists():
        raise FileNotFoundError("book_recommender.pkl is missing.")
    if not BOOKS_ZIP.exists():
        raise FileNotFoundError("Books_compressed.zip is missing.")
    if not RATINGS_FILE.exists():
        raise FileNotFoundError("Ratings.csv is missing.")
    if not USERS_FILE.exists():
        raise FileNotFoundError("Users.csv is missing.")

    artifact = joblib.load(MODEL_FILE)
    matrix = artifact["TFIDF_Matrix"].tocsr()
    books = artifact["Book_Content_Df"].reset_index(drop=True).copy()

    required_book_columns = [
        "ISBN", "Book-Title", "Book-Author", "Publisher", "Year-Of-Publication"
    ]
    missing_columns = [c for c in required_book_columns if c not in books.columns]
    if missing_columns:
        raise ValueError("The model's Book_Content_Df is missing columns: " + ", ".join(missing_columns))

    for col in ["Book-Title", "Book-Author", "Publisher"]:
        books[col] = books[col].fillna("").astype(str)

    books["ISBN"] = books["ISBN"].fillna("").astype(str).str.strip().str.upper()

    # Read only the cover-image metadata from the compressed Books.csv.
    with zipfile.ZipFile(BOOKS_ZIP, "r") as archive:
        books_csv = next(
            (name for name in archive.namelist() if Path(name).name.lower() == "books.csv"),
            None,
        )
        if books_csv is None:
            raise FileNotFoundError("Books_compressed.zip must contain Books.csv.")
        with archive.open(books_csv) as csv_file:
            raw_books = pd.read_csv(
                csv_file,
                usecols=["ISBN", "Image-URL-M"],
                dtype=str,
                low_memory=False,
            )

    raw_books["ISBN"] = raw_books["ISBN"].fillna("").astype(str).str.strip().str.upper()
    raw_books = raw_books[
        ~raw_books["ISBN"].isin(["078946697X", "0789466953", "2070426769"])
    ]
    cover_lookup = (
        raw_books.drop_duplicates("ISBN")
        .set_index("ISBN")["Image-URL-M"]
        .to_dict()
    )
    books["Image-URL-M"] = books["ISBN"].map(cover_lookup)

    ratings = pd.read_csv(RATINGS_FILE, dtype={"ISBN": str}, low_memory=False)
    ratings["ISBN"] = ratings["ISBN"].fillna("").astype(str).str.strip().str.upper()
    ratings = ratings.drop_duplicates()
    ratings = ratings[ratings["ISBN"].isin(set(raw_books["ISBN"]))].copy()

    users_frame = pd.read_csv(USERS_FILE, usecols=["User-ID"], low_memory=False)
    users = set(pd.to_numeric(users_frame["User-ID"], errors="coerce").dropna().astype(int).tolist())

    books["interaction_count"] = (
        books["ISBN"].map(ratings["ISBN"].value_counts()).fillna(0).astype(int)
    )

    # Popularity is total interactions grouped by title. The most-interacted
    # edition is used as the displayed book card.
    editions = books[books["interaction_count"] > 0].sort_values(
        "interaction_count", ascending=False, kind="stable"
    )
    editions = editions.assign(row_index=editions.index)
    popular = (
        editions.groupby("Book-Title", sort=False)
        .agg(
            row_index=("row_index", "first"),
            total_interactions=("interaction_count", "sum"),
        )
        .sort_values("total_interactions", ascending=False)
        .head(20)
    )

    # Map ISBN to the model's row index. The prepared book catalogue is expected
    # to have one row per ISBN; keep the first row if a duplicate exists.
    isbn_to_row = {}
    for row_index, isbn in enumerate(books["ISBN"].tolist()):
        if isbn and isbn not in isbn_to_row:
            isbn_to_row[isbn] = row_index

    lower = {
        "Book-Title": books["Book-Title"].str.lower(),
        "Book-Author": books["Book-Author"].str.lower(),
        "Publisher": books["Publisher"].str.lower(),
    }

    if matrix.shape[0] != len(books):
        raise ValueError(
            "The TF-IDF matrix and book catalogue have different row counts. "
            "Please check that book_recommender.pkl is the matching model artifact."
        )

    return matrix, books, ratings, users, isbn_to_row, popular, lower


def find_books(field, query, limit):
    query = query.strip()
    if not query:
        return []

    if field == "Publication Year":
        if not query.isdigit():
            return []
        year_values = pd.to_numeric(BOOKS["Year-Of-Publication"], errors="coerce")
        mask = year_values.eq(int(query))
    elif field == "ISBN":
        normalised = query.upper().replace("-", "").replace(" ", "")
        mask = BOOKS["ISBN"].str.replace("-", "", regex=False).str.replace(" ", "", regex=False).eq(normalised)
    else:
        column = {
            "Book Title": "Book-Title",
            "Author Name": "Book-Author",
            "Publisher": "Publisher",
        }[field]
        mask = LOWER[column].str.contains(query.lower(), regex=False, na=False)

    return (
        BOOKS.loc[mask]
        .sort_values("interaction_count", ascending=False, kind="stable")
        .head(limit)
        .index.tolist()
    )


def get_recommendations(liked_rows, excluded_rows, count):
    liked_rows = [int(x) for x in liked_rows]
    excluded_rows = [int(x) for x in excluded_rows]
    if not liked_rows:
        return []

    profile = np.asarray(MATRIX[liked_rows].mean(axis=0))
    scores = cosine_similarity(profile, MATRIX).ravel()

    valid_exclusions = [x for x in excluded_rows if 0 <= x < len(scores)]
    if valid_exclusions:
        scores[valid_exclusions] = -1

    ranked = np.argsort(scores)[::-1]
    return [int(i) for i in ranked if scores[i] > 0][:count]


def book_label(index):
    row = BOOKS.loc[index]
    title = row["Book-Title"] or "Untitled"
    author = row["Book-Author"] or "Unknown author"
    isbn = row["ISBN"]
    return f"{title} | {author}" + (f" ({isbn})" if isbn else "")


def render_book_cards(rows, notes=None):
    if not rows:
        st.markdown(
            '<div class="empty-state">No books found for this selection. Try a different search or preference.</div>',
            unsafe_allow_html=True,
        )
        return

    cards = []
    for position, row_index in enumerate(rows):
        book = BOOKS.loc[row_index]
        title = str(book.get("Book-Title", "") or "Untitled")
        author = str(book.get("Book-Author", "") or "")
        publisher = str(book.get("Publisher", "") or "")
        year = book.get("Year-Of-Publication", "")
        isbn = str(book.get("ISBN", "") or "")
        image_url = book.get("Image-URL-M", "")

        try:
            year_text = "" if pd.isna(year) or str(year).strip() in ("", "0", "0.0") else str(int(float(year)))
        except (TypeError, ValueError):
            year_text = str(year) if str(year).strip() else ""

        if isinstance(image_url, str) and image_url.strip():
            safe_url = html.escape(image_url.strip().replace("http://", "https://"), quote=True)
            cover = (
                f'<img src="{safe_url}" alt="{html.escape(title, quote=True)} cover" '
                f'loading="lazy" onerror="this.style.display=\'none\';this.nextElementSibling.style.display=\'flex\';">'
                '<div class="cover-fallback" style="display:none">Cover unavailable</div>'
            )
        else:
            cover = '<div class="cover-fallback">Cover unavailable</div>'

        meta = []
        if publisher and publisher.lower() != "unknown":
            meta.append(f"<div>Publisher: {html.escape(publisher)}</div>")
        if year_text:
            meta.append(f"<div>Year: {html.escape(year_text)}</div>")
        if isbn:
            meta.append(f"<div>ISBN: {html.escape(isbn)}</div>")

        note = ""
        if notes and position < len(notes) and notes[position]:
            note = f'<div class="book-note">{html.escape(str(notes[position]))}</div>'

        cards.append(
            '<article class="book-card">'
            f'<div class="book-cover">{cover}</div>'
            f'<div class="book-title" title="{html.escape(title, quote=True)}">{html.escape(title)}</div>'
            f'<div class="book-author">{html.escape(author) if author else "Author unavailable"}</div>'
            f'<div class="book-meta">{"".join(meta)}</div>'
            f'{note}</article>'
        )

    st.markdown(f'<div class="book-grid">{"".join(cards)}</div>', unsafe_allow_html=True)


# ---------------------------------------------------------------------
# Navigation and pages
# ---------------------------------------------------------------------
def render_project_header():
    st.markdown(
        '<div class="project-header">'
        '<div class="project-name">Recommendation System</div>'
        '<div class="model-label">Content-Based Filtering</div>'
        '</div>',
        unsafe_allow_html=True,
    )


def render_compact_navigation(options, active, key_prefix):
    columns = st.columns(len(options), gap="small")
    for i, label in enumerate(options):
        key = f"{key_prefix}_{i}"
        if active == label:
            st.markdown(
                f'<style>.st-key-{key} button{{border:1.5px solid #167f82!important;'
                'color:#145f62!important;background:linear-gradient(120deg,rgba(198,231,224,.98),rgba(222,222,241,.98))!important;'
                'font-weight:700!important;box-shadow:inset 0 0 0 1px rgba(22,127,130,.08)!important;}</style>',
                unsafe_allow_html=True,
            )
        with columns[i]:
            if st.button(label, key=key, use_container_width=True, type="secondary"):
                return label
    return active


def render_home():
    st.markdown('<div class="eyebrow">A Book Recommendation System</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="home-copy"><h1>Discover your next great read.</h1>'
        '<p class="lead">Finding a book that matches your interests shouldn’t be difficult. '
        'This platform brings together book discovery and recommendation techniques to help '
        'you explore new titles, find similar books and discover reads based on your preferences.</p></div>',
        unsafe_allow_html=True,
    )
    st.markdown('<div class="eyebrow" style="margin-top:1.35rem">The collection at a glance</div>', unsafe_allow_html=True)
    stat_cards([
        ("271,360", "Books"),
        ("278,858", "Readers"),
        ("1,149,780", "Ratings & interactions"),
    ])

    image_path = BASE_DIR / "main_page_image.png"
    if image_path.exists():
        image_data = base64.b64encode(image_path.read_bytes()).decode("ascii")
        image_html = f'<img class="home-illustration" src="data:image/png;base64,{image_data}" alt="A reader sitting beneath a tree">'
    else:
        image_html = '<div class="cover-fallback">Main illustration not found</div>'

    st.markdown(
        '<div class="home-bottom"><div>' + image_html + '</div>'
        '<div><div class="home-closing">A world of stories awaits.'
        '<span>Explore beyond your usual reading list. Your next favourite book might be one you haven’t discovered yet.</span>'
        '</div></div></div>',
        unsafe_allow_html=True,
    )


def render_project_overview():
    st.markdown('<div class="eyebrow">Project overview</div>', unsafe_allow_html=True)
    selected = st.session_state.get("overview_section", OVERVIEW_SECTIONS[0])
    new_selected = render_compact_navigation(OVERVIEW_SECTIONS, selected, "overview_section")
    if new_selected != selected:
        st.session_state.overview_section = new_selected
        st.rerun()

    st.markdown('<hr class="section-rule">', unsafe_allow_html=True)
    with st.container():
        if st.session_state.overview_section == "Overview":
            render_overview()
        elif st.session_state.overview_section == "Exploration":
            render_exploration()
        elif st.session_state.overview_section == "Model Building & Evaluation":
            render_model_building()
        else:
            render_outcome()


def render_count_selector(key):
    return st.selectbox("Recommendations", COUNTS, index=1, key=key, label_visibility="visible")


def find_books_global(query, limit=8):
    """Search title, author, publisher, publication year and ISBN in one query.

    Title matches rank first, followed by author, publisher, year and ISBN matches.
    The returned values are row indexes into BOOKS.
    """
    query = query.strip().casefold()
    if not query:
        return []

    title = BOOKS["Book-Title"].fillna("").astype(str).str.casefold()
    author = BOOKS["Book-Author"].fillna("").astype(str).str.casefold()
    publisher = BOOKS["Publisher"].fillna("").astype(str).str.casefold()
    year = BOOKS["Year-Of-Publication"].fillna("").astype(str).str.casefold()
    isbn = BOOKS["ISBN"].fillna("").astype(str).str.casefold()

    # Prefix matches feel more like search suggestions; partial matches follow.
    ranked_groups = [
        BOOKS.index[title.str.startswith(query)],
        BOOKS.index[title.str.contains(query, regex=False)],
        BOOKS.index[author.str.startswith(query)],
        BOOKS.index[author.str.contains(query, regex=False)],
        BOOKS.index[publisher.str.contains(query, regex=False)],
        BOOKS.index[year.str.contains(query, regex=False)],
        BOOKS.index[isbn.str.contains(query.replace("-", "").replace(" ", ""), regex=False)],
    ]

    ranked = []
    seen = set()
    for group in ranked_groups:
        # Within each relevance group, show books with more catalogue interactions first.
        group_rows = (
            BOOKS.loc[group]
            .nlargest(limit, "interaction_count")
            .index.tolist()
        )
        for idx in group_rows:
            idx = int(idx)
            if idx not in seen:
                seen.add(idx)
                ranked.append(idx)
                if len(ranked) >= limit:
                    return ranked
    return ranked


def render_autocomplete(label, query_key, key_prefix, placeholder="Search books by title, author, publisher, year or ISBN..."):
    """One search field with clickable, Google-style suggestions below it."""
    query = st.text_input(label, key=query_key, placeholder=placeholder)
    selected_key = f"{key_prefix}_selected_row"
    last_query_key = f"{key_prefix}_last_query"
    selected_query_key = f"{key_prefix}_selected_query"

    if st.session_state.get(last_query_key) != query:
        st.session_state[selected_key] = None
        st.session_state[selected_query_key] = None
        st.session_state[last_query_key] = query

    selected = st.session_state.get(selected_key)
    if selected is not None and st.session_state.get(selected_query_key) == query:
        if st.button("Change selection", key=f"{key_prefix}_change_selection"):
            st.session_state[selected_key] = None
            st.session_state[selected_query_key] = None
            st.rerun()
        return int(selected)

    if not query.strip():
        return None

    matches = find_books_global(query, limit=8)
    if not matches:
        st.markdown(
            '<div class="empty-state search-empty">No matching books found. Try another title, author or keyword.</div>',
            unsafe_allow_html=True,
        )
        return None

    # Join the suggestion panel to the search field so it behaves like one search control.
    st.markdown(
        f'<style>.st-key-{query_key} div[data-baseweb="input"]>div{{'
        'border-radius:10px 10px 0 0!important;}'
        f'.st-key-{key_prefix}_suggestions{{margin-top:-1rem!important;}}'
        f'.st-key-{key_prefix}_suggestions .stButton>button{{'
        'width:100%;text-align:left;justify-content:flex-start;'
        'background:rgba(250,253,252,.72)!important;border:0!important;'
        'border-bottom:1px solid rgba(67,119,116,.12)!important;'
        'border-radius:0!important;min-height:2.55rem!important;'
        'padding:.55rem .85rem!important;font-weight:500!important;'
        'box-shadow:none!important;color:#294946!important;}'
        f'.st-key-{key_prefix}_suggestions .stButton>button:hover{{'
        'background:rgba(224,241,236,.82)!important;color:#145f62!important;}'
        f'.st-key-{key_prefix}_suggestions{{background:rgba(250,253,252,.56);'
        'border:1px solid rgba(67,119,116,.18);border-top:0;border-radius:0 0 10px 10px;'
        'overflow:hidden;margin-top:.25rem;box-shadow:0 8px 22px rgba(39,77,75,.07);}'
        '</style>',
        unsafe_allow_html=True,
    )
    with st.container(key=f"{key_prefix}_suggestions"):
        for row_index in matches:
            title = str(BOOKS.loc[row_index].get("Book-Title", "") or "Untitled")
            if st.button(title, key=f"{key_prefix}_suggestion_{row_index}", use_container_width=True):
                st.session_state[selected_key] = int(row_index)
                st.session_state[selected_query_key] = query
                st.rerun()
    return None


def render_search_feature():
    st.markdown('<div class="eyebrow">Find a book in the catalogue</div>', unsafe_allow_html=True)
    search_col, count_col = st.columns([4.1, .8], gap="medium")
    with search_col:
        chosen = render_autocomplete(
            "Search",
            "catalogue_search_query",
            "catalogue_search",
            "Search books by title, author, publisher, year or ISBN...",
        )
    with count_col:
        count = render_count_selector("catalogue_search_count")

    if chosen is not None:
        st.markdown(
            '<div class="result-heading">Selected book</div>'
            '<div class="result-subheading">Showing the book you selected.</div>',
            unsafe_allow_html=True,
        )
        render_book_cards([chosen])
    elif st.session_state.get("catalogue_search_query", "").strip():
        st.caption("Choose a title from the suggestions to view its details.")


def render_popular_feature():
    st.markdown('<div class="eyebrow">Reader favourites</div>', unsafe_allow_html=True)
    c1, c2 = st.columns([.75, 3.25], gap="small")
    with c1:
        count = render_count_selector("popular_count")
    with c2:
        st.markdown(
            '<div style="padding-top:2rem;color:#647875;font-size:.82rem">'
            'Books are ranked by total recorded interactions.</div>',
            unsafe_allow_html=True,
        )
    popular_rows = POPULAR.head(count)
    rows = popular_rows["row_index"].astype(int).tolist()
    notes = [f"{int(v):,} interactions" for v in popular_rows["total_interactions"].tolist()]
    st.markdown(
        f'<div class="result-heading">Popular books</div>'
        f'<div class="result-subheading">Showing {len(rows)} titles, ranked by interactions.</div>',
        unsafe_allow_html=True,
    )
    render_book_cards(rows, notes)


def render_book_picker(label, query_key, select_key):
    return render_autocomplete(
        label,
        query_key,
        select_key,
        "Search by book title, author, publisher, year or ISBN...",
    )


def render_similar_feature():
    st.markdown('<div class="eyebrow">Explore books with similar content</div>', unsafe_allow_html=True)
    c1, c2 = st.columns([2.2, .7], gap="medium")
    with c1:
        chosen = render_book_picker("Search", "similar_query", "similar_book")
    with c2:
        count = render_count_selector("similar_count")

    if chosen is not None:
        results = get_recommendations([chosen], [chosen], count)
        st.markdown(
            '<div class="result-heading">Books similar to your selection</div>'
            '<div class="result-subheading">Ranked using TF-IDF and cosine similarity.</div>',
            unsafe_allow_html=True,
        )
        render_book_cards(results)


def render_personalized_feature():
    st.markdown('<div class="eyebrow">Recommendations based on reading preferences</div>', unsafe_allow_html=True)
    mode = st.session_state.get("personal_mode", "Existing User")
    active_mode_key = "personal_existing" if mode == "Existing User" else "personal_new"
    st.markdown(
        f'<style>.st-key-{active_mode_key} button{{border:1.5px solid #167f82!important;'
        'color:#145f62!important;background:linear-gradient(120deg,rgba(198,231,224,.98),rgba(222,222,241,.98))!important;'
        'font-weight:700!important;}}</style>',
        unsafe_allow_html=True,
    )
    mode_cols = st.columns([1, 1, 2.2], gap="small")
    with mode_cols[0]:
        if st.button("Existing user", key="personal_existing", type="primary" if mode == "Existing User" else "secondary", use_container_width=True):
            st.session_state.personal_mode = "Existing User"
            st.rerun()
    with mode_cols[1]:
        if st.button("New reader", key="personal_new", type="primary" if mode == "New User" else "secondary", use_container_width=True):
            st.session_state.personal_mode = "New User"
            st.rerun()

    count_col, _ = st.columns([.75, 3.25], gap="small")
    with count_col:
        count = render_count_selector("personal_count")

    if mode == "Existing User":
        uid = st.text_input("User ID", key="personal_user_id", placeholder="Enter your User ID")
        if uid.strip():
            if not uid.strip().isdigit() or int(uid) not in USERS:
                st.warning("That User ID was not found in the Users dataset.")
                return

            history = RATINGS[
                (pd.to_numeric(RATINGS["User-ID"], errors="coerce") == int(uid))
                & (pd.to_numeric(RATINGS["Book-Rating"], errors="coerce") > 0)
            ].copy()
            history["ISBN"] = history["ISBN"].astype(str).str.strip().str.upper()
            high_rated_isbns = history.loc[
                pd.to_numeric(history["Book-Rating"], errors="coerce") >= 7, "ISBN"
            ].tolist()
            liked_rows = [ISBN_TO_ROW[x] for x in high_rated_isbns if x in ISBN_TO_ROW]
            rated_isbns = history["ISBN"].tolist()
            excluded_rows = [ISBN_TO_ROW[x] for x in rated_isbns if x in ISBN_TO_ROW]

            if not liked_rows:
                st.info("This user has no books rated 7-10 in the prepared catalogue. Try the New reader option.")
                return

            results = get_recommendations(liked_rows, excluded_rows, count)
            st.caption(
                f"Preference profile built from {len(set(liked_rows)):,} highly rated book(s). "
                f"{len(set(excluded_rows)):,} previously rated book(s) excluded."
            )
            render_book_cards(results)
        else:
            st.caption("Enter a User ID to generate personalised recommendations.")
    else:
        chosen = render_book_picker("Search for a book you like", "new_reader_query", "new_reader")
        if chosen is not None:
            if chosen not in st.session_state.liked_books:
                st.session_state.liked_books.append(chosen)
            st.session_state["new_reader_selected_row"] = None
            st.session_state["new_reader_selected_query"] = None
            st.rerun()

        liked = st.session_state.liked_books
        if liked:
            st.markdown("**Books you like**")
            for row_index in list(liked):
                left, right = st.columns([5, .8], gap="small")
                with left:
                    st.write(book_label(row_index))
                with right:
                    if st.button("Remove", key=f"remove_liked_{row_index}"):
                        st.session_state.liked_books = [
                            item for item in st.session_state.liked_books if item != row_index
                        ]
                        st.rerun()

            results = get_recommendations(liked, liked, count)
            st.markdown(
                '<div class="result-heading">Recommended for you</div>'
                '<div class="result-subheading">Based on the books you selected.</div>',
                unsafe_allow_html=True,
            )
            render_book_cards(results)
        else:
            st.caption("Search for books you enjoy and add them to build your preference profile.")


def render_recommendation_system():
    st.markdown('<div class="eyebrow">Book discovery</div>', unsafe_allow_html=True)
    selected = st.session_state.get("recommendation_feature", RECOMMENDATION_FEATURES[0])
    new_selected = render_compact_navigation(RECOMMENDATION_FEATURES, selected, "recommendation_feature")
    if new_selected != selected:
        st.session_state.recommendation_feature = new_selected
        st.rerun()

    st.markdown('<hr class="section-rule">', unsafe_allow_html=True)

    if st.session_state.recommendation_feature == "Search & Discover":
        render_search_feature()
    elif st.session_state.recommendation_feature == "Popular Books":
        render_popular_feature()
    elif st.session_state.recommendation_feature == "Similar Books":
        render_similar_feature()
    else:
        render_personalized_feature()


# ---------------------------------------------------------------------
# App entry point
# ---------------------------------------------------------------------
st.markdown(CSS, unsafe_allow_html=True)

for key, default in {
    "page": "Home",
    "overview_section": OVERVIEW_SECTIONS[0],
    "recommendation_feature": RECOMMENDATION_FEATURES[0],
    "personal_mode": "Existing User",
    "liked_books": [],
}.items():
    st.session_state.setdefault(key, default)

# The project title in the sidebar returns to the main landing page.
if st.query_params.get("home") == "1":
    st.session_state.page = "Home"
    del st.query_params["home"]

with st.sidebar:
    st.markdown(
        '<a class="sidebar-brand" href="?home=1" target="_self" '
        'style="display:block;text-decoration:none;color:inherit">Book Recommendation</a>',
        unsafe_allow_html=True,
    )
    st.markdown('<div class="sidebar-note">Navigate</div>', unsafe_allow_html=True)
    active_sidebar_key = "sidebar_project" if st.session_state.page == "Project Overview" else "sidebar_recommend" if st.session_state.page == "Recommendation System" else ""
    if active_sidebar_key:
        st.markdown(
            f'<style>.st-key-{active_sidebar_key} button{{border:1.5px solid #167f82!important;'
            'color:#145f62!important;background:linear-gradient(120deg,rgba(198,231,224,.98),rgba(222,222,241,.98))!important;'
            'font-weight:700!important;}}</style>',
            unsafe_allow_html=True,
        )

    if st.button(
        "Project Overview",
        key="sidebar_project",
        use_container_width=True,
        type="secondary",
    ):
        st.session_state.page = "Project Overview"
        st.rerun()

    if st.button(
        "Recommendation System",
        key="sidebar_recommend",
        use_container_width=True,
        type="secondary",
    ):
        st.session_state.page = "Recommendation System"
        st.rerun()

render_project_header()

if st.session_state.page == "Home":
    render_home()
elif st.session_state.page == "Project Overview":
    render_project_overview()
else:
    required = [MODEL_FILE, BOOKS_ZIP, RATINGS_FILE, USERS_FILE]
    missing = [path.name for path in required if not path.exists()]
    if missing:
        st.error("Missing required project files: " + ", ".join(missing))
    else:
        try:
            (
                MATRIX,
                BOOKS,
                RATINGS,
                USERS,
                ISBN_TO_ROW,
                POPULAR,
                LOWER,
            ) = load_data()
            render_recommendation_system()
        except Exception as exc:
            st.error(f"The recommendation system could not be loaded: {exc}")

st.markdown(
    '<div class="footer"><span>Book Recommendation System · DS Project</span>'
    '<span>Built by Harshavardhan Ganapuram</span></div>',
    unsafe_allow_html=True,
)
