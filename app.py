from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

from train_model import prepare_industrial_data, read_dataset

pio.templates.default = "plotly_white"
pio.templates["plotly_white"].layout.paper_bgcolor = "#ffffff"
pio.templates["plotly_white"].layout.plot_bgcolor = "#ffffff"
pio.templates["plotly_white"].layout.font = dict(family="DM Sans, Arial, sans-serif", color="#334155")
pio.templates["plotly_white"].layout.colorway = ["#2563eb", "#12b8c8", "#ef4444", "#7c3aed", "#16a34a"]

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "industrial data.csv"
REPORT_DIR = ROOT / "reports"
MODEL_DIR = ROOT / "models"

st.set_page_config(page_title="Industrial Predictive Maintenance", page_icon="⚙️", layout="wide", initial_sidebar_state="expanded")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@600;700;800&display=swap');

:root {
    --navy: #0b1f33;
    --navy-2: #102a43;
    --blue: #1d64f0;
    --cyan: #12b8c8;
    --slate: #64748b;
    --surface: #ffffff;
    --line: #e8eef5;
}

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
    background: #f4f7fb;
}

[data-testid="stAppViewContainer"] {
    background:
        radial-gradient(circle at 85% 2%, rgba(29,100,240,.08), transparent 24rem),
        linear-gradient(135deg, #f8fafc 0%, #f2f6fb 100%);
}

[data-testid="stHeader"] {
    background: transparent;
}

[data-testid="stToolbar"] {
    opacity: .8;
}

.block-container {
    max-width: 1500px;
    padding: 1.2rem 2.2rem 3rem 2.2rem;
}

/* Sidebar */
[data-testid="stSidebar"] {
    display: none;
}

[data-testid="collapsedControl"] {
    display: none;
}

.topbar {
    display: grid;
    grid-template-columns: 230px 1fr;
    align-items: center;
    gap: 20px;
    margin: 0 0 14px;
    padding: 10px 12px;
    background: rgba(255,255,255,.92);
    border: 1px solid var(--line);
    border-radius: 16px;
    box-shadow: 0 8px 24px rgba(38,69,99,.06);
    backdrop-filter: blur(12px);
}

.brand {
    display: flex;
    align-items: center;
    gap: 10px;
    padding-left: 6px;
    color: var(--navy);
    font-family: 'Manrope', sans-serif;
    font-weight: 800;
    animation: brandEnter .55s cubic-bezier(.2,.8,.2,1) both;
}

.brand-mark {
    width: 38px;
    height: 38px;
    display: grid;
    place-items: center;
    border-radius: 12px;
    color: white;
    background: linear-gradient(135deg, var(--blue), var(--cyan));
    box-shadow: 0 8px 18px rgba(29,100,240,.20);
    position: relative;
    overflow: hidden;
    transition: transform .35s cubic-bezier(.2,.8,.2,1), box-shadow .35s ease;
    background: linear-gradient(135deg, #1d64f0, #12b8c8, #7c3aed, #1d64f0);
    background-size: 300% 300%;
    animation: brandColorFlow 5s ease infinite;
}

.brand-mark::after {
    content: '';
    position: absolute;
    width: 24px;
    height: 60px;
    left: -36px;
    top: -12px;
    transform: rotate(24deg);
    background: rgba(255,255,255,.36);
    animation: brandShine 4.5s ease-in-out infinite;
}

.brand:hover .brand-mark {
    transform: rotate(8deg) scale(1.06);
    box-shadow: 0 10px 22px rgba(29,100,240,.28);
}

.nav-radio [data-testid="stRadio"] {
    width: 100%;
}

.nav-radio [role="radiogroup"] {
    display: flex;
    justify-content: flex-end;
    gap: 5px;
}

.nav-radio [role="radio"] {
    border: 1px solid transparent;
    border-radius: 10px;
    padding: 9px 12px;
    transition: all .20s ease;
}

.nav-radio [role="radio"]:hover {
    background: #eef4fb;
    transform: translateY(-1px);
}

.nav-radio [role="radio"] > div:first-child,
.nav-radio [role="radio"] svg {
    display: none;
}

.nav-radio [role="radio"][aria-checked="true"] {
    color: #ffffff;
    background: var(--navy-2);
    box-shadow: 0 6px 16px rgba(16,42,67,.14);
}

.nav-radio [role="radio"] p {
    color: inherit;
    font-size: 13px;
    font-weight: 700;
}

.context-strip {
    display: flex;
    gap: 8px;
    animation: contextEnter .55s .18s cubic-bezier(.2,.8,.2,1) both;
}

.context-chip {
    background: #f6f9fc;
    border: 1px solid var(--line);
    border-radius: 999px;
    padding: 7px 10px;
    color: #64748b;
    font-size: 12px;
    transition: transform .2s ease, border-color .2s ease, background .2s ease,
                box-shadow .2s ease;
    background: linear-gradient(110deg, #f6f9fc, #edf5ff, #eefcff, #f6f9fc);
    background-size: 260% 100%;
    animation: chipColorFlow 6s ease infinite;
}

.context-chip:hover {
    transform: translateY(-2px);
    border-color: #cfdaea;
    background: #ffffff;
    box-shadow: 0 8px 18px rgba(38,69,99,.08);
}

.context-chip strong {
    display: inline-block;
    animation: numberPop .75s .35s cubic-bezier(.2,.8,.2,1) both;
}

@media (max-width: 1100px) {
    .topbar { grid-template-columns: 1fr; }
    .nav-radio [role="radiogroup"] { justify-content: flex-start; flex-wrap: wrap; }
}

@media (max-width: 700px) {
    .topbar { padding: 8px; }
    .brand { padding-left: 2px; }
    .nav-radio [role="radio"] { padding: 8px 9px; }
}

/* Hero */
.hero {
    position: relative;
    overflow: hidden;
    min-height: 118px;
    display: flex;
    flex-direction: column;
    justify-content: center;
    background:
        linear-gradient(100deg, rgba(7,29,51,.96), rgba(20,79,132,.88)),
        url('https://images.unsplash.com/photo-1504917595217-d4dc5ebe6122?auto=format&fit=crop&w=1600&q=70') center/cover;
    color: white;
    border: 1px solid rgba(255,255,255,.10);
    border-radius: 20px;
    padding: 24px 30px;
    margin: 0 0 20px 0;
    box-shadow: 0 16px 38px rgba(23,63,102,.16);
    animation: heroEnter .65s cubic-bezier(.2,.8,.2,1) both;
}

.hero::before {
    content: '';
    position: absolute;
    width: 220px;
    height: 220px;
    right: -55px;
    top: -125px;
    border-radius: 50%;
    border: 38px solid rgba(56,189,248,.10);
    animation: pulseRing 5s ease-in-out infinite;
}

.hero h1 {
    position: relative;
    z-index: 1;
    margin: 0;
    font-family: 'Manrope', sans-serif;
    font-size: clamp(24px, 2.2vw, 34px);
    letter-spacing: -.02em;
}

.hero p {
    position: relative;
    z-index: 1;
    margin: 7px 0 0;
    color: #bad2e5;
    font-size: 14px;
    letter-spacing: .03em;
}

.hero-status {
    position: absolute;
    right: 26px;
    bottom: 20px;
    z-index: 2;
    display: inline-flex;
    align-items: center;
    gap: 8px;
    background: rgba(255,255,255,.10);
    border: 1px solid rgba(255,255,255,.14);
    border-radius: 999px;
    padding: 7px 12px;
    font-size: 12px;
    color: #e9f5ff;
    backdrop-filter: blur(8px);
}

.hero-status::before {
    content: '';
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background: #34d399;
    box-shadow: 0 0 0 5px rgba(52,211,153,.12);
    animation: statusPulse 1.8s ease-out infinite;
}

/* Notice */
.notice {
    background: linear-gradient(90deg,#fff8e8,#fffdf7);
    border: 1px solid #fde7bd;
    border-left: 5px solid #f59e0b;
    padding: 13px 16px;
    border-radius: 12px;
    color: #7c4b10;
    margin-bottom: 18px;
    box-shadow: 0 5px 16px rgba(180,120,30,.05);
}

/* Page and section headings */
h1, h2, h3 {
    font-family: 'Manrope', sans-serif;
    color: var(--navy);
}

[data-testid="stMarkdownContainer"] h3 {
    margin-bottom: 12px;
}

.section-title {
    margin: 4px 0 14px;
    color: #0f172a !important;
    font-family: 'Manrope', sans-serif;
    font-size: 22px;
    font-weight: 800;
    letter-spacing: -.01em;
    opacity: 1 !important;
    text-shadow: none;
}

/* KPI cards */
[data-testid="stMetric"] {
    position: relative;
    overflow: hidden;
    background: rgba(255,255,255,.96);
    border: 1px solid var(--line);
    border-radius: 16px;
    padding: 18px 18px 16px;
    box-shadow: 0 8px 24px rgba(38,69,99,.06);
    transition: transform .25s ease, box-shadow .25s ease, border-color .25s ease;
    animation: cardEnter .55s cubic-bezier(.2,.8,.2,1) both;
}

[data-testid="stMetric"]::after {
    content: '';
    position: absolute;
    left: 0;
    bottom: 0;
    width: 100%;
    height: 3px;
    background: linear-gradient(90deg, var(--blue), var(--cyan));
    transform: scaleX(.18);
    transform-origin: left;
    transition: transform .25s ease;
    background: linear-gradient(90deg, #1d64f0, #12b8c8, #7c3aed, #1d64f0);
    background-size: 300% 100%;
    animation: metricColorFlow 4s ease infinite;
}

[data-testid="stMetric"]:hover {
    transform: translateY(-4px);
    border-color: #d8e5f3;
    box-shadow: 0 14px 32px rgba(38,69,99,.10);
}

[data-testid="stMetric"]:hover::after {
    transform: scaleX(1);
}

[data-testid="stMetricLabel"] {
    color: #718096;
    font-weight: 600;
    font-size: 13px;
}

[data-testid="stMetricValue"] {
    color: var(--navy) !important;
    font-family: 'Manrope', sans-serif;
    font-weight: 800;
}

/* Charts, sliders, inputs and containers */
[data-testid="stPlotlyChart"] {
    border: 1px solid #e2e8f0;
    border-radius: 18px;
    background: #ffffff;
    box-shadow: 0 12px 32px rgba(15,23,42,.07);
}

[data-testid="stPlotlyChart"]:hover {
    transform: translateY(-2px);
    box-shadow: 0 14px 32px rgba(38,69,99,.09);
}

[data-testid="stDataFrame"] {
    border: 1px solid var(--line);
    border-radius: 14px;
    overflow: hidden;
    box-shadow: 0 8px 24px rgba(38,69,99,.055);
}

[data-baseweb="input"],
[data-baseweb="select"] > div,
[data-baseweb="textarea"] {
    background: #ffffff !important;
    color: #0f172a !important;
}

[data-baseweb="input"] input,
[data-baseweb="select"] span,
[data-baseweb="select"] div,
[data-baseweb="textarea"] textarea,
[data-testid="stTextInput"] input,
[data-testid="stNumberInput"] input {
    color: #0f172a !important;
    -webkit-text-fill-color: #0f172a !important;
}

[data-baseweb="popover"] {
    color: #0f172a !important;
}

[data-testid="stSlider"] [role="slider"] {
    background: var(--blue);
    box-shadow: 0 0 0 4px rgba(29,100,240,.10);
}

[data-testid="stInfo"] {
    border-radius: 12px;
    border-left: 4px solid #1d64f0;
}

/* Modern pill navigation */
[data-testid="stPills"] {
    width: 100%;
    display: flex;
    justify-content: flex-end;
}

[data-testid="stPills"] button,
[data-testid="stPills"] button[aria-pressed="false"] {
    margin: 0 2px;
    min-height: 36px;
    padding: 6px 8px;
    font-size: 12px;
    white-space: nowrap;
}

[data-testid="stPills"] button[aria-pressed="true"],
[data-testid="stPills"] button[aria-selected="true"],
[data-testid="stPills"] button[data-selected="true"] {
    color: #ffffff !important;
    border: 1px solid var(--navy-2) !important;
    background: var(--navy-2) !important;
    box-shadow: 0 7px 16px rgba(16,42,67,.14) !important;
}

/* Custom top navigation buttons */
[data-testid="stHorizontalBlock"] button {
    min-height: 38px;
    border-radius: 10px;
    font-size: 12px;
    font-weight: 700;
    white-space: nowrap;
    transition: all .18s ease;
}

[data-testid="baseButton-secondary"] {
    color: #64748b !important;
    border: 1px solid #edf2f7 !important;
    background: #f8fafc !important;
}

[data-testid="baseButton-secondary"]:hover {
    color: var(--navy) !important;
    border-color: #dce6f0 !important;
    background: #eef4fa !important;
    transform: translateY(-1px);
}

[data-testid="baseButton-primary"] {
    color: #ffffff !important;
    border: 1px solid var(--navy-2) !important;
    background: var(--navy-2) !important;
    box-shadow: 0 7px 16px rgba(16,42,67,.14);
}

[data-testid="baseButton-primary"]:hover {
    background: var(--blue) !important;
    border-color: var(--blue) !important;
}

[data-testid="stButton"] button[kind="primary"] {
    color: #ffffff !important;
    border: 1px solid var(--navy-2) !important;
    background: var(--navy-2) !important;
    box-shadow: 0 7px 16px rgba(16,42,67,.14) !important;
    border: 1px solid transparent !important;
    background: linear-gradient(110deg, #102a43, #1d64f0, #12b8c8, #102a43) !important;
    background-size: 300% 100% !important;
    animation: activeColorFlow 4.5s ease infinite, activeNavPulse .6s ease-out both;
}

[data-testid="stButton"] button[kind="primary"] *,
[data-testid="baseButton-primary"] * {
    color: #ffffff !important;
    -webkit-text-fill-color: #ffffff !important;
    text-shadow: 0 1px 3px rgba(0, 0, 0, .55);
    fill: #ffffff !important;
}

[data-testid="stButton"] button[kind="primary"] p,
[data-testid="stButton"] button[kind="primary"] div,
[data-testid="stButton"] button[kind="primary"] span {
    font-weight: 800 !important;
    opacity: 1 !important;
}

[data-testid="stButton"] button[kind="secondary"] {
    color: #64748b !important;
    border: 1px solid #edf2f7 !important;
    background: #f8fafc !important;
    background: linear-gradient(110deg, #f8fafc, #eef4ff, #ecfeff, #f8fafc) !important;
    background-size: 260% 100% !important;
    transition: color .2s ease, border-color .2s ease, background-position .35s ease,
                transform .2s ease, box-shadow .2s ease;
}

[data-testid="stButton"] button[kind="secondary"]:hover {
    background-position: 100% 50% !important;
    border-color: #a9c2e4 !important;
}

.brand { font-size: 14px; }

@media (max-width: 1250px) {
    [data-testid="stPills"] button { padding: 6px 7px; font-size: 11px; }
}

/* Smooth entry animation */
@keyframes cardEnter {
    from { opacity: 0; transform: translateY(10px); }
    to { opacity: 1; transform: translateY(0); }
}

@keyframes heroEnter {
    from { opacity: 0; transform: translateY(-10px) scale(.985); }
    to { opacity: 1; transform: translateY(0) scale(1); }
}

@keyframes pulseRing {
    0%, 100% { transform: scale(.92); opacity: .55; }
    50% { transform: scale(1.06); opacity: 1; }
}

@keyframes statusPulse {
    0% { box-shadow: 0 0 0 0 rgba(52,211,153,.45); }
    70% { box-shadow: 0 0 0 7px rgba(52,211,153,0); }
    100% { box-shadow: 0 0 0 0 rgba(52,211,153,0); }
}

/* Navigation animations */
.brand {
    animation: brandEnter .55s cubic-bezier(.2,.8,.2,1) both;
}

.brand-mark {
    position: relative;
    overflow: hidden;
    transition: transform .35s cubic-bezier(.2,.8,.2,1), box-shadow .35s ease;
}

.brand-mark::after {
    content: '';
    position: absolute;
    width: 24px;
    height: 60px;
    left: -36px;
    top: -12px;
    transform: rotate(24deg);
    background: rgba(255,255,255,.36);
    animation: brandShine 4.5s ease-in-out infinite;
}

.brand:hover .brand-mark {
    transform: rotate(8deg) scale(1.06);
    box-shadow: 0 10px 22px rgba(29,100,240,.28);
}

[data-testid="stButton"] button {
    position: relative;
    overflow: hidden;
    transition: color .2s ease, background .2s ease, border-color .2s ease,
                transform .2s ease, box-shadow .2s ease;
    animation: navEnter .45s cubic-bezier(.2,.8,.2,1) both;
}

[data-testid="stButton"] button::after {
    content: '';
    position: absolute;
    left: 50%;
    bottom: 3px;
    width: 0;
    height: 2px;
    border-radius: 999px;
    background: #12b8c8;
    transform: translateX(-50%);
    transition: width .22s ease;
}

[data-testid="stButton"] button:hover {
    transform: translateY(-2px);
}

[data-testid="stButton"] button:hover::after,
[data-testid="stButton"] button[kind="primary"]::after {
    width: 34%;
}

[data-testid="stButton"] button[kind="primary"] {
    animation: activeNavPulse .6s ease-out both;
}

[data-testid="stHorizontalBlock"] [data-testid="column"]:nth-child(1) button { animation-delay: .04s; }
[data-testid="stHorizontalBlock"] [data-testid="column"]:nth-child(2) button { animation-delay: .09s; }
[data-testid="stHorizontalBlock"] [data-testid="column"]:nth-child(3) button { animation-delay: .14s; }
[data-testid="stHorizontalBlock"] [data-testid="column"]:nth-child(4) button { animation-delay: .19s; }
[data-testid="stHorizontalBlock"] [data-testid="column"]:nth-child(5) button { animation-delay: .24s; }

.context-strip {
    animation: contextEnter .55s .18s cubic-bezier(.2,.8,.2,1) both;
}

.context-chip {
    transition: transform .2s ease, border-color .2s ease, background .2s ease,
                box-shadow .2s ease;
}

.context-chip:hover {
    transform: translateY(-2px);
    border-color: #cfdaea;
    background: #ffffff;
    box-shadow: 0 8px 18px rgba(38,69,99,.08);
}

.context-chip strong {
    display: inline-block;
    animation: numberPop .75s .35s cubic-bezier(.2,.8,.2,1) both;
}

/* Navigation keyframes */
@keyframes brandEnter {
    from { opacity: 0; transform: translateX(-12px); }
    to { opacity: 1; transform: translateX(0); }
}

@keyframes brandShine {
    0%, 65% { left: -36px; }
    82%, 100% { left: 58px; }
}

@keyframes navEnter {
    from { opacity: 0; transform: translateY(-7px); }
    to { opacity: 1; transform: translateY(0); }
}

@keyframes activeNavPulse {
    0% { box-shadow: 0 0 0 0 rgba(29,100,240,.26); }
    55% { box-shadow: 0 0 0 7px rgba(29,100,240,0); }
    100% { box-shadow: 0 7px 16px rgba(16,42,67,.14); }
}

@keyframes contextEnter {
    from { opacity: 0; transform: translateY(-6px); }
    to { opacity: 1; transform: translateY(0); }
}

@keyframes numberPop {
    0% { opacity: 0; transform: scale(.75); }
    70% { transform: scale(1.08); }
    100% { opacity: 1; transform: scale(1); }
}

/* Animated color effects */
.brand-mark {
    background: linear-gradient(135deg, #1d64f0, #12b8c8, #7c3aed, #1d64f0);
    background-size: 300% 300%;
    animation: brandColorFlow 5s ease infinite;
}

[data-testid="stButton"] button[kind="primary"] {
    border: 1px solid transparent !important;
    background: linear-gradient(110deg, #102a43, #1d64f0, #12b8c8, #102a43) !important;
    background-size: 300% 100% !important;
    animation: activeColorFlow 4.5s ease infinite, activeNavPulse .6s ease-out both;
}

[data-testid="stButton"] button[kind="secondary"] {
    background: linear-gradient(110deg, #f8fafc, #eef4ff, #ecfeff, #f8fafc) !important;
    background-size: 260% 100% !important;
    transition: color .2s ease, border-color .2s ease, background-position .35s ease,
                transform .2s ease, box-shadow .2s ease;
}

[data-testid="stButton"] button[kind="secondary"]:hover {
    background-position: 100% 50% !important;
    border-color: #a9c2e4 !important;
}

.context-chip {
    background: linear-gradient(110deg, #f6f9fc, #edf5ff, #eefcff, #f6f9fc);
    background-size: 260% 100%;
    animation: chipColorFlow 6s ease infinite;
}

.context-chip:nth-child(2) { animation-delay: .7s; }
.context-chip:nth-child(3) { animation-delay: 1.4s; }

[data-testid="stMetric"]::after {
    background: linear-gradient(90deg, #1d64f0, #12b8c8, #7c3aed, #1d64f0);
    background-size: 300% 100%;
    animation: metricColorFlow 4s ease infinite;
}

.detail-card {
    border-image: linear-gradient(120deg, #dfe7f0, #b9d7ee, #dfe7f0) 1;
}

.detail-card:hover {
    border-color: #a7c4e1;
}

/* High-contrast informational text */
.detail-grid,
.threshold-row {
    color: #1e293b;
}

.detail-card {
    color: #334155;
}

.detail-card h4,
.detail-card h4 * {
    color: #0f172a !important;
    font-weight: 800;
}

.detail-card p,
.detail-card p * {
    color: #475569 !important;
}

.detail-card b,
.detail-card strong {
    color: #0f172a !important;
    font-weight: 800;
}

.detail-card .detail-icon {
    color: #1d64f0 !important;
}

.threshold {
    color: #334155 !important;
}

.threshold b,
.threshold strong {
    color: inherit !important;
}

.threshold.low,
.threshold.low * { color: #166534 !important; }
.threshold.medium,
.threshold.medium * { color: #92400e !important; }
.threshold.high,
.threshold.high * { color: #991b1b !important; }

/* Correct text contrast by section */
.hero h1 {
    color: #ffffff !important;
    text-shadow: 0 2px 12px rgba(0,0,0,.20);
}

.hero p {
    color: #dbeafe !important;
}

.hero-status {
    color: #ecfdf5 !important;
}

[data-testid="stMain"] h1,
[data-testid="stMain"] h2,
[data-testid="stMain"] h3,
[data-testid="stMain"] h4 {
    color: #0f172a !important;
}

.hero h1,
.hero h1 *,
.hero p,
.hero p * {
    color: #ffffff !important;
}

.hero p {
    color: #dbeafe !important;
}

[data-testid="stMarkdownContainer"] p,
[data-testid="stMarkdownContainer"] li {
    color: #475569;
}

[data-testid="stMetricLabel"] {
    color: #64748b !important;
}

[data-testid="stMetricValue"] {
    color: #0f172a !important;
}

[data-baseweb="select"],
[data-baseweb="select"] *,
[data-baseweb="menu"],
[data-baseweb="menu"] * {
    background: #ffffff !important;
    color: #0f172a !important;
}

[data-baseweb="input"],
[data-baseweb="textarea"] {
    background: #ffffff !important;
}

.risk-status {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    margin: 4px 0 10px;
    border-radius: 12px;
    border: 1px solid currentColor;
    padding: 12px 14px;
    font-size: 15px;
}

.risk-status strong {
    font-size: 18px;
    color: inherit;
}

.risk-status span {
    color: #475569;
    font-size: 12px;
}

[data-testid="stSelectbox"],
[data-testid="stSelectbox"] > div,
[data-testid="stSelectbox"] [data-baseweb="select"],
[data-testid="stSelectbox"] [data-baseweb="select"] > div,
[data-testid="stSelectbox"] [role="combobox"],
[data-testid="stTextInput"] input,
[data-testid="stNumberInput"] input {
    background: #ffffff !important;
    color: #0f172a !important;
    -webkit-text-fill-color: #0f172a !important;
}

[data-testid="stSelectbox"] svg,
[data-testid="stSelectbox"] [aria-hidden="true"] {
    color: #334155 !important;
    fill: #334155 !important;
}
</style>
""", unsafe_allow_html=True)


@st.cache_data(ttl=300)
def load_data():
    raw = read_dataset(DATA_PATH)
    cleaned, meta = prepare_industrial_data(raw)
    return cleaned.replace([np.inf, -np.inf], np.nan).dropna(), meta


@st.cache_resource
def load_model(model_name: str):
    file_name = model_name.lower().replace(" ", "_") + ".joblib"
    return joblib.load(MODEL_DIR / file_name)


def risk_category(probability: float) -> str:
    if probability < 0.35:
        return "Low Risk"
    if probability < 0.65:
        return "Medium Risk"
    return "High Risk"


def recommendation(category: str) -> str:
    if category == "Low Risk":
        return "Continue routine monitoring. Record the next planned inspection normally."
    if category == "Medium Risk":
        return "Increase inspection frequency, review sensor trends, and schedule preventive maintenance."
    return "Perform maintenance inspection promptly and verify temperature, vibration, pressure, and operating-hours history."


def ensure_model_files():
    if not (MODEL_DIR / "random_forest.joblib").exists() or not (MODEL_DIR / "decision_tree.joblib").exists():
        st.warning("Training machine learning models for the first time...")
        import subprocess, sys
        subprocess.run([sys.executable, str(ROOT / "train_model.py")], cwd=ROOT, check=True)


def machine_probability(model_name: str, row: pd.DataFrame):
    bundle = load_model(model_name)
    pipeline = bundle["pipeline"]
    probability = pipeline.predict_proba(row[bundle["feature_columns"]])[0]
    classes = pipeline.classes_
    failure_index = int(np.where(classes == 1)[0][0]) if 1 in classes else int(np.argmax(probability))
    return float(probability[failure_index])


def gauge(probability: float, category: str):
    color = {"Low Risk": "#16a34a", "Medium Risk": "#f59e0b", "High Risk": "#dc2626"}[category]
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=probability * 100,
        number={"suffix": "%", "font": {"size": 32}},
        gauge={
            "axis": {"range": [0, 100]},
            "bar": {"color": color},
            "steps": [{"range": [0, 35], "color": "#dcfce7"}, {"range": [35, 65], "color": "#fef3c7"}, {"range": [65, 100], "color": "#fee2e2"}],
        },
    ))
    fig.update_layout(height=250, margin=dict(l=30, r=30, t=20, b=10), paper_bgcolor="rgba(0,0,0,0)")
    return fig


def style_chart(fig):
    fig.update_layout(
        template="plotly_white",
        paper_bgcolor="#ffffff",
        plot_bgcolor="#ffffff",
        font=dict(family="DM Sans, Arial, sans-serif", color="#334155", size=12),
        title_font=dict(family="Manrope, Arial, sans-serif", color="#0f172a", size=17),
        legend=dict(font=dict(color="#334155", size=12), bgcolor="rgba(255,255,255,.92)", bordercolor="#e2e8f0", borderwidth=1),
        margin=dict(l=58, r=24, t=62, b=52),
        hoverlabel=dict(bgcolor="#0f172a", bordercolor="#0f172a", font=dict(color="#ffffff", size=12)),
    )
    fig.update_xaxes(color="#475569", title_font=dict(color="#334155", size=12), gridcolor="#edf2f7", gridwidth=1, zeroline=False, linecolor="#cbd5e1", tickfont=dict(color="#64748b"), showline=True, mirror=False)
    fig.update_yaxes(color="#475569", title_font=dict(color="#334155", size=12), gridcolor="#edf2f7", gridwidth=1, zeroline=False, linecolor="#cbd5e1", tickfont=dict(color="#64748b"), showline=False)
    return fig


ensure_model_files()
data, meta = load_data()

brand_col, nav_col = st.columns([1.35, 3.65], gap="medium")
with brand_col:
    st.markdown('<div class="brand"><div class="brand-mark">⚙</div><div>Maintenance AI</div></div>', unsafe_allow_html=True)

nav_items = ["Factory Overview", "Machine Monitoring", "Data Analytics", "AI Prediction", "Model Performance"]
if "top_navigation" not in st.session_state:
    st.session_state.top_navigation = "Factory Overview"

nav_columns = st.columns(len(nav_items), gap="small")
for index, item in enumerate(nav_items):
    is_active = st.session_state.top_navigation == item
    if nav_columns[index].button(
        item,
        key=f"nav_{index}",
        use_container_width=True,
        type="primary" if is_active else "secondary",
    ):
        st.session_state.top_navigation = item

page = st.session_state.top_navigation

st.markdown(
    f'<div class="context-strip"><span class="context-chip"><strong>{len(data):,}</strong> records</span>'
    f'<span class="context-chip"><strong>{data["Machine ID"].nunique():,}</strong> machines</span>'
    f'<span class="context-chip"><strong>{data["Machine Type"].nunique():,}</strong> types</span></div>',
    unsafe_allow_html=True,
)

st.markdown('<div style="height:12px"></div>', unsafe_allow_html=True)

st.markdown('<div class="hero"><div><h1>Industrial Predictive Maintenance System</h1><p>Sensor intelligence · Failure risk · Maintenance decisions</p></div><div class="hero-status">System monitoring active</div></div>', unsafe_allow_html=True)

if not meta["real_sensor_columns"]:
    st.markdown('<div class="notice"><b>Dataset notice:</b> The supplied CSV does not contain an industrial sensor schema. The system has generated clearly identified demonstration sensor proxies and a derived stress-based historical target. Replace the CSV with genuine machine data for operational deployment.</div>', unsafe_allow_html=True)

if page == "Factory Overview":
    st.markdown('<h2 class="section-title">Factory Overview</h2>', unsafe_allow_html=True)
    rf = load_model("Random Forest")
    all_probs = rf["pipeline"].predict_proba(data[rf["feature_columns"]])[:, list(rf["pipeline"].classes_).index(1)] if 1 in rf["pipeline"].classes_ else rf["pipeline"].predict_proba(data[rf["feature_columns"]])[:, -1]
    risk_categories = pd.Series([risk_category(p) for p in all_probs])
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Monitored Records", f"{len(data):,}")
    c2.metric("Low-Risk Records", f"{(risk_categories == 'Low Risk').sum():,}")
    c3.metric("Medium-Risk Records", f"{(risk_categories == 'Medium Risk').sum():,}")
    c4.metric("High-Risk Records", f"{(risk_categories == 'High Risk').sum():,}")

    left, right = st.columns([1.6, 1])
    with left:
        trend = data.groupby(data["Timestamp"].dt.to_period("M").astype(str)).agg({"Temperature C":"mean", "Vibration mm/s":"mean", "Pressure bar":"mean"}).reset_index().rename(columns={"Timestamp":"Month"})
        fig = go.Figure()
        for column in ["Temperature C", "Vibration mm/s", "Pressure bar"]:
            fig.add_trace(go.Scatter(x=trend["Month"], y=trend[column], mode="lines+markers", name=column))
        fig.update_layout(title="Average Sensor Trend", height=390, legend=dict(orientation="h"), margin=dict(l=20,r=20,t=60,b=20))
        st.plotly_chart(style_chart(fig), use_container_width=True)
    with right:
        failure_counts = data["Historical Failure"].value_counts().rename(index={0:"Healthy / Low stress", 1:"Historical failure risk"})
        fig = px.pie(values=failure_counts.values, names=failure_counts.index, hole=.58, color_discrete_sequence=["#38bdf8", "#ef4444"])
        fig.update_layout(title="Historical Failure Distribution", height=390, margin=dict(l=20,r=20,t=60,b=20))
        st.plotly_chart(style_chart(fig), use_container_width=True)

    st.caption("A live summary of the records analyzed and the estimated maintenance priority for each machine record.")

    high_count = int((risk_categories == 'High Risk').sum())
    medium_count = int((risk_categories == 'Medium Risk').sum())
    historical_count = int(data["Historical Failure"].sum())
    st.markdown(
        '<div class="detail-grid">'
        '<div class="detail-card"><div class="detail-icon">AI</div><h4>How risk is classified</h4><p>The Random Forest estimates a failure-risk probability. Clear thresholds convert that probability into Low, Medium, or High priority.</p></div>'
        f'<div class="detail-card"><div class="detail-icon">H</div><h4>Immediate attention</h4><p><b>{high_count:,}</b> records are in the High-Risk category and should be reviewed before routine scheduling.</p></div>'
        f'<div class="detail-card"><div class="detail-icon">Σ</div><h4>Historical context</h4><p><b>{historical_count:,}</b> records are marked as historical failure-risk cases, with <b>{medium_count:,}</b> requiring closer monitoring.</p></div>'
        '</div>',
        unsafe_allow_html=True,
    )

elif page == "Machine Monitoring":
    st.markdown('<h2 class="section-title">Machine Monitoring</h2>', unsafe_allow_html=True)
    st.caption("Select a machine and inspect its latest sensor readings and historical operating behavior.")

    col1, col2, col3 = st.columns(3)
    machine_types = ["All"] + sorted(data["Machine Type"].dropna().astype(str).unique())
    selected_type = col1.selectbox("Machine type", machine_types)
    filtered = data if selected_type == "All" else data[data["Machine Type"] == selected_type]
    machine_ids = sorted(filtered["Machine ID"].dropna().astype(str).unique())
    selected_machine = col2.selectbox("Machine", machine_ids)
    search = col3.text_input("Search machine ID")
    if search:
        filtered = filtered[filtered["Machine ID"].astype(str).str.contains(search, case=False, na=False)]

    machine_rows = filtered[filtered["Machine ID"].astype(str) == selected_machine]
    if machine_rows.empty:
        machine_rows = filtered.head(1)
    row = machine_rows.iloc[-1]

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Temperature", f'{row["Temperature C"]:.1f} °C')
    m2.metric("Vibration", f'{row["Vibration mm/s"]:.2f} mm/s')
    m3.metric("Pressure", f'{row["Pressure bar"]:.2f} bar')
    m4.metric("Operating Hours", f'{row["Operating Hours"]:,.0f}')

    st.markdown(
        '<div class="detail-grid">'
        '<div class="detail-card"><div class="detail-icon">T</div><h4>Temperature</h4><p>Abnormally high or rapidly changing temperature may indicate overload, friction, or cooling problems.</p></div>'
        '<div class="detail-card"><div class="detail-icon">V</div><h4>Vibration</h4><p>Higher vibration can indicate imbalance, misalignment, loose components, or bearing wear.</p></div>'
        '<div class="detail-card"><div class="detail-icon">P</div><h4>Pressure</h4><p>Unexpected pressure changes may suggest blockage, leakage, pump issues, or process instability.</p></div>'
        '</div>',
        unsafe_allow_html=True,
    )

    st.markdown("#### Machine History")
    history = filtered[filtered["Machine ID"] == row["Machine ID"]].sort_values("Timestamp")
    sensor = st.selectbox("Sensor", ["Temperature C", "Vibration mm/s", "Pressure bar", "Operating Hours"])
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=history["Timestamp"],
        y=history[sensor],
        mode="lines+markers",
        name=sensor,
        line=dict(color="#2563eb", width=3, shape="spline", smoothing=0.8),
        marker=dict(size=8, color="#ffffff", line=dict(color="#2563eb", width=2)),
        fill="tozeroy",
        fillcolor="rgba(37,99,235,0.10)",
        hovertemplate="<b>%{x|%d %b %Y %H:%M}</b><br>" + sensor + ": %{y:.2f}<extra></extra>",
    ))
    fig.update_layout(
        height=420,
        title=dict(text=f'{sensor} — {row["Machine ID"]}', x=.03, xanchor="left"),
        showlegend=False,
        margin=dict(l=58, r=24, t=62, b=52),
    )
    st.plotly_chart(style_chart(fig), use_container_width=True)

elif page == "Data Analytics":
    st.markdown('<h2 class="section-title">Data Analytics</h2>', unsafe_allow_html=True)
    st.caption("Explore sensor distributions, machine-type patterns, failure-risk differences, and relationships between operating variables.")

    chart_type = st.selectbox("Machine type filter", ["All"] + sorted(data["Machine Type"].astype(str).unique()))
    filtered = data if chart_type == "All" else data[data["Machine Type"] == chart_type]

    c1, c2 = st.columns(2)
    with c1:
        fig = px.histogram(filtered, x="Temperature C", nbins=35, title="Temperature Distribution", color_discrete_sequence=["#2563eb"])
        fig.update_layout(height=360)
        st.plotly_chart(style_chart(fig), use_container_width=True)
    with c2:
        fig = px.histogram(filtered, x="Vibration mm/s", nbins=35, title="Vibration Distribution", color_discrete_sequence=["#06b6d4"])
        fig.update_layout(height=360)
        st.plotly_chart(style_chart(fig), use_container_width=True)

    c3, c4 = st.columns(2)
    with c3:
        fig = px.box(filtered, x="Machine Type", y="Pressure bar", title="Pressure by Machine Type", color="Machine Type")
        fig.update_layout(height=390, showlegend=False)
        st.plotly_chart(style_chart(fig), use_container_width=True)
    with c4:
        fail_by_type = filtered.groupby(["Machine Type", "Historical Failure"]).size().reset_index(name="Records")
        fig = px.bar(fail_by_type, x="Machine Type", y="Records", color="Historical Failure", barmode="group", title="Failure Risk by Machine Type", color_discrete_map={0:"#38bdf8",1:"#ef4444"})
        fig.update_layout(height=390)
        st.plotly_chart(style_chart(fig), use_container_width=True)

    corr = filtered[["Temperature C", "Vibration mm/s", "Pressure bar", "Operating Hours", "Historical Failure"]].corr()
    fig = px.imshow(corr, text_auto=".2f", aspect="auto", title="Sensor Correlation Heatmap", color_continuous_scale="RdBu_r", zmin=-1, zmax=1)
    fig.update_layout(height=430)
    st.plotly_chart(style_chart(fig), use_container_width=True)

elif page == "AI Prediction":
    st.markdown('<h2 class="section-title">AI Failure Prediction</h2>', unsafe_allow_html=True)
    st.caption("Adjust a machine's operating conditions to estimate a failure-risk category. Use the result for prioritization, not as a guaranteed event prediction.")
    st.markdown(
        '<div class="threshold-row">'
        '<div class="threshold low"><b>Low Risk</b><br>Below 35% estimated probability</div>'
        '<div class="threshold medium"><b>Medium Risk</b><br>35% to below 65%</div>'
        '<div class="threshold high"><b>High Risk</b><br>65% or greater</div>'
        '</div>',
        unsafe_allow_html=True,
    )

    left, right = st.columns([1.2, 1])
    with left:
        st.markdown("#### Record Parameters")
        machine_id = st.text_input("Machine ID", value=str(data.iloc[-1]["Machine ID"]))
        machine_type = st.selectbox("Machine Type", sorted(data["Machine Type"].astype(str).unique()))
        temperature = st.slider("Temperature (°C)", 20.0, 120.0, float(data["Temperature C"].median()), 0.5)
        vibration = st.slider("Vibration (mm/s)", 0.0, 15.0, float(data["Vibration mm/s"].median()), 0.1)
        pressure = st.slider("Pressure (bar)", 0.0, 12.0, float(data["Pressure bar"].median()), 0.1)
        hours = st.number_input("Operating Hours", min_value=0.0, max_value=100000.0, value=float(data["Operating Hours"].median()), step=100.0)
        model_choice = st.selectbox("Prediction model", ["Random Forest", "Decision Tree"])

        input_row = pd.DataFrame([{"Temperature C": temperature, "Vibration mm/s": vibration, "Pressure bar": pressure, "Operating Hours": hours, "Machine Type": machine_type}])
        probability = machine_probability(model_choice, input_row)
        category = risk_category(probability)

    with right:
        st.markdown("#### Estimated Failure Risk")
        st.plotly_chart(style_chart(gauge(probability, category)), use_container_width=True)
        colors = {"Low Risk":"green", "Medium Risk":"orange", "High Risk":"red"}
        st.markdown(f"### :{colors[category]}[{category}]")
        st.caption("Estimated probability, not a guaranteed failure prediction")
        st.info(recommendation(category))
        st.markdown("##### Maintenance Summary")
        st.write(f"**Machine:** {machine_id}")
        st.write(f"**Machine type:** {machine_type}")
        st.write(f"**Recommended action:** {recommendation(category).split('.')[0]}")

elif page == "Model Performance":
    st.markdown('<h2 class="section-title">Model Performance</h2>', unsafe_allow_html=True)
    st.caption("Compare both classifiers and review how accurately they identify the historical failure-risk class.")
    st.markdown(
        '<div class="detail-grid">'
        '<div class="detail-card"><div class="detail-icon">A</div><h4>Accuracy</h4><p>Overall proportion of correct predictions across all records.</p></div>'
        '<div class="detail-card"><div class="detail-icon">P</div><h4>Precision</h4><p>How many records labeled High Risk were actually risk cases.</p></div>'
        '<div class="detail-card"><div class="detail-icon">R</div><h4>Recall</h4><p>How many actual risk cases the model successfully detected.</p></div>'
        '</div>',
        unsafe_allow_html=True,
    )

    comparison_path = REPORT_DIR / "model_comparison.csv"
    if comparison_path.exists():
        comparison = pd.read_csv(comparison_path, index_col=0)
        c1, c2 = st.columns([1.4, 1])
        with c1:
            fig = px.bar(comparison.reset_index().melt(id_vars="index", var_name="Metric", value_name="Score"), x="Metric", y="Score", color="index", barmode="group", title="Model Comparison", text_auto=".3f")
            fig.update_layout(height=400, yaxis_range=[0,1])
            st.plotly_chart(style_chart(fig), use_container_width=True)
        with c2:
            st.markdown("#### Metric Table")
            st.dataframe(comparison.style.format("{:.3f}"), use_container_width=True)

    report_path = REPORT_DIR / "model_report.json"
    if report_path.exists():
        report = json.loads(report_path.read_text(encoding="utf-8"))
        model_name = st.selectbox("Review model", ["Decision Tree", "Random Forest"])
        metrics = report["models"][model_name]

        x1, x2, x3, x4 = st.columns(4)
        x1.metric("Accuracy", f'{metrics["accuracy"]:.3f}')
        x2.metric("Precision", f'{metrics["precision"]:.3f}')
        x3.metric("Recall", f'{metrics["recall"]:.3f}')
        x4.metric("F1-score", f'{metrics["f1"]:.3f}')

        cm = np.array(metrics["confusion_matrix"])
        fig = px.imshow(cm, text_auto=True, aspect="auto", title=f"Confusion Matrix — {model_name}", labels={"x":"Predicted", "y":"Actual"}, color_continuous_scale="Blues")
        fig.update_layout(height=390)
        st.plotly_chart(style_chart(fig), use_container_width=True)

    best = "Random Forest"
    bundle = load_model(best)
    classifier = bundle["pipeline"].named_steps["classifier"]
    preprocessor = bundle["pipeline"].named_steps["preprocessor"]
    names = list(preprocessor.get_feature_names_out())
    importances = classifier.feature_importances_
    importance_df = pd.DataFrame({"Feature": names, "Importance": importances}).sort_values("Importance", ascending=True).tail(15)
    fig = px.bar(importance_df, x="Importance", y="Feature", orientation="h", title="Random Forest Feature Importance")
    fig.update_layout(height=420)
    st.plotly_chart(style_chart(fig), use_container_width=True)
