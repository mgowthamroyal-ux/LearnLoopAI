"""Moving gradient background and glassmorphism theme for Streamlit."""

import streamlit as st
import plotly.io as pio

CSS = """
<style>

html, body {
    background: #1b1347;
}

.stApp {
    color: #fff;
}

.stApp {
    background:
        linear-gradient(rgba(12,6,36,.2), rgba(12,6,36,.2)),
        radial-gradient(circle at 20% 70%, #4aa3ee 0, transparent 32%) 0% 0%/170% 170%,
        radial-gradient(circle at 85% 12%, #e0407f 0, transparent 34%) 100% 0%/170% 170%,
        radial-gradient(circle at 85% 88%, #f29a3d 0, transparent 34%) 100% 100%/170% 170%,
        radial-gradient(circle at 40% 8%, #6a2fb8 0, transparent 30%) 0% 100%/170% 170%,
        radial-gradient(circle at 42% 92%, #ef6a5b 0, transparent 28%) 50% 50%/170% 170%,
        linear-gradient(135deg, #1b1347 0%, #3b1360 45%, #7b2070 100%) !important;

    background-attachment: fixed !important;
    animation: bgm 9s ease-in-out infinite alternate;
}

@keyframes bgm {
    from {
        background-position:
            0 0, 0% 0%, 100% 0%,
            100% 100%, 0% 100%, 50% 50%, 0 0;
    }

    to {
        background-position:
            0 0, 100% 100%, 0% 100%,
            0% 0%, 100% 0%, 0% 50%, 0 0;
    }
}

@media (prefers-reduced-motion: reduce) {
    .stApp {
        animation: none;
    }
}

/* Main container */

[data-testid="stAppViewContainer"],
[data-testid="stMain"],
.main {
    background: transparent !important;
    position: relative;
    z-index: 1;
}

[data-testid="stHeader"] {
    background: transparent !important;
}

/* Typography */

h1, h2, h3, h4, p, label, span, li, div {
    text-shadow: 0 1px 2px rgba(20,5,40,.25);
}

h1, h2, h3 {
    font-weight: 700 !important;
    color: #fff !important;
}

/* Sidebar */

[data-testid="stSidebar"] {
    z-index: 2;

    background: linear-gradient(
        150deg,
        rgba(255,255,255,.26),
        rgba(255,255,255,.08) 55%,
        rgba(255,255,255,.14)
    ) !important;

    backdrop-filter: blur(34px) saturate(180%);
    -webkit-backdrop-filter: blur(34px) saturate(180%);

    border-right: 1px solid rgba(255,255,255,.38);

    box-shadow:
        0 18px 50px rgba(20,5,50,.35),
        inset 0 1px 0 rgba(255,255,255,.55);
}

[data-testid="stSidebar"] > div {
    background: transparent !important;
}

/* Glassmorphism cards */

[data-testid="stMetric"],
[data-testid="stExpander"],
[data-testid="stAlert"],
[data-testid="stForm"] {
    background: rgba(255,255,255,.13);
    border: 1px solid rgba(255,255,255,.3);
    border-radius: 18px;
    padding: 16px 20px;

    backdrop-filter: blur(28px) saturate(150%);
    -webkit-backdrop-filter: blur(28px) saturate(150%);

    box-shadow:
        0 10px 40px rgba(20,5,50,.25),
        inset 0 1px 0 rgba(255,255,255,.3);
}

[data-testid="stMetricValue"] {
    font-weight: 700;
    color: #fff;
}

/* Tables, charts and JSON */

[data-testid="stDataFrame"],
[data-testid="stPlotlyChart"],
[data-testid="stJson"] {
    background: rgba(255,255,255,.1);
    border: 1px solid rgba(255,255,255,.28);
    border-radius: 18px;
    padding: 6px;

    backdrop-filter: blur(28px);
    -webkit-backdrop-filter: blur(28px);

    overflow: hidden;
}

/* Plotly charts */

[data-testid="stPlotlyChart"] .main-svg {
    background: transparent !important;
}

[data-testid="stPlotlyChart"] .main-svg .bg {
    fill: rgba(0,0,0,0) !important;
}

[data-testid="stPlotlyChart"] .gtitle,
[data-testid="stPlotlyChart"] .xtick text,
[data-testid="stPlotlyChart"] .ytick text,
[data-testid="stPlotlyChart"] .g-xtitle text,
[data-testid="stPlotlyChart"] .g-ytitle text {
    fill: #fff !important;
}

/* Navigation tabs */

[data-baseweb="tab-list"] {
    background: rgba(255,255,255,.12);
    border: 1px solid rgba(255,255,255,.3);
    border-radius: 16px;
    padding: 4px;
    backdrop-filter: blur(24px);
    gap: 2px;
}

button[data-baseweb="tab"] {
    border-radius: 12px;
    color: rgba(255,255,255,.85);

    transition:
        transform .22s cubic-bezier(.34,1.56,.64,1),
        background .2s;
}

button[data-baseweb="tab"][aria-selected="true"] {
    background: rgba(255,255,255,.28);
    color: #fff;
}

button[data-baseweb="tab"]:active {
    transform: scale(.94);
}

[data-baseweb="tab-highlight"] {
    background: #fff !important;
}

[data-baseweb="tab-border"] {
    background: transparent !important;
}

/* Buttons */

.stButton > button,
.stDownloadButton > button {
    background: rgba(255,255,255,.92);
    color: #3b1360;
    font-weight: 600;
    border: 0;
    border-radius: 12px;
    padding: .5rem 1.2rem;
    text-shadow: none;

    box-shadow: 0 6px 20px rgba(20,5,50,.25);

    transition:
        transform .22s cubic-bezier(.34,1.56,.64,1);
}

.stButton > button:hover,
.stDownloadButton > button:hover {
    color: #3b1360;
    background: #fff;
}

.stButton > button:active,
.stDownloadButton > button:active {
    transform: scale(.94);
}

.stButton > button p,
.stDownloadButton > button p {
    color: #3b1360;
    text-shadow: none;
}

/* Input fields */

[data-baseweb="input"],
[data-baseweb="base-input"],
[data-baseweb="select"] > div,
textarea {
    background: rgba(255,255,255,.12) !important;
    border-radius: 12px !important;
    border-color: rgba(255,255,255,.35) !important;
    color: #fff !important;
}

input {
    color: #fff !important;
}

/* Sliders */

[data-testid="stSlider"] [role="slider"] {
    background: #fff;
}

/* ========================================= */
/* DROPDOWN TEXT VISIBILITY FIX               */
/* ========================================= */

[data-baseweb="tag"] {
    background-color: #ffffff !important;
    color: #3b1360 !important;
    border-radius: 8px !important;
    text-shadow: none !important;
}

[data-baseweb="tag"] span,
[data-baseweb="tag"] div,
[data-baseweb="tag"] p {
    color: #3b1360 !important;
    font-weight: 600 !important;
    text-shadow: none !important;
}

[data-baseweb="tag"] svg {
    color: #3b1360 !important;
    fill: #3b1360 !important;
}

/* Dropdown menu readability */

[data-baseweb="popover"] [role="listbox"] {
    background: #24183d !important;
}

[data-baseweb="popover"] [role="option"],
[data-baseweb="popover"] [role="option"] span,
[data-baseweb="popover"] [role="option"] div {
    color: #ffffff !important;
    text-shadow: none !important;
}

[data-baseweb="popover"] [role="option"]:hover {
    background: #513578 !important;
}

</style>
"""


def apply():
    pio.templates.default = "plotly_dark"

    pio.templates["plotly_dark"].layout.update(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)"
    )

    st.markdown(CSS, unsafe_allow_html=True)


# END OF THEME.
CSS += """
<style>
.stMultiSelect [data-baseweb="tag"],
[data-testid="stMultiSelect"] [data-baseweb="tag"],
[data-testid="stMultiSelect"] [data-testid="stTag"] {
    background: #513578 !important;
    border: 1px solid #a78bfa !important;
}

.stMultiSelect [data-baseweb="tag"] *,
[data-testid="stMultiSelect"] [data-baseweb="tag"] *,
[data-testid="stMultiSelect"] [data-testid="stTag"] * {
    color: #ffffff !important;
    text-shadow: none !important;
}
</style>
"""
CSS += """
<style>

/* Selected multiselect background */
span.eo2qvtu3,
span.st-emotion-cache-derda0 {
    background-color: #ffffff !important;
    border-radius: 8px !important;
}

/* Selected multiselect text */
span.eo2qvtu4,
span.eo2qvtu3 *,
[data-testid="stMultiSelect"] span[title] {
    color: #3b1360 !important;
    -webkit-text-fill-color: #3b1360 !important;
    font-weight: 600 !important;
    text-shadow: none !important;
}

</style>
"""