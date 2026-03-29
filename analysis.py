#!/usr/bin/env python3
"""
Canada GDP Deep Dive: Resource Dependence & R&D Investment
G7 + South Korea + Australia Comparative Analysis

Data Sources:
  • World Bank Open Data API  — Real GDP/capita (PPP), resource rents, R&D,
                                manufacturing, high-tech exports, patents
  • OECD MSTI 2023           — R&D by sector (Business / Higher Ed / Government)
  • OECD / NVCA 2022         — Venture Capital investment (% GDP)
  • WIPO / GII 2023          — Global Innovation Index rankings

Output: index.html
"""

import os, sys, json, pickle, time, warnings
import requests
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from datetime import datetime

warnings.filterwarnings("ignore")

# ═══════════════════════════════════════════════════════════════════════════════
# CONFIGURATION
# ═══════════════════════════════════════════════════════════════════════════════

COUNTRIES = {
    "CAN": "Canada",
    "USA": "United States",
    "DEU": "Germany",
    "JPN": "Japan",
    "FRA": "France",
    "GBR": "United Kingdom",
    "ITA": "Italy",
    "KOR": "South Korea",
    "AUS": "Australia",
}

G7_ISO  = ["CAN", "USA", "DEU", "JPN", "FRA", "GBR", "ITA"]
FOCAL   = "CAN"
ISO_STR = ";".join(COUNTRIES.keys())

COLORS = {
    "CAN": "#FF4D6D",
    "USA": "#4361EE",
    "DEU": "#F8C536",
    "JPN": "#BC2128",
    "FRA": "#3A86FF",
    "GBR": "#A855F7",
    "ITA": "#06D6A0",
    "KOR": "#00E5FF",
    "AUS": "#FB5607",
    "G7_AVG": "#FFFFFF",
}

SHORT = {
    "CAN": "Canada", "USA": "USA", "DEU": "Germany", "JPN": "Japan",
    "FRA": "France", "GBR": "UK", "ITA": "Italy",
    "KOR": "S. Korea", "AUS": "Australia",
}

WB_BASE    = "https://api.worldbank.org/v2"
DATE_RANGE = "1990:2023"

WB_INDICATORS = {
    "gdp_pc_ppp":      "NY.GDP.PCAP.PP.KD",   # Real GDP/capita PPP (2017 intl $)
    "gdp_pc_growth":   "NY.GDP.PCAP.KD.ZG",   # Real GDP/capita growth %
    "resource_rents":  "NY.GDP.TOTL.RT.ZS",   # Total natural resource rents % GDP
    "oil_rents":       "NY.GDP.PETR.RT.ZS",   # Oil rents % GDP
    "gas_rents":       "NY.GDP.NGAS.RT.ZS",   # Natural gas rents % GDP
    "mineral_rents":   "NY.GDP.MINR.RT.ZS",   # Mineral rents % GDP
    "coal_rents":      "NY.GDP.COAL.RT.ZS",   # Coal rents % GDP
    "forest_rents":    "NY.GDP.FRST.RT.ZS",   # Forest rents % GDP
    "rd_pct_gdp":      "GB.XPD.RSDV.GD.ZS",  # R&D expenditure % GDP
    "hitech_exports":  "TX.VAL.TECH.MF.ZS",   # High-tech exports % manufactured
    "manufacturing":   "NV.IND.MANF.ZS",      # Manufacturing value added % GDP
    "patents":         "IP.PAT.RESD",          # Patent applications, residents
    "population":      "SP.POP.TOTL",          # Population
}

# ── Dark Theme Constants ─────────────────────────────────────────────────────
BG        = "#0D1117"
BG_CARD   = "#161B22"
BG_CARD2  = "#1C2128"
BORDER    = "#30363D"
GRID      = "#21262D"
TEXT      = "#E6EDF3"
SUBTEXT   = "#8B949E"

# ═══════════════════════════════════════════════════════════════════════════════
# CURATED DATA
# ═══════════════════════════════════════════════════════════════════════════════

# OECD MSTI 2023 — R&D by performing sector (% of GDP, ~2021)
CURATED_RD_SECTORS = {
    "CAN": {"business": 0.90, "higher_ed": 0.58, "government": 0.20},
    "USA": {"business": 2.61, "higher_ed": 0.36, "government": 0.49},
    "DEU": {"business": 2.19, "higher_ed": 0.58, "government": 0.37},
    "JPN": {"business": 2.37, "higher_ed": 0.45, "government": 0.26},
    "FRA": {"business": 1.44, "higher_ed": 0.49, "government": 0.29},
    "GBR": {"business": 1.22, "higher_ed": 0.38, "government": 0.14},
    "ITA": {"business": 0.84, "higher_ed": 0.46, "government": 0.21},
    "KOR": {"business": 3.22, "higher_ed": 0.52, "government": 0.31},
    "AUS": {"business": 0.79, "higher_ed": 0.44, "government": 0.16},
}

# Venture capital investment, % of GDP (OECD 2022)
CURATED_VC = {
    "USA": 1.02, "KOR": 0.68, "GBR": 0.33, "FRA": 0.25,
    "DEU": 0.22, "CAN": 0.17, "AUS": 0.14, "JPN": 0.07, "ITA": 0.04,
}

# Global Innovation Index 2023 rankings (out of 132)
CURATED_GII = {
    "USA": 3, "GBR": 4, "DEU": 8, "KOR": 10, "JPN": 13,
    "CAN": 15, "FRA": 17, "AUS": 24, "ITA": 29,
}

# Statistics Canada Table 17-10-0040-01 / IRCC Temporary Residents in Force
# Year-end estimates (thousands). Categories:
#   study  — valid study permits (international students)
#   work   — all work permit holders (LMIA-based TFW + IMP streams)
#   other  — refugee claimants, IEC, TRP, and residual temporary status
# Sources: StatsCan non-permanent resident population estimates;
#          IRCC Open Data — permits in force by category, Dec 31 each year.
CURATED_TEMP_RESIDENTS = {
    2000: {"study":  75, "work":  95, "other":  65},
    2001: {"study":  85, "work": 100, "other":  68},
    2002: {"study":  95, "work": 105, "other":  70},
    2003: {"study": 105, "work": 108, "other":  72},
    2004: {"study": 115, "work": 112, "other":  75},
    2005: {"study": 125, "work": 118, "other":  80},
    2006: {"study": 138, "work": 148, "other":  85},
    2007: {"study": 158, "work": 185, "other":  92},
    2008: {"study": 175, "work": 245, "other": 100},
    2009: {"study": 183, "work": 218, "other":  98},
    2010: {"study": 193, "work": 225, "other": 102},
    2011: {"study": 210, "work": 248, "other": 108},
    2012: {"study": 235, "work": 272, "other": 115},
    2013: {"study": 262, "work": 295, "other": 122},
    2014: {"study": 295, "work": 265, "other": 128},
    2015: {"study": 335, "work": 243, "other": 132},
    2016: {"study": 375, "work": 248, "other": 138},
    2017: {"study": 420, "work": 265, "other": 150},
    2018: {"study": 490, "work": 295, "other": 165},
    2019: {"study": 560, "work": 340, "other": 195},
    2020: {"study": 520, "work": 295, "other": 172},
    2021: {"study": 580, "work": 345, "other": 198},
    2022: {"study": 745, "work": 545, "other": 270},
    2023: {"study":1040, "work":1200, "other": 560},
}

# ═══════════════════════════════════════════════════════════════════════════════
# WORLD BANK DATA FETCHING
# ═══════════════════════════════════════════════════════════════════════════════

def _fetch_wb(indicator_code: str, retries: int = 3) -> pd.DataFrame:
    """Fetch one World Bank indicator for all countries, full date range.
    Returns DataFrame: index=year(int), columns=iso3, values=float or NaN."""
    url = f"{WB_BASE}/country/{ISO_STR}/indicator/{indicator_code}"
    params = {"format": "json", "date": DATE_RANGE, "per_page": 10000}

    for attempt in range(retries):
        try:
            r = requests.get(url, params=params, timeout=30)
            r.raise_for_status()
            payload = r.json()
            if len(payload) < 2 or not payload[1]:
                return pd.DataFrame()
            records = []
            for item in payload[1]:
                records.append({
                    "iso3":  item.get("countryiso3code", ""),
                    "year":  int(item["date"]),
                    "value": item["value"],
                })
            df = pd.DataFrame(records)
            df = df[df["iso3"].isin(COUNTRIES.keys())]
            df = df.pivot(index="year", columns="iso3", values="value")
            df = df.sort_index().astype(float)
            return df
        except Exception as e:
            if attempt < retries - 1:
                time.sleep(0.5 * (2 ** attempt))
            else:
                print(f"  [warn] Failed to fetch {indicator_code}: {e}")
                return pd.DataFrame()


def fetch_all(cache_path: str = "wb_cache.pkl", force: bool = False) -> dict:
    if not force and os.path.exists(cache_path):
        print("Loading cached World Bank data…")
        with open(cache_path, "rb") as f:
            return pickle.load(f)

    print("Fetching World Bank data (this takes ~30s)…")
    data = {}
    n = len(WB_INDICATORS)
    for i, (key, code) in enumerate(WB_INDICATORS.items(), 1):
        print(f"  [{i}/{n}] {key}")
        data[key] = _fetch_wb(code)
        time.sleep(0.3)

    with open(cache_path, "wb") as f:
        pickle.dump(data, f)
    print("  ✓ Cached to wb_cache.pkl")
    return data


# ═══════════════════════════════════════════════════════════════════════════════
# DERIVED METRICS
# ═══════════════════════════════════════════════════════════════════════════════

def g7_avg(df: pd.DataFrame, min_obs: int = 4) -> pd.Series:
    """Unweighted G7 mean per year. NaN if fewer than min_obs countries have data."""
    cols = [c for c in G7_ISO if c in df.columns]
    sub  = df[cols]
    avg  = sub.mean(axis=1)
    avg[sub.notna().sum(axis=1) < min_obs] = np.nan
    avg.name = "G7_AVG"
    return avg


def recent_val(df: pd.DataFrame, max_lag: int = 4) -> pd.Series:
    """Most recent non-null value per country within max_lag years of 2023."""
    result = {}
    for col in df.columns:
        series = df[col].dropna()
        series = series[series.index >= 2023 - max_lag]
        if not series.empty:
            result[col] = series.iloc[-1]
    return pd.Series(result)


def cum_growth(df: pd.DataFrame, start: int, end: int) -> pd.Series:
    """Cumulative % growth between two years (nearest available)."""
    def nearest(yr):
        for lag in range(4):
            if yr - lag in df.index:
                return df.loc[yr - lag]
        return pd.Series(np.nan, index=df.columns)
    s, e = nearest(start), nearest(end)
    return ((e - s) / s * 100).rename(f"{start}–{end}")


def patents_per_million(data: dict) -> pd.DataFrame:
    pat = data["patents"].copy()
    pop = data["population"].copy()
    common_years = pat.index.intersection(pop.index)
    return (pat.loc[common_years] / pop.loc[common_years] * 1e6)


# ═══════════════════════════════════════════════════════════════════════════════
# PLOTLY DARK THEME HELPERS
# ═══════════════════════════════════════════════════════════════════════════════

BASE_LAYOUT = dict(
    paper_bgcolor=BG_CARD,
    plot_bgcolor=BG,
    font=dict(family="'Inter', Arial, sans-serif", color=TEXT, size=13),
    title_font=dict(size=17, color=TEXT),
    xaxis=dict(gridcolor=GRID, zerolinecolor=GRID, linecolor=BORDER,
               tickfont=dict(color=SUBTEXT)),
    yaxis=dict(gridcolor=GRID, zerolinecolor=GRID, linecolor=BORDER,
               tickfont=dict(color=SUBTEXT)),
    legend=dict(bgcolor="rgba(22,27,34,0.85)", bordercolor=BORDER,
                borderwidth=1, font=dict(color=TEXT, size=12)),
    hoverlabel=dict(bgcolor=BG_CARD2, bordercolor=BORDER,
                    font=dict(color=TEXT, size=13)),
    margin=dict(t=70, b=50, l=65, r=30),
)


def bl(**overrides):
    """Return base layout dict with overrides applied."""
    d = dict(BASE_LAYOUT)
    d.update(overrides)
    return d


def hex_rgba(hex_color: str, alpha: float) -> str:
    """Convert '#RRGGBB' to 'rgba(r,g,b,alpha)'."""
    h = hex_color.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return f"rgba({r},{g},{b},{alpha})"


def to_html(fig: go.Figure) -> str:
    return fig.to_html(
        full_html=False, include_plotlyjs=False,
        config={"displaylogo": False, "responsive": True,
                "modeBarButtonsToRemove": ["lasso2d", "select2d"]},
    )


def line_style(iso: str) -> dict:
    return dict(color=COLORS.get(iso, "#888"),
                width=3.5 if iso == FOCAL else 1.5)


def bar_opacity(iso: str) -> float:
    return 1.0 if iso == FOCAL else 0.62


# ═══════════════════════════════════════════════════════════════════════════════
# CHAPTER 1 — THE GDP GAP
# ═══════════════════════════════════════════════════════════════════════════════

def chart_gdp_timeseries(data: dict) -> str:
    df  = data["gdp_pc_ppp"].dropna(how="all")
    avg = g7_avg(df)
    fig = go.Figure()

    # G7 average first (so it renders behind country lines)
    fig.add_trace(go.Scatter(
        x=avg.index, y=avg.values, name="G7 Avg", mode="lines",
        line=dict(color="rgba(255,255,255,0.35)", width=2, dash="dot"),
        hovertemplate="G7 Avg<br>%{x}: $%{y:,.0f}<extra></extra>",
    ))

    # All countries
    for iso in COUNTRIES:
        if iso not in df.columns:
            continue
        s = df[iso].dropna()
        is_focal = iso == FOCAL
        fig.add_trace(go.Scatter(
            x=s.index, y=s.values, name=SHORT[iso], mode="lines",
            line=line_style(iso),
            opacity=1.0 if is_focal else 0.7,
            hovertemplate=f"<b>{COUNTRIES[iso]}</b><br>%{{x}}: $%{{y:,.0f}}<extra></extra>",
        ))

    fig.update_layout(**bl(
        title="<b>Real GDP per Capita (PPP)</b> — Constant 2017 International USD",
        height=500,
        xaxis=dict(**BASE_LAYOUT["xaxis"], title="Year"),
        yaxis=dict(**BASE_LAYOUT["yaxis"], title="GDP per Capita (USD PPP)", tickformat="$,.0f"),
    ))
    return to_html(fig)


def chart_canada_vs_us(data: dict) -> str:
    df  = data["gdp_pc_ppp"]
    if "CAN" not in df.columns or "USA" not in df.columns:
        return "<p>Data unavailable</p>"
    ratio = (df["CAN"] / df["USA"] * 100).dropna()
    fig   = go.Figure()

    # Fill below 100%
    fig.add_trace(go.Scatter(
        x=list(ratio.index) + list(ratio.index[::-1]),
        y=list(ratio.values) + [100] * len(ratio),
        fill="toself", fillcolor="rgba(255,77,109,0.10)",
        line=dict(width=0), showlegend=False, hoverinfo="skip",
    ))
    # Parity line
    fig.add_hline(y=100, line_dash="dot", line_color="rgba(255,255,255,0.3)",
                  annotation_text="US Parity (100%)",
                  annotation_font=dict(color=SUBTEXT))
    # Ratio line
    fig.add_trace(go.Scatter(
        x=ratio.index, y=ratio.values, name="Canada / US", mode="lines",
        line=dict(color=COLORS["CAN"], width=3),
        hovertemplate="<b>Canada as % of US GDP/capita</b><br>%{x}: %{y:.1f}%<extra></extra>",
    ))

    fig.update_layout(**bl(
        title="<b>Canada's Real GDP per Capita as % of United States</b>",
        height=420,
        xaxis=dict(**BASE_LAYOUT["xaxis"], title="Year"),
        yaxis=dict(**BASE_LAYOUT["yaxis"], title="% of US Level", ticksuffix="%"),
        showlegend=False,
    ))
    return to_html(fig)


def chart_gdp_bar_recent(data: dict) -> str:
    snap = recent_val(data["gdp_pc_ppp"]).sort_values(ascending=True)
    fig  = go.Figure()
    for iso, val in snap.items():
        fig.add_trace(go.Bar(
            x=[val], y=[SHORT[iso]], orientation="h",
            marker=dict(color=COLORS.get(iso, "#888"), opacity=bar_opacity(iso)),
            showlegend=False,
            hovertemplate=f"<b>{COUNTRIES[iso]}</b><br>${val:,.0f}<extra></extra>",
        ))
        fig.add_annotation(x=val, y=SHORT[iso], text=f"${val:,.0f}",
                           showarrow=False, xanchor="left", xshift=8,
                           font=dict(color=TEXT, size=12))
    fig.update_layout(**bl(
        title="<b>Real GDP per Capita (PPP)</b> — Most Recent Year",
        height=420,
        xaxis=dict(**BASE_LAYOUT["xaxis"], title="USD (PPP, 2017 intl $)", tickformat="$,.0f"),
        yaxis=dict(**BASE_LAYOUT["yaxis"], categoryorder="total ascending"),
    ))
    return to_html(fig)


def chart_cumulative_growth(data: dict) -> str:
    df = data["gdp_pc_ppp"]
    periods = [(2000, 2010), (2010, 2019), (2019, 2023)]
    period_colors = ["#4CC9F0", "#7B2FBE", "#FF9F1C"]

    fig = go.Figure()
    for (s, e), color in zip(periods, period_colors):
        growth = cum_growth(df, s, e).dropna()
        xs = [SHORT[iso] for iso in growth.index if iso in SHORT]
        ys = [growth[iso] for iso in growth.index if iso in SHORT]
        fig.add_trace(go.Bar(
            x=xs, y=ys, name=f"{s}–{e}",
            marker_color=color,
            hovertemplate=f"<b>%{{x}}</b> ({s}–{e})<br>Cumulative growth: %{{y:.1f}}%<extra></extra>",
        ))

    fig.update_layout(**bl(
        title="<b>Cumulative Real GDP per Capita Growth</b> by Period",
        height=440, barmode="group",
        yaxis=dict(**BASE_LAYOUT["yaxis"], title="Cumulative Growth (%)", ticksuffix="%"),
    ))
    return to_html(fig)


# ═══════════════════════════════════════════════════════════════════════════════
# CHAPTER 2 — THE RESOURCE STORY
# ═══════════════════════════════════════════════════════════════════════════════

def chart_resource_timeseries(data: dict) -> str:
    df  = data["resource_rents"].dropna(how="all")
    avg = g7_avg(df)
    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=avg.index, y=avg.values, name="G7 Avg", mode="lines",
        line=dict(color="rgba(255,255,255,0.35)", width=2, dash="dot"),
        hovertemplate="G7 Avg<br>%{x}: %{y:.2f}%<extra></extra>",
    ))
    for iso in COUNTRIES:
        if iso not in df.columns:
            continue
        s = df[iso].dropna()
        fig.add_trace(go.Scatter(
            x=s.index, y=s.values, name=SHORT[iso], mode="lines",
            line=line_style(iso), opacity=1.0 if iso == FOCAL else 0.65,
            hovertemplate=f"<b>{COUNTRIES[iso]}</b><br>%{{x}}: %{{y:.2f}}% of GDP<extra></extra>",
        ))

    fig.update_layout(**bl(
        title="<b>Total Natural Resource Rents</b> — % of GDP",
        height=500,
        xaxis=dict(**BASE_LAYOUT["xaxis"], title="Year"),
        yaxis=dict(**BASE_LAYOUT["yaxis"], title="Resource Rents (% of GDP)", ticksuffix="%"),
    ))
    return to_html(fig)


def chart_canada_resource_breakdown(data: dict) -> str:
    rent_keys  = ["oil_rents", "gas_rents", "mineral_rents", "coal_rents", "forest_rents"]
    rent_labels = ["Oil", "Natural Gas", "Minerals", "Coal", "Forest"]
    rent_colors = ["#FF4D6D", "#FF9F1C", "#F8C536", "#8D99AE", "#06D6A0"]

    fig = go.Figure()
    for key, label, color in zip(rent_keys, rent_labels, rent_colors):
        df = data[key]
        if "CAN" not in df.columns:
            continue
        s = df["CAN"].dropna()
        # forward/back fill small gaps for stacked area
        s = s.reindex(range(int(s.index.min()), 2024)).interpolate(limit=2)
        fig.add_trace(go.Scatter(
            x=s.index, y=s.values, name=label, mode="lines",
            stackgroup="one", line=dict(color=color, width=0),
            fillcolor=hex_rgba(color, 0.75),
            hovertemplate=f"<b>{label}</b><br>%{{x}}: %{{y:.2f}}% of GDP<extra></extra>",
        ))

    fig.update_layout(**bl(
        title="<b>Canada: Natural Resource Rent Breakdown</b> — % of GDP (Stacked)",
        height=440,
        xaxis=dict(**BASE_LAYOUT["xaxis"], title="Year"),
        yaxis=dict(**BASE_LAYOUT["yaxis"], title="Resource Rents (% of GDP)", ticksuffix="%"),
    ))
    return to_html(fig)


def chart_resource_bar(data: dict) -> str:
    snap = recent_val(data["resource_rents"]).sort_values(ascending=False)
    fig  = go.Figure()
    for iso, val in snap.items():
        fig.add_trace(go.Bar(
            x=[SHORT.get(iso, iso)], y=[val],
            marker=dict(color=COLORS.get(iso, "#888"), opacity=bar_opacity(iso)),
            showlegend=False,
            hovertemplate=f"<b>{COUNTRIES.get(iso, iso)}</b><br>Resource rents: %{{y:.2f}}% of GDP<extra></extra>",
        ))
    fig.update_layout(**bl(
        title="<b>Total Natural Resource Rents</b> — Most Recent Year (% of GDP)",
        height=400,
        yaxis=dict(**BASE_LAYOUT["yaxis"], title="% of GDP", ticksuffix="%"),
    ))
    return to_html(fig)


def chart_resource_vs_manufacturing(data: dict) -> str:
    rents = recent_val(data["resource_rents"])
    manuf = recent_val(data["manufacturing"])
    common = rents.index.intersection(manuf.index)
    fig = go.Figure()
    for iso in common:
        fig.add_trace(go.Scatter(
            x=[rents[iso]], y=[manuf[iso]], mode="markers+text",
            marker=dict(size=14, color=COLORS.get(iso, "#888"),
                        line=dict(color="white", width=1.5) if iso in [FOCAL, "KOR", "DEU"] else dict(width=0)),
            text=[SHORT.get(iso, iso)], textposition="top center",
            textfont=dict(color=TEXT, size=11),
            name=COUNTRIES.get(iso, iso),
            hovertemplate=(f"<b>{COUNTRIES.get(iso,iso)}</b><br>"
                           f"Resource rents: %{{x:.2f}}% GDP<br>"
                           f"Manufacturing: %{{y:.2f}}% GDP<extra></extra>"),
        ))
    fig.update_layout(**bl(
        title="<b>Resource Rents vs Manufacturing Value Added</b> — % of GDP",
        height=460, showlegend=False,
        xaxis=dict(**BASE_LAYOUT["xaxis"], title="Natural Resource Rents (% of GDP)", ticksuffix="%"),
        yaxis=dict(**BASE_LAYOUT["yaxis"], title="Manufacturing Value Added (% of GDP)", ticksuffix="%"),
    ))
    return to_html(fig)


# ═══════════════════════════════════════════════════════════════════════════════
# CHAPTER 3 — THE INNOVATION DEFICIT
# ═══════════════════════════════════════════════════════════════════════════════

def chart_rd_timeseries(data: dict) -> str:
    df  = data["rd_pct_gdp"].dropna(how="all")
    avg = g7_avg(df)
    fig = go.Figure()

    # OECD 2.5% target
    fig.add_hline(y=2.5, line_dash="dot", line_color="rgba(255,255,255,0.25)",
                  annotation_text="OECD 2.5% target",
                  annotation_font=dict(color=SUBTEXT, size=11))

    fig.add_trace(go.Scatter(
        x=avg.index, y=avg.values, name="G7 Avg", mode="lines",
        line=dict(color="rgba(255,255,255,0.35)", width=2, dash="dot"),
        hovertemplate="G7 Avg<br>%{x}: %{y:.2f}%<extra></extra>",
    ))
    for iso in COUNTRIES:
        if iso not in df.columns:
            continue
        s = df[iso].dropna()
        fig.add_trace(go.Scatter(
            x=s.index, y=s.values, name=SHORT[iso], mode="lines",
            line=line_style(iso), opacity=1.0 if iso == FOCAL else 0.7,
            hovertemplate=f"<b>{COUNTRIES[iso]}</b><br>%{{x}}: %{{y:.2f}}% of GDP<extra></extra>",
        ))

    fig.update_layout(**bl(
        title="<b>R&D Expenditure</b> — % of GDP (1996–2023)",
        height=500,
        xaxis=dict(**BASE_LAYOUT["xaxis"], title="Year", range=[1995, 2024]),
        yaxis=dict(**BASE_LAYOUT["yaxis"], title="R&D Expenditure (% of GDP)", ticksuffix="%"),
    ))
    return to_html(fig)


def chart_rd_bar(data: dict) -> str:
    snap = recent_val(data["rd_pct_gdp"]).sort_values(ascending=True)
    fig  = go.Figure()
    for iso, val in snap.items():
        fig.add_trace(go.Bar(
            x=[val], y=[SHORT.get(iso, iso)], orientation="h",
            marker=dict(color=COLORS.get(iso, "#888"), opacity=bar_opacity(iso)),
            showlegend=False,
            hovertemplate=f"<b>{COUNTRIES.get(iso,iso)}</b><br>R&D: %{{x:.2f}}% of GDP<extra></extra>",
        ))
        fig.add_annotation(x=val, y=SHORT.get(iso, iso), text=f"{val:.2f}%",
                           showarrow=False, xanchor="left", xshift=6,
                           font=dict(color=TEXT, size=12))
    fig.add_vline(x=2.5, line_dash="dot", line_color="rgba(255,255,255,0.3)",
                  annotation_text="OECD 2.5% target",
                  annotation_position="top right",
                  annotation_font=dict(color=SUBTEXT, size=11))
    fig.update_layout(**bl(
        title="<b>R&D Expenditure</b> — Most Recent Year (% of GDP)",
        height=420,
        xaxis=dict(**BASE_LAYOUT["xaxis"], title="% of GDP", ticksuffix="%"),
        yaxis=dict(**BASE_LAYOUT["yaxis"], categoryorder="total ascending"),
    ))
    return to_html(fig)


def chart_rd_by_sector() -> str:
    isos    = sorted(CURATED_RD_SECTORS, key=lambda x: sum(CURATED_RD_SECTORS[x].values()), reverse=True)
    labels  = [SHORT.get(i, i) for i in isos]
    sectors = ["business", "higher_ed", "government"]
    sec_labels  = ["Business (BERD)", "Higher Education", "Government"]
    sec_colors  = ["#4361EE", "#F8C536", "#06D6A0"]

    fig = go.Figure()
    for sec, lbl, color in zip(sectors, sec_labels, sec_colors):
        vals = [CURATED_RD_SECTORS[iso][sec] for iso in isos]
        fig.add_trace(go.Bar(
            y=labels, x=vals, orientation="h", name=lbl,
            marker_color=color,
            hovertemplate=f"<b>{lbl}</b>: %{{x:.2f}}% of GDP<extra></extra>",
        ))
    fig.add_vline(x=2.5, line_dash="dot", line_color="rgba(255,255,255,0.3)",
                  annotation_text="OECD 2.5% target",
                  annotation_position="top right",
                  annotation_font=dict(color=SUBTEXT, size=11))
    fig.update_layout(**bl(
        title="<b>R&D by Performing Sector</b> — % of GDP (OECD MSTI, ~2021)",
        height=440, barmode="stack",
        xaxis=dict(**BASE_LAYOUT["xaxis"], title="% of GDP", ticksuffix="%"),
        yaxis=dict(**BASE_LAYOUT["yaxis"], autorange="reversed"),
        legend=dict(**BASE_LAYOUT["legend"], traceorder="normal"),
    ))
    return to_html(fig)


def chart_hitech_exports(data: dict) -> str:
    snap = recent_val(data["hitech_exports"]).sort_values(ascending=True)
    fig  = go.Figure()
    for iso, val in snap.items():
        fig.add_trace(go.Bar(
            x=[val], y=[SHORT.get(iso, iso)], orientation="h",
            marker=dict(color=COLORS.get(iso, "#888"), opacity=bar_opacity(iso)),
            showlegend=False,
            hovertemplate=f"<b>{COUNTRIES.get(iso,iso)}</b><br>Hi-tech exports: %{{x:.1f}}% of manufactured<extra></extra>",
        ))
        fig.add_annotation(x=val, y=SHORT.get(iso, iso), text=f"{val:.1f}%",
                           showarrow=False, xanchor="left", xshift=6,
                           font=dict(color=TEXT, size=12))
    fig.update_layout(**bl(
        title="<b>High-Technology Exports</b> — % of Manufactured Exports",
        height=420,
        xaxis=dict(**BASE_LAYOUT["xaxis"], title="% of Manufactured Exports", ticksuffix="%"),
        yaxis=dict(**BASE_LAYOUT["yaxis"], categoryorder="total ascending"),
    ))
    return to_html(fig)


def chart_patents_per_million(data: dict) -> str:
    ppm  = patents_per_million(data)
    snap = recent_val(ppm).sort_values(ascending=True)
    snap = snap[snap.index.isin(COUNTRIES.keys())]
    fig  = go.Figure()
    for iso, val in snap.items():
        fig.add_trace(go.Bar(
            x=[val], y=[SHORT.get(iso, iso)], orientation="h",
            marker=dict(color=COLORS.get(iso, "#888"), opacity=bar_opacity(iso)),
            showlegend=False,
            hovertemplate=f"<b>{COUNTRIES.get(iso,iso)}</b><br>Patents: %{{x:,.0f}} per million<extra></extra>",
        ))
    fig.update_layout(**bl(
        title="<b>Resident Patent Applications</b> — Per Million Population",
        height=420,
        xaxis=dict(**BASE_LAYOUT["xaxis"], title="Patents per Million Population"),
        yaxis=dict(**BASE_LAYOUT["yaxis"], categoryorder="total ascending"),
    ))
    return to_html(fig)


def chart_venture_capital() -> str:
    vc_sorted = dict(sorted(CURATED_VC.items(), key=lambda x: x[1]))
    fig = go.Figure()
    for iso, val in vc_sorted.items():
        fig.add_trace(go.Bar(
            x=[val], y=[SHORT.get(iso, iso)], orientation="h",
            marker=dict(color=COLORS.get(iso, "#888"), opacity=bar_opacity(iso)),
            showlegend=False,
            hovertemplate=f"<b>{COUNTRIES.get(iso,iso)}</b><br>VC investment: %{{x:.2f}}% of GDP<extra></extra>",
        ))
        fig.add_annotation(x=val, y=SHORT.get(iso, iso), text=f"{val:.2f}%",
                           showarrow=False, xanchor="left", xshift=6,
                           font=dict(color=TEXT, size=12))
    fig.update_layout(**bl(
        title="<b>Venture Capital Investment</b> — % of GDP (OECD, 2022)",
        height=420,
        xaxis=dict(**BASE_LAYOUT["xaxis"], title="% of GDP", ticksuffix="%"),
        yaxis=dict(**BASE_LAYOUT["yaxis"], categoryorder="total ascending"),
    ))
    return to_html(fig)


# ═══════════════════════════════════════════════════════════════════════════════
# CHAPTER 4 — THE CONNECTION
# ═══════════════════════════════════════════════════════════════════════════════

def chart_resource_vs_rd(data: dict) -> str:
    rents = recent_val(data["resource_rents"])
    rd    = recent_val(data["rd_pct_gdp"])
    gdp   = recent_val(data["gdp_pc_ppp"])
    common = rents.index.intersection(rd.index).intersection(gdp.index)

    gdp_vals = gdp[common]
    gdp_min, gdp_max = gdp_vals.min(), gdp_vals.max()

    def bubble_px(v):
        """Normalise GDP per capita → marker diameter 18–55 px."""
        return 18 + (v - gdp_min) / (gdp_max - gdp_min) * 37

    fig = go.Figure()

    # "Resource Trap" quadrant shading
    fig.add_shape(type="rect", x0=2, x1=18, y0=0, y1=2,
                  fillcolor="rgba(255,77,109,0.06)", line_width=0)
    fig.add_annotation(x=10, y=1, text="Resource-Dependent<br>Low R&D Zone",
                       showarrow=False, font=dict(color="#FF4D6D", size=11))

    for iso in common:
        is_focal = iso == FOCAL
        fig.add_trace(go.Scatter(
            x=[rents[iso]], y=[rd[iso]],
            mode="markers+text",
            marker=dict(size=bubble_px(gdp[iso]), color=COLORS.get(iso, "#888"),
                        line=dict(color="white", width=2) if is_focal else dict(width=0)),
            text=[SHORT.get(iso, iso)], textposition="top center",
            textfont=dict(color=TEXT, size=11),
            name=COUNTRIES.get(iso, iso),
            hovertemplate=(f"<b>{COUNTRIES.get(iso,iso)}</b><br>"
                           f"Resource rents: %{{x:.2f}}% GDP<br>"
                           f"R&D: %{{y:.2f}}% GDP<br>"
                           f"GDP/capita: ${gdp[iso]:,.0f}<extra></extra>"),
        ))

    fig.update_layout(**bl(
        title="<b>Resource Rents vs R&D Investment</b> — Bubble = GDP per Capita",
        height=500, showlegend=False,
        xaxis=dict(**BASE_LAYOUT["xaxis"], title="Natural Resource Rents (% of GDP)", ticksuffix="%"),
        yaxis=dict(**BASE_LAYOUT["yaxis"], title="R&D Expenditure (% of GDP)", ticksuffix="%"),
    ))
    return to_html(fig)


def chart_rd_vs_gdp(data: dict) -> str:
    rd  = recent_val(data["rd_pct_gdp"])
    gdp = recent_val(data["gdp_pc_ppp"])
    common = rd.index.intersection(gdp.index)
    rd_c, gdp_c = rd[common], gdp[common]

    # Trend line
    m, b = np.polyfit(rd_c.values, gdp_c.values, 1)
    x_line = np.linspace(rd_c.min() * 0.9, rd_c.max() * 1.05, 100)

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=x_line, y=m * x_line + b, mode="lines",
        line=dict(color="rgba(255,255,255,0.2)", width=2, dash="dot"),
        name="Trend", hoverinfo="skip",
    ))
    for iso in common:
        fig.add_trace(go.Scatter(
            x=[rd[iso]], y=[gdp[iso]], mode="markers+text",
            marker=dict(size=14, color=COLORS.get(iso, "#888"),
                        line=dict(color="white", width=2) if iso in [FOCAL, "KOR"] else dict(width=0)),
            text=[SHORT.get(iso, iso)], textposition="top center",
            textfont=dict(color=TEXT, size=11),
            name=COUNTRIES.get(iso, iso),
            hovertemplate=(f"<b>{COUNTRIES.get(iso,iso)}</b><br>"
                           f"R&D: %{{x:.2f}}% GDP<br>"
                           f"GDP/capita: $%{{y:,.0f}}<extra></extra>"),
        ))
    fig.update_layout(**bl(
        title="<b>R&D Investment vs Real GDP per Capita</b> — The Innovation-Prosperity Link",
        height=480, showlegend=False,
        xaxis=dict(**BASE_LAYOUT["xaxis"], title="R&D Expenditure (% of GDP)", ticksuffix="%"),
        yaxis=dict(**BASE_LAYOUT["yaxis"], title="Real GDP per Capita PPP (USD)", tickformat="$,.0f"),
    ))
    return to_html(fig)


def chart_canada_manuf_vs_resources(data: dict) -> str:
    """Dual-axis: Canada manufacturing (left) vs resource rents (right)."""
    manuf = data["manufacturing"]["CAN"].dropna() if "CAN" in data["manufacturing"].columns else pd.Series()
    rents = data["resource_rents"]["CAN"].dropna() if "CAN" in data["resource_rents"].columns else pd.Series()

    fig = make_subplots(specs=[[{"secondary_y": True}]])

    fig.add_trace(go.Scatter(
        x=manuf.index, y=manuf.values, name="Manufacturing % GDP",
        mode="lines", line=dict(color="#4CC9F0", width=3),
        hovertemplate="<b>Manufacturing</b><br>%{x}: %{y:.1f}%<extra></extra>",
    ), secondary_y=False)

    fig.add_trace(go.Scatter(
        x=rents.index, y=rents.values, name="Resource Rents % GDP",
        mode="lines", line=dict(color=COLORS["CAN"], width=3),
        hovertemplate="<b>Resource Rents</b><br>%{x}: %{y:.2f}%<extra></extra>",
    ), secondary_y=True)

    fig.update_layout(**{k: v for k, v in bl(
        title="<b>Canada: Manufacturing Decline vs Resource Rents Rise</b>",
        height=460,
    ).items() if k not in ["xaxis", "yaxis"]})

    fig.update_xaxes(gridcolor=GRID, linecolor=BORDER, tickfont=dict(color=SUBTEXT), title_text="Year")
    fig.update_yaxes(gridcolor=GRID, linecolor=BORDER, tickfont=dict(color=SUBTEXT),
                     title_text="Manufacturing Value Added (% of GDP)", ticksuffix="%", secondary_y=False)
    fig.update_yaxes(gridcolor=GRID, linecolor=BORDER, tickfont=dict(color=SUBTEXT),
                     title_text="Natural Resource Rents (% of GDP)", ticksuffix="%", secondary_y=True,
                     showgrid=False)
    fig.update_layout(paper_bgcolor=BG_CARD, plot_bgcolor=BG,
                      font=dict(color=TEXT), legend=dict(**BASE_LAYOUT["legend"]),
                      hoverlabel=dict(**BASE_LAYOUT["hoverlabel"]),
                      margin=dict(t=70, b=50, l=65, r=65))
    return to_html(fig)


# ═══════════════════════════════════════════════════════════════════════════════
# CHAPTER 5 — SCORECARD
# ═══════════════════════════════════════════════════════════════════════════════

def chart_radar(data: dict) -> str:
    """Normalized radar: Canada, USA, Germany, South Korea."""
    focus_isos = ["CAN", "USA", "DEU", "KOR"]

    # Collect raw values for each metric
    metrics_raw = {
        "GDP per\nCapita":       recent_val(data["gdp_pc_ppp"]),
        "R&D\nSpending %":       recent_val(data["rd_pct_gdp"]),
        "Resource\nIndependence": (10 - recent_val(data["resource_rents"])).clip(lower=0),  # inverted
        "Hi-Tech\nExports %":    recent_val(data["hitech_exports"]),
        "Manufacturing\n% GDP":  recent_val(data["manufacturing"]),
        "VC\nInvestment %":      pd.Series(CURATED_VC),
    }

    axes = list(metrics_raw.keys())

    def normalize(series, isos):
        vals = {iso: series.get(iso, np.nan) for iso in isos}
        clean = {k: v for k, v in vals.items() if not np.isnan(v)}
        if not clean:
            return {iso: 50 for iso in isos}
        mn, mx = min(clean.values()), max(clean.values())
        if mx == mn:
            return {iso: 50 for iso in isos}
        return {iso: (v - mn) / (mx - mn) * 100 for iso, v in vals.items() if not np.isnan(v)}

    # Distinct dash patterns as a second visual channel beyond colour
    RADAR_STYLE = {
        "CAN": dict(width=3, dash="solid"),
        "USA": dict(width=3, dash="dot"),
        "DEU": dict(width=3, dash="dash"),
        "KOR": dict(width=3, dash="dashdot"),
    }

    fig = go.Figure()
    for iso in focus_isos:
        scores = []
        for ax, series in metrics_raw.items():
            norms = normalize(series, focus_isos)
            scores.append(norms.get(iso, 50))
        r_vals = scores + [scores[0]]
        t_vals = axes   + [axes[0]]
        fig.add_trace(go.Scatterpolar(
            r=r_vals, theta=t_vals, name=COUNTRIES[iso],
            line=dict(color=COLORS[iso], **RADAR_STYLE[iso]),
            fill="toself", fillcolor=hex_rgba(COLORS[iso], 0.13),
            hovertemplate=f"<b>{COUNTRIES[iso]}</b><br>%{{theta}}: %{{r:.0f}}/100<extra></extra>",
        ))

    fig.update_layout(
        **{k: v for k, v in bl(
            title="<b>Innovation & GDP Scorecard</b> — Canada · USA · Germany · South Korea<br>"
                  "<sup>100 = best among these 4 countries on each axis</sup>",
            height=530,
        ).items() if k not in ["xaxis", "yaxis"]},
        polar=dict(
            bgcolor=BG,
            radialaxis=dict(visible=True, range=[0, 100], gridcolor=GRID,
                            linecolor=BORDER, tickfont=dict(color=SUBTEXT, size=10)),
            angularaxis=dict(gridcolor=GRID, linecolor=BORDER,
                             tickfont=dict(color=TEXT, size=12)),
        ),
    )
    return to_html(fig)


def build_summary_table(data: dict) -> str:
    gdp   = recent_val(data["gdp_pc_ppp"])
    rd    = recent_val(data["rd_pct_gdp"])
    rents = recent_val(data["resource_rents"])
    hitech= recent_val(data["hitech_exports"])
    growth_10yr = cum_growth(data["gdp_pc_ppp"], 2013, 2023)

    rows = ""
    for iso in ["KOR", "DEU", "JPN", "USA", "FRA", "GBR", "AUS", "CAN", "ITA"]:
        name  = COUNTRIES.get(iso, iso)
        cls   = ' style="background:rgba(255,77,109,0.08);font-weight:600"' if iso == FOCAL else ""
        gii   = CURATED_GII.get(iso, "—")
        vc    = f"{CURATED_VC.get(iso, 0):.2f}%"
        cells = (
            f"<td{cls}>{name}</td>"
            f"<td>${gdp.get(iso, float('nan')):,.0f}</td>"
            f"<td>{growth_10yr.get(iso, float('nan')):.1f}%</td>"
            f"<td>{rd.get(iso, float('nan')):.2f}%</td>"
            f"<td>{rents.get(iso, float('nan')):.2f}%</td>"
            f"<td>{hitech.get(iso, float('nan')):.1f}%</td>"
            f"<td>#{gii}</td>"
            f"<td>{vc}</td>"
        )
        rows += f"<tr>{cells}</tr>\n"

    headers = ["Country","GDP/Capita (PPP)","10-yr Growth","R&D % GDP",
               "Resource Rents %","Hi-Tech Exports %","GII Rank (2023)","VC % GDP"]
    thead = "<tr>" + "".join(f"<th>{h}</th>" for h in headers) + "</tr>"

    return f"""
    <div class="table-responsive">
      <table class="summary-table">
        <thead>{thead}</thead>
        <tbody>{rows}</tbody>
      </table>
    </div>"""


# ═══════════════════════════════════════════════════════════════════════════════
# CHAPTER 6 — THE TEMPORARY RESIDENT EFFECT
# ═══════════════════════════════════════════════════════════════════════════════

def _temp_totals() -> dict:
    """Return {year: total_thousands} for all years in CURATED_TEMP_RESIDENTS."""
    return {y: sum(v.values()) for y, v in CURATED_TEMP_RESIDENTS.items()}


def chart_temp_residents_stacked() -> str:
    """Stacked area: temp residents by category (thousands), 2000–2023."""
    years  = sorted(CURATED_TEMP_RESIDENTS.keys())
    cats   = ["study", "work", "other"]
    labels = ["International Students (Study Permits)",
              "Work Permit Holders (TFW + IMP)",
              "Other Temporary Status (IEC, Refugees, TRP)"]
    colors = ["#4CC9F0", "#FF9F1C", "#A855F7"]

    fig = go.Figure()
    for cat, label, color in zip(cats, labels, colors):
        vals = [CURATED_TEMP_RESIDENTS[y][cat] for y in years]
        fig.add_trace(go.Scatter(
            x=years, y=vals, name=label, mode="lines",
            stackgroup="one", line=dict(color=color, width=0),
            fillcolor=hex_rgba(color, 0.72),
            hovertemplate=f"<b>{label}</b><br>%{{x}}: %{{y:,}}K<extra></extra>",
        ))

    fig.add_annotation(
        x=2023, y=2800, text="<b>2,800K</b><br>(~7% of pop.)",
        showarrow=True, arrowhead=2, arrowcolor=TEXT,
        font=dict(color=TEXT, size=11), ax=-70, ay=-30,
    )

    fig.update_layout(**bl(
        title="<b>Canada: Temporary Residents by Category</b> — Year-End Count (thousands)",
        height=480,
        xaxis=dict(**BASE_LAYOUT["xaxis"], title="Year"),
        yaxis=dict(**BASE_LAYOUT["yaxis"], title="Temporary Residents (thousands)"),
    ))
    return to_html(fig)


def chart_temp_pct_of_population(data: dict) -> str:
    """Line chart: temp residents as % of Canada's total population, 2000–2023."""
    pop = data["population"]
    if "CAN" not in pop.columns:
        return "<p>Data unavailable</p>"

    years, pcts = [], []
    for y in sorted(CURATED_TEMP_RESIDENTS.keys()):
        if y in pop.index and not np.isnan(pop.loc[y, "CAN"]):
            tr = sum(CURATED_TEMP_RESIDENTS[y].values()) * 1_000
            years.append(y)
            pcts.append(tr / pop.loc[y, "CAN"] * 100)

    fig = go.Figure()
    fig.add_hrect(y0=1.5, y1=3.0, fillcolor="rgba(255,255,255,0.04)", line_width=0,
                  annotation_text="Typical OECD range (1.5–3%)",
                  annotation_position="top left",
                  annotation_font=dict(color=SUBTEXT, size=11))
    fig.add_trace(go.Scatter(
        x=years, y=pcts, name="Canada", mode="lines",
        line=dict(color=COLORS["CAN"], width=3),
        hovertemplate="<b>Temp residents as % of population</b><br>%{x}: %{y:.1f}%<extra></extra>",
    ))
    fig.update_layout(**bl(
        title="<b>Temporary Residents as % of Canada's Population</b> — 2000–2023",
        height=420,
        xaxis=dict(**BASE_LAYOUT["xaxis"], title="Year"),
        yaxis=dict(**BASE_LAYOUT["yaxis"], title="% of Total Population", ticksuffix="%"),
        showlegend=False,
    ))
    return to_html(fig)


def chart_denominator_effect(data: dict) -> str:
    """Grouped bar: reported vs. population-adjusted GDP per capita, 2015–2023."""
    gdp_pc = data["gdp_pc_ppp"]
    pop    = data["population"]
    if "CAN" not in gdp_pc.columns or "CAN" not in pop.columns:
        return "<p>Data unavailable</p>"

    snap_years = [2015, 2017, 2019, 2021, 2022, 2023]
    reported, adjusted = [], []

    for y in snap_years:
        gdp_yr = gdp_pc.index[gdp_pc.index <= y].max() if any(gdp_pc.index <= y) else None
        pop_yr = pop.index[pop.index <= y].max()       if any(pop.index <= y)    else None
        if gdp_yr is None or np.isnan(gdp_pc.loc[gdp_yr, "CAN"]):
            reported.append(np.nan); adjusted.append(np.nan); continue

        gdp_cap   = gdp_pc.loc[gdp_yr, "CAN"]
        pop_total = pop.loc[pop_yr, "CAN"] if pop_yr is not None and not np.isnan(pop.loc[pop_yr, "CAN"]) else np.nan
        reported.append(gdp_cap)

        if np.isnan(pop_total) or y not in CURATED_TEMP_RESIDENTS:
            adjusted.append(np.nan); continue

        total_gdp = gdp_cap * pop_total
        tr_count  = sum(CURATED_TEMP_RESIDENTS[y].values()) * 1_000
        adj_pop   = pop_total - tr_count
        adjusted.append(total_gdp / adj_pop if adj_pop > 0 else np.nan)

    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=snap_years, y=reported, name="Reported GDP/capita (PPP)",
        marker_color=COLORS["CAN"],
        hovertemplate="<b>Reported</b><br>%{x}: $%{y:,.0f}<extra></extra>",
    ))
    fig.add_trace(go.Bar(
        x=snap_years, y=adjusted, name="Adjusted (excl. temp residents from denominator)",
        marker_color="#4CC9F0",
        hovertemplate="<b>Adjusted</b><br>%{x}: $%{y:,.0f}<extra></extra>",
    ))
    fig.update_layout(**bl(
        title="<b>GDP per Capita: Reported vs. Population-Adjusted</b><br>"
              "<sup>Adjusted figure removes temporary residents from the population denominator</sup>",
        height=460, barmode="group",
        xaxis=dict(**BASE_LAYOUT["xaxis"], title="Year",
                   tickmode="array", tickvals=snap_years),
        yaxis=dict(**BASE_LAYOUT["yaxis"], title="Real GDP per Capita (USD PPP)",
                   tickformat="$,.0f"),
    ))
    return to_html(fig)


def chart_temp_vs_gdppc_ratio(data: dict) -> str:
    """Dual-axis: Canada GDP/capita as % of US (left) vs temp residents % of pop (right)."""
    gdp_pc = data["gdp_pc_ppp"]
    pop    = data["population"]
    if "CAN" not in gdp_pc.columns or "USA" not in gdp_pc.columns or "CAN" not in pop.columns:
        return "<p>Data unavailable</p>"

    years, ratio_vals, temp_pcts = [], [], []
    for y in sorted(CURATED_TEMP_RESIDENTS.keys()):
        if y not in gdp_pc.index:
            continue
        c = gdp_pc.loc[y, "CAN"]
        u = gdp_pc.loc[y, "USA"]
        if np.isnan(c) or np.isnan(u):
            continue
        years.append(y)
        ratio_vals.append(c / u * 100)
        if y in pop.index and not np.isnan(pop.loc[y, "CAN"]):
            tr = sum(CURATED_TEMP_RESIDENTS[y].values()) * 1_000
            temp_pcts.append(tr / pop.loc[y, "CAN"] * 100)
        else:
            temp_pcts.append(np.nan)

    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Scatter(
        x=years, y=ratio_vals, name="Canada GDP/capita as % of US",
        mode="lines", line=dict(color=COLORS["CAN"], width=3),
        hovertemplate="<b>Canada / US GDP ratio</b><br>%{x}: %{y:.1f}%<extra></extra>",
    ), secondary_y=False)
    fig.add_trace(go.Scatter(
        x=years, y=temp_pcts, name="Temp Residents as % of Pop.",
        mode="lines", line=dict(color="#4CC9F0", width=3, dash="dash"),
        hovertemplate="<b>Temp residents % of pop.</b><br>%{x}: %{y:.1f}%<extra></extra>",
    ), secondary_y=True)

    fig.update_layout(**{k: v for k, v in bl(
        title="<b>Canada's Relative GDP per Capita vs Temporary Resident Share</b>",
        height=460,
    ).items() if k not in ["xaxis", "yaxis"]})
    fig.update_xaxes(gridcolor=GRID, linecolor=BORDER, tickfont=dict(color=SUBTEXT),
                     title_text="Year")
    fig.update_yaxes(gridcolor=GRID, linecolor=BORDER, tickfont=dict(color=SUBTEXT),
                     title_text="Canada GDP/capita as % of US", ticksuffix="%",
                     secondary_y=False)
    fig.update_yaxes(gridcolor=GRID, linecolor=BORDER, tickfont=dict(color=SUBTEXT),
                     title_text="Temp Residents as % of Population", ticksuffix="%",
                     secondary_y=True, showgrid=False)
    fig.update_layout(
        paper_bgcolor=BG_CARD, plot_bgcolor=BG,
        font=dict(color=TEXT), legend=dict(**BASE_LAYOUT["legend"]),
        hoverlabel=dict(**BASE_LAYOUT["hoverlabel"]),
        margin=dict(t=70, b=50, l=65, r=65),
    )
    return to_html(fig)


# ═══════════════════════════════════════════════════════════════════════════════
# HERO STAT CARDS
# ═══════════════════════════════════════════════════════════════════════════════

def hero_card(iso: str, data: dict, label: str = "") -> str:
    name   = COUNTRIES.get(iso, iso)
    color  = COLORS.get(iso, "#888")
    gdp    = recent_val(data["gdp_pc_ppp"]).get(iso)
    rd     = recent_val(data["rd_pct_gdp"]).get(iso)
    rents  = recent_val(data["resource_rents"]).get(iso)
    gii    = CURATED_GII.get(iso, "—")
    vc     = CURATED_VC.get(iso)

    def fmt(v, prefix="", suffix="", decimals=1):
        return f"{prefix}{v:,.{decimals}f}{suffix}" if v is not None and not (isinstance(v, float) and np.isnan(v)) else "N/A"

    return f"""
    <div class="stat-card" style="border-top:3px solid {color}">
      <div class="stat-card-title" style="color:{color}">{name}</div>
      {f'<div class="stat-subtitle">{label}</div>' if label else ''}
      <div class="stat-row"><span>GDP/Capita (PPP)</span><span>{fmt(gdp, "$", "", 0)}</span></div>
      <div class="stat-row"><span>R&D Spending</span><span>{fmt(rd, "", "% GDP")}</span></div>
      <div class="stat-row"><span>Resource Rents</span><span>{fmt(rents, "", "% GDP")}</span></div>
      <div class="stat-row"><span>GII Rank (2023)</span><span>#{gii}</span></div>
      <div class="stat-row"><span>VC Investment</span><span>{fmt(vc, "", "% GDP", 2)}</span></div>
    </div>"""


# ═══════════════════════════════════════════════════════════════════════════════
# HTML ASSEMBLY
# ═══════════════════════════════════════════════════════════════════════════════

NAV_ITEMS = [
    ("overview",           "Overview"),
    ("ch1-gdp-timeseries", "GDP per Capita Trend"),
    ("ch1-canada-vs-us",   "Canada vs US"),
    ("ch1-gdp-bar",        "GDP Snapshot"),
    ("ch1-growth",         "Cumulative Growth"),
    ("ch2-resource-ts",    "Resource Rents Trend"),
    ("ch2-breakdown",      "Canada Rent Breakdown"),
    ("ch2-resource-bar",   "Resource Rents Snapshot"),
    ("ch2-scatter",        "Resources vs Manufacturing"),
    ("ch3-rd-ts",          "R&D Trend"),
    ("ch3-rd-bar",         "R&D Snapshot"),
    ("ch3-rd-sector",      "R&D by Sector"),
    ("ch3-hitech",         "Hi-Tech Exports"),
    ("ch3-patents",        "Patent Activity"),
    ("ch3-vc",             "Venture Capital"),
    ("ch4-resource-rd",    "Resources vs R&D"),
    ("ch4-rd-gdp",         "R&D vs GDP"),
    ("ch4-manuf",          "Manufacturing Squeeze"),
    ("ch5-radar",          "Scorecard Radar"),
    ("ch5-table",          "Summary Table"),
    ("ch6-temp-stacked",   "Temp Residents by Category"),
    ("ch6-temp-pct",       "Temp Residents % of Population"),
    ("ch6-denominator",    "GDP/Capita Denominator Effect"),
    ("ch6-temp-vs-gdp",    "Temp Residents vs GDP Ratio"),
    ("methodology",        "Methodology"),
]

CSS = f"""
*, *::before, *::after {{ box-sizing: border-box; margin: 0; padding: 0; }}
:root {{
  --bg:      {BG}; --card:    {BG_CARD}; --card2: {BG_CARD2};
  --border:  {BORDER}; --grid: {GRID};
  --text:    {TEXT}; --sub:   {SUBTEXT};
  --canada:  {COLORS["CAN"]}; --font: 'Inter', -apple-system, sans-serif;
}}
html {{ scroll-behavior: smooth; }}
body {{ background: var(--bg); color: var(--text); font-family: var(--font);
       font-size: 15px; line-height: 1.65; display: flex; }}

/* ── Sidebar ─────────────────────────────── */
#sidebar {{
  width: 220px; min-width: 220px; background: var(--card);
  border-right: 1px solid var(--border); height: 100vh;
  position: sticky; top: 0; overflow-y: auto; padding: 20px 0;
  scrollbar-width: thin; scrollbar-color: var(--border) transparent;
}}
.sidebar-label {{ font-size: 10px; font-weight: 700; letter-spacing: .12em;
  text-transform: uppercase; color: var(--sub); padding: 0 18px 10px; }}
#sidebar a {{ display: block; padding: 6px 18px; color: var(--sub); text-decoration: none;
  font-size: 12.5px; border-left: 2px solid transparent; transition: all .15s; }}
#sidebar a:hover {{ color: var(--text); background: rgba(255,255,255,.04);
  border-left-color: var(--canada); }}
#sidebar a.active {{ color: var(--canada); border-left-color: var(--canada);
  background: rgba(255,77,109,.06); font-weight: 500; }}

/* ── Main ────────────────────────────────── */
#main {{ flex:1; overflow-y: auto; height: 100vh; }}

/* ── Hero ────────────────────────────────── */
.hero {{
  background: linear-gradient(135deg, {BG} 0%, {BG_CARD} 60%, {BG} 100%);
  border-bottom: 1px solid var(--border); padding: 56px 48px 44px;
  position: relative; overflow: hidden;
}}
.hero::before {{ content:''; position:absolute; inset:0;
  background: radial-gradient(ellipse 700px 350px at 75% 50%, rgba(255,77,109,.05) 0%, transparent 70%),
              radial-gradient(ellipse 500px 300px at 15% 80%, rgba(67,97,238,.04) 0%, transparent 70%);
  pointer-events: none; }}
.hero-eyebrow {{ font-size:11px; font-weight:700; letter-spacing:.14em;
  text-transform:uppercase; color:var(--canada); margin-bottom:12px; }}
.hero h1 {{ font-size:40px; font-weight:700; line-height:1.18;
  letter-spacing:-.4px; margin-bottom:14px; }}
.hero h1 span {{ background: linear-gradient(90deg, var(--canada), #FF9F1C);
  -webkit-background-clip:text; -webkit-text-fill-color:transparent; background-clip:text; }}
.hero-sub {{ font-size:16px; color:var(--sub); max-width:680px; margin-bottom:38px; line-height:1.7; }}
.stat-cards {{ display:flex; gap:18px; flex-wrap:wrap; }}
.stat-card {{ background:var(--card2); border:1px solid var(--border);
  border-radius:10px; padding:18px 22px; min-width:195px; flex:1; }}
.stat-card-title {{ font-size:12px; font-weight:700; letter-spacing:.06em;
  text-transform:uppercase; margin-bottom:14px; }}
.stat-subtitle {{ font-size:11px; color:var(--sub); margin-top:-10px; margin-bottom:12px; }}
.stat-row {{ display:flex; justify-content:space-between; align-items:center;
  padding:5px 0; border-bottom:1px solid rgba(48,54,61,.5);
  font-size:13px; font-variant-numeric:tabular-nums; }}
.stat-row:last-child {{ border-bottom:none; }}
.stat-row span:first-child {{ color:var(--sub); }}
.stat-row span:last-child {{ font-weight:600; }}

/* ── Content ─────────────────────────────── */
.content {{ padding: 0 48px 80px; max-width: 1300px; }}
.chapter-label {{ font-size:10px; font-weight:700; letter-spacing:.14em;
  text-transform:uppercase; color:var(--canada); margin-top:56px; margin-bottom:6px; }}
.section-title {{ font-size:23px; font-weight:700; letter-spacing:-.3px; margin-bottom:8px; }}
.section-desc {{ font-size:14px; color:var(--sub); max-width:820px;
  margin-bottom:18px; line-height:1.75; }}
.source-badge {{ font-size:11px; font-weight:500; color:var(--sub);
  background:var(--card2); border:1px solid var(--border);
  border-radius:20px; padding:3px 10px; margin-left:12px; white-space:nowrap; }}
.chart-card {{ background:var(--card); border:1px solid var(--border);
  border-radius:12px; padding:8px; margin-bottom:18px; overflow:hidden; }}
.divider {{ height:1px; background:var(--border); margin:8px 0 0; }}

/* ── Table ───────────────────────────────── */
.table-responsive {{ background:var(--card); border:1px solid var(--border);
  border-radius:12px; overflow-x:auto; }}
.summary-table {{ width:100%; border-collapse:collapse; font-size:13px; }}
.summary-table th {{ background:var(--card2); color:var(--sub); font-size:11px;
  font-weight:600; letter-spacing:.08em; text-transform:uppercase;
  padding:12px 14px; text-align:left; border-bottom:1px solid var(--border); }}
.summary-table td {{ padding:10px 14px; border-bottom:1px solid rgba(48,54,61,.4);
  font-variant-numeric:tabular-nums; }}
.summary-table tr:hover td {{ background:rgba(255,255,255,.02); }}

/* ── Methodology ─────────────────────────── */
.method-box {{ background:var(--card); border:1px solid var(--border);
  border-radius:12px; padding:28px 32px; }}
.method-box h3 {{ font-size:15px; font-weight:600; margin-bottom:8px; }}
.method-box p, .method-box li {{ font-size:13px; color:var(--sub); line-height:1.8; }}
.method-box ul {{ padding-left:18px; margin-top:6px; }}
.source-grid {{ display:grid; grid-template-columns:repeat(auto-fill,minmax(270px,1fr));
  gap:14px; margin-top:14px; }}
.source-item {{ background:var(--card2); border:1px solid var(--border);
  border-radius:8px; padding:14px 16px; }}
.source-item .sn {{ font-weight:600; font-size:13px; margin-bottom:4px; }}
.source-item .sd {{ font-size:12px; color:var(--sub); }}

/* ── Footer ──────────────────────────────── */
.footer {{ border-top:1px solid var(--border); margin-top:64px;
  padding:22px 48px; color:var(--sub); font-size:12px;
  display:flex; justify-content:space-between; flex-wrap:wrap; gap:8px; }}

::-webkit-scrollbar {{ width:6px; height:6px; }}
::-webkit-scrollbar-track {{ background:transparent; }}
::-webkit-scrollbar-thumb {{ background:var(--border); border-radius:3px; }}

/* ── Mobile / collapsible nav ───────────────────────────────── */
#nav-toggle {{
  display: none;
  position: fixed;
  top: 14px; left: 14px;
  z-index: 1001;
  background: var(--card2);
  border: 1px solid var(--border);
  border-radius: 8px;
  padding: 8px 13px;
  color: var(--text);
  font-size: 18px;
  line-height: 1;
  cursor: pointer;
  transition: background .15s;
}}
#nav-toggle:hover {{ background: var(--border); }}

#sidebar-overlay {{
  display: none;
  position: fixed;
  inset: 0;
  background: rgba(0,0,0,0.55);
  z-index: 999;
  backdrop-filter: blur(2px);
}}
#sidebar-overlay.open {{ display: block; }}

@media (max-width: 768px) {{
  body {{ display: block; }}

  #nav-toggle {{ display: block; }}

  #sidebar {{
    position: fixed;
    top: 0; left: -240px;
    height: 100vh;
    z-index: 1000;
    width: 220px;
    transition: left .25s ease;
    box-shadow: none;
  }}
  #sidebar.open {{
    left: 0;
    box-shadow: 4px 0 24px rgba(0,0,0,0.6);
  }}

  #main {{
    height: auto;
    overflow-y: unset;
  }}

  .hero {{
    padding: 64px 20px 32px;
  }}
  .stat-cards {{ flex-direction: column; }}

  .content {{ padding: 0 16px 60px; }}

  .section-title {{ font-size: 18px; }}
  .chart-card {{ padding: 4px; }}

  .source-grid {{ grid-template-columns: 1fr; }}
  .footer {{ padding: 20px; flex-direction: column; gap: 4px; }}
}}
"""

def section(anchor: str, chapter: str, title: str, source: str,
            desc: str, chart_html: str) -> str:
    return f"""
<div class="chapter-label" id="{anchor}">{chapter}</div>
<div class="section-title">{title}<span class="source-badge">{source}</span></div>
<p class="section-desc">{desc}</p>
<div class="chart-card">{chart_html}</div>
<div class="divider"></div>
"""


def build_report(data: dict, charts: dict) -> str:
    nav_links = "\n".join(
        f'<a href="#{a}">{lbl}</a>' for a, lbl in NAV_ITEMS
    )
    cards = (
        hero_card("CAN", data, "Primary Focus") +
        hero_card("KOR", data, "High R&D contrast") +
        hero_card("USA", data, "G7 benchmark")
    )
    yr = datetime.now().year

    body = f"""
{section("ch1-gdp-timeseries", "Chapter 1 · The GDP Gap",
    "Real GDP per Capita (PPP) — Long-Run Trend", "World Bank NY.GDP.PCAP.PP.KD",
    "Real GDP per capita adjusted for purchasing power parity reveals how actual living "
    "standards compare across economies. Canada has historically trailed the US and several "
    "peer nations, and the gap has widened since the mid-2000s oil sands boom.",
    charts["gdp_ts"])}

{section("ch1-canada-vs-us", "Chapter 1 · The GDP Gap",
    "Canada's Real GDP per Capita as % of United States", "World Bank",
    "Canada's GDP per capita stood at roughly 85–90% of US levels through the 1990s. "
    "That ratio has since declined toward 70–75%, a multi-decade structural drift "
    "that goes well beyond normal business cycle variation.",
    charts["canada_vs_us"])}

{section("ch1-gdp-bar", "Chapter 1 · The GDP Gap",
    "Real GDP per Capita Snapshot — Most Recent Year", "World Bank",
    "Among G7 nations plus South Korea and Australia, Canada ranks in the middle tier. "
    "South Korea, despite starting far behind in 1990, has closed much of the gap through "
    "deliberate industrial and innovation policy.",
    charts["gdp_bar"])}

{section("ch1-growth", "Chapter 1 · The GDP Gap",
    "Cumulative Real GDP per Capita Growth by Period", "World Bank",
    "Breaking growth into three periods exposes the pattern: Canada outperformed in the "
    "2000s (resource boom), stagnated in 2010–2019 (commodity bust), and has recovered "
    "only modestly since 2019. South Korea and Germany show more balanced, sustained growth.",
    charts["cum_growth"])}

{section("ch2-resource-ts", "Chapter 2 · The Resource Story",
    "Total Natural Resource Rents — % of GDP (Trend)", "World Bank NY.GDP.TOTL.RT.ZS",
    "Resource rents measure the surplus value of natural resource extraction above the cost "
    "of production. Canada's rents spike dramatically during commodity booms, dwarfing "
    "every other G7 nation and tracking closely with periods of currency appreciation "
    "that squeeze other export sectors — the classic Dutch Disease dynamic.",
    charts["resource_ts"])}

{section("ch2-breakdown", "Chapter 2 · The Resource Story",
    "Canada's Natural Resource Rent Breakdown — Oil, Gas, Minerals, Coal, Forest", "World Bank",
    "Oil and natural gas dominate Canada's resource economy. The 2000s oil sands expansion "
    "created a concentrated dependence on hydrocarbon prices that left the broader economy "
    "vulnerable and crowded out investment in diversified, knowledge-intensive industries.",
    charts["resource_breakdown"])}

{section("ch2-resource-bar", "Chapter 2 · The Resource Story",
    "Total Resource Rents — Most Recent Year (% of GDP)", "World Bank",
    "Canada and Australia stand out as the only G7-adjacent high-income economies with "
    "structurally elevated resource rents. Every other comparison country sits near zero, "
    "including South Korea, which has achieved high prosperity with virtually no natural "
    "resource base.",
    charts["resource_bar"])}

{section("ch2-scatter", "Chapter 2 · The Resource Story",
    "Resource Rents vs Manufacturing Value Added", "World Bank",
    "There is a clear negative relationship between resource dependence and manufacturing "
    "share of GDP. Countries with high resource rents tend to have smaller manufacturing "
    "sectors — consistent with Dutch Disease theory, where resource booms appreciate the "
    "exchange rate and make other traded goods less competitive.",
    charts["resource_vs_manuf"])}

{section("ch3-rd-ts", "Chapter 3 · The Innovation Deficit",
    "R&D Expenditure — % of GDP (Trend)", "World Bank GB.XPD.RSDV.GD.ZS",
    "Canada's R&D spending has been on a long downward trend since peaking at ~2.1% of "
    "GDP in the early 2000s. It now sits below 1.7%, well under the OECD's informal "
    "2.5% benchmark for innovation-driven economies. South Korea has moved in the "
    "opposite direction, exceeding 4.5% of GDP.",
    charts["rd_ts"])}

{section("ch3-rd-bar", "Chapter 3 · The Innovation Deficit",
    "R&D Expenditure — Most Recent Year (% of GDP)", "World Bank",
    "Canada ranks near the bottom of its peer group on R&D intensity. Only Italy spends "
    "less among G7 nations. South Korea invests nearly three times more relative to GDP, "
    "and even Australia — another resource-dependent economy — has been increasing its "
    "research base in recent years.",
    charts["rd_bar"])}

{section("ch3-rd-sector", "Chapter 3 · The Innovation Deficit",
    "R&D by Performing Sector — Business, Higher Education, Government", "OECD MSTI 2023",
    "The most telling breakdown is business-performed R&D (BERD). Canada's private sector "
    "invests just 0.90% of GDP in R&D — the second-lowest in the group. This is the "
    "critical gap: business R&D drives commercialization, patents, and productivity. "
    "South Korea's BERD of 3.22% dwarfs every G7 nation.",
    charts["rd_sector"])}

{section("ch3-hitech", "Chapter 3 · The Innovation Deficit",
    "High-Technology Exports — % of Manufactured Exports", "World Bank TX.VAL.TECH.MF.ZS",
    "High-tech exports are a direct output measure of innovation capacity. Canada's "
    "manufacturing export mix is heavily oriented toward lower-tech goods. France, the UK, "
    "and South Korea all have significantly higher shares, reflecting deeper industrial "
    "technology bases.",
    charts["hitech"])}

{section("ch3-patents", "Chapter 3 · The Innovation Deficit",
    "Resident Patent Applications per Million Population", "World Bank IP.PAT.RESD",
    "Patent filings per capita capture domestic inventive activity. Japan and South Korea "
    "lead by a wide margin, reflecting their deep corporate R&D cultures. Canada's rate "
    "is one of the lowest in the peer group, consistent with its low business R&D spending.",
    charts["patents"])}

{section("ch3-vc", "Chapter 3 · The Innovation Deficit",
    "Venture Capital Investment — % of GDP", "OECD 2022",
    "Venture capital is the fuel of the innovation economy — it translates research into "
    "scalable companies. The US dominates, with South Korea catching up rapidly. "
    "Canada's VC ecosystem, while growing, remains thin relative to GDP, limiting "
    "the commercialization of academic research.",
    charts["vc"])}

{section("ch4-resource-rd", "Chapter 4 · The Connection",
    "Resource Rents vs R&D Investment — The Trade-Off", "World Bank (multi-source)",
    "Plotting resource rents against R&D spending reveals a striking pattern: "
    "the most resource-dependent countries cluster in the lower-left 'resource trap' zone — "
    "high commodity dependence, low innovation investment. Canada and Australia are the "
    "most prominent examples among high-income peers. South Korea occupies the opposite "
    "corner: near-zero resource rents, maximum R&D intensity.",
    charts["resource_vs_rd"])}

{section("ch4-rd-gdp", "Chapter 4 · The Connection",
    "R&D Investment vs Real GDP per Capita — The Innovation-Prosperity Link", "World Bank",
    "The positive relationship between R&D spending and GDP per capita is visible even in "
    "this small cross-section of peers. Canada sits below the trend line — it earns less "
    "GDP per capita than its R&D level would predict, partly because resource rents inflate "
    "measured income while suppressing long-run productivity growth.",
    charts["rd_vs_gdp"])}

{section("ch4-manuf", "Chapter 4 · The Connection",
    "Canada: Manufacturing Decline vs Resource Rents Rise", "World Bank",
    "This dual-axis chart shows the inverse relationship between Canada's manufacturing "
    "sector and its resource dependence. As resource rents surged in the 2000s, "
    "manufacturing shrank as a share of GDP — exactly what Dutch Disease predicts. "
    "The 2015 commodity bust partially reversed this, but manufacturing never recovered "
    "its earlier weight.",
    charts["manuf_vs_resources"])}

<div class="chapter-label" id="ch5-radar">Chapter 5 · Scorecard</div>
<div class="section-title">Innovation &amp; Prosperity Radar<span class="source-badge">Multi-source</span></div>
<p class="section-desc">A normalized radar comparing Canada, USA, Germany, and South Korea across six
dimensions. Each axis is scored 0–100 relative to these four countries, where 100 = best performer.
The contrast between Canada and South Korea — two countries at similar development stages 30 years ago —
is the sharpest illustration of how policy choices compound over time.</p>
<div class="chart-card">{charts["radar"]}</div>
<div class="divider"></div>

<div class="chapter-label" id="ch5-table">Chapter 5 · Scorecard</div>
<div class="section-title">Full Comparison Table<span class="source-badge">Multi-source</span></div>
<p class="section-desc">Key metrics for all nine countries, sorted by R&D intensity. Canada appears in the
lower half on every innovation measure while ranking mid-tier on GDP per capita — a profile consistent
with resource-driven rather than innovation-driven growth.</p>
{charts["table"]}

{section("ch6-temp-stacked", "Chapter 6 · The Temporary Resident Effect",
    "Canada: Temporary Residents by Category — 2000–2023", "Statistics Canada / IRCC",
    "Canada's temporary resident population has grown from roughly 235,000 in 2000 to an "
    "estimated 2.8 million by year-end 2023 — equivalent to approximately 7% of the total "
    "population. This is roughly double to triple the OECD norm of 1.5–3%. The acceleration "
    "is concentrated in two streams: international study permits and work permits under the "
    "Temporary Foreign Worker (TFW) and International Mobility Programs (IMP).",
    charts["temp_stacked"])}

{section("ch6-temp-pct", "Chapter 6 · The Temporary Resident Effect",
    "Temporary Residents as % of Canada's Total Population — 2000–2023", "Statistics Canada / IRCC",
    "Measured as a share of total population, Canada's temporary resident share was within "
    "the OECD norm through the early 2010s. Post-2015, and especially post-2021, the share "
    "diverged sharply from peers. Most OECD countries maintain temporary resident shares of "
    "1.5–3%; Canada reached approximately 7% by late 2023 — an outlier by a wide margin.",
    charts["temp_pct"])}

{section("ch6-denominator", "Chapter 6 · The Temporary Resident Effect",
    "GDP per Capita: Reported vs. Population-Adjusted — 2015–2023",
    "World Bank / Statistics Canada / IRCC",
    "Real GDP per capita is total GDP divided by total population. When a large share of "
    "the population consists of lower-earning temporary residents — who are included in "
    "Statistics Canada's population estimates — the per-capita figure is mechanically "
    "depressed. This chart shows the reported GDP per capita alongside an adjusted figure "
    "that removes temporary residents from the population denominator. The gap widened "
    "substantially from 2021 onward, reaching roughly 5–8% by 2023. This represents a "
    "significant mechanical contribution to the observed Canada–US GDP per capita divergence.",
    charts["denominator_effect"])}

{section("ch6-temp-vs-gdp", "Chapter 6 · The Temporary Resident Effect",
    "Canada's Relative GDP per Capita vs Temporary Resident Share — 2000–2023",
    "World Bank / Statistics Canada / IRCC",
    "The inverse movement is visible: as temporary residents as a share of population rose "
    "from roughly 2% in 2010 to approximately 7% in 2023, Canada's GDP per capita relative "
    "to the United States declined from ~82% to ~73%. While correlation is not causation — "
    "multiple structural factors contribute to both trends — the denominator effect alone "
    "accounts for a measurable fraction of the gap. Combined with wage-suppression effects "
    "in low-productivity service sectors and income remitted abroad, the temporary resident "
    "composition shift represents a third structural drag on Canada's reported per-capita GDP.",
    charts["temp_vs_gdp"])}

<div class="divider"></div>
<div class="chapter-label" id="methodology">Methodology</div>
<div class="section-title">Data Sources &amp; Methodology</div>
<div class="method-box">
  <div class="source-grid">
    <div class="source-item"><div class="sn">World Bank Open Data API</div>
      <div class="sd">Real GDP per capita PPP (NY.GDP.PCAP.PP.KD), GDP growth, natural resource rent series,
      R&D expenditure (GB.XPD.RSDV.GD.ZS), high-tech exports, manufacturing value added, patent
      applications, population. Time series 1990–2023. Fetched programmatically via REST API.</div></div>
    <div class="source-item"><div class="sn">OECD MSTI 2023</div>
      <div class="sd">Main Science and Technology Indicators. R&D by performing sector (Business / Higher
      Education / Government) as % of GDP. Reference year ~2021. Embedded as curated data.</div></div>
    <div class="source-item"><div class="sn">OECD Entrepreneurship at a Glance 2022</div>
      <div class="sd">Venture capital investment as % of GDP. Embedded as curated data.</div></div>
    <div class="source-item"><div class="sn">WIPO Global Innovation Index 2023</div>
      <div class="sd">Country rankings out of 132 economies. Embedded as curated data.</div></div>
    <div class="source-item"><div class="sn">Statistics Canada Table 17-10-0040-01</div>
      <div class="sd">Non-permanent resident population estimates (year-end). Used to derive
      temporary resident share of total population and the GDP per capita denominator adjustment
      in Chapter 6. Supplemented with IRCC Open Data on permits in force by category.</div></div>
    <div class="source-item"><div class="sn">IRCC Open Data — Permits in Force</div>
      <div class="sd">Temporary residents holding valid study permits, work permits (LMIA-based
      TFW + IMP streams), and other temporary status by year-end. Embedded as curated data
      (CURATED_TEMP_RESIDENTS) covering 2000–2023.</div></div>
  </div>
  <br>
  <h3>Dutch Disease Framework</h3>
  <p>The Dutch Disease hypothesis (Corden & Neary, 1982) predicts that a booming resource sector
  appreciates the exchange rate and draws labour and capital away from manufacturing and tradeable
  services. The charts in Chapter 4 test this relationship empirically using World Bank cross-country
  data. Correlation does not imply causation; however, the pattern across Canada's own time series
  (manufacturing decline coinciding with resource rent expansion) provides supporting evidence.</p>
  <br>
  <h3>Limitations</h3>
  <ul>
    <li>GDP per capita (even PPP-adjusted) reflects average income, not distribution. Chapter 6
    quantifies the mechanical denominator effect of temporary residents but does not capture the
    full income distribution impact or remittance leakage, which would require micro-level wage data.</li>
    <li>R&D spending data from the World Bank lags 2–3 years; curated OECD MSTI values are used for
    the most recent sector breakdown.</li>
    <li>Patent counts reflect the legal system and firm strategy as much as inventive output.</li>
    <li>The log-normal distribution used for income density charts (inequality analysis) does not apply
    here — this analysis uses raw cross-country panel data.</li>
  </ul>
</div>
"""

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1.0">
<title>Canada GDP Deep Dive — Resource Dependence & R&D Investment</title>
<script src="https://cdn.plot.ly/plotly-2.32.0.min.js" charset="utf-8"></script>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap" rel="stylesheet">
<style>{CSS}</style>
</head>
<body>
<button id="nav-toggle" aria-label="Toggle navigation">&#9776;</button>
<div id="sidebar-overlay"></div>
<nav id="sidebar">
  <div class="sidebar-label">Navigation</div>
  {nav_links}
</nav>
<div id="main">
  <!-- HERO -->
  <section id="overview" class="hero">
    <div class="hero-eyebrow">G7 + Peers · GDP Deep Dive · {yr}</div>
    <h1>Why Is <span>Canada's GDP</span><br>Falling Behind?</h1>
    <p class="hero-sub">
      A data-driven examination of Canada's real GDP per capita performance relative to G7 peers,
      exploring the structural roles of <strong>natural resource dependence</strong> and
      <strong>chronically low R&amp;D investment</strong>. South Korea serves as the
      sharpest possible contrast: similar starting point, radically different policy choices,
      dramatically different outcomes.
    </p>
    <div class="stat-cards">{cards}</div>
  </section>
  <!-- CONTENT -->
  <div class="content">{body}</div>
  <footer class="footer">
    <span>Canada GDP Analysis · Generated {datetime.now().strftime("%B %d, %Y")}</span>
    <span>Data: World Bank · OECD MSTI · WIPO GII · OECD VC</span>
  </footer>
</div>
<script>
// ── Scrollspy ────────────────────────────────────────────────
const secs  = document.querySelectorAll('[id]');
const links = document.querySelectorAll('#sidebar a');
const obs = new IntersectionObserver(entries => {{
  entries.forEach(e => {{
    if (e.isIntersecting) {{
      const id = e.target.getAttribute('id');
      links.forEach(l => l.classList.toggle('active', l.getAttribute('href') === '#' + id));
    }}
  }});
}}, {{ rootMargin: '-15% 0px -65% 0px' }});
secs.forEach(s => obs.observe(s));

// ── Collapsible sidebar ──────────────────────────────────────
const toggle  = document.getElementById('nav-toggle');
const sidebar = document.getElementById('sidebar');
const overlay = document.getElementById('sidebar-overlay');

function openNav() {{
  sidebar.classList.add('open');
  overlay.classList.add('open');
  toggle.innerHTML = '&#x2715;';   // ✕ when open
}}
function closeNav() {{
  sidebar.classList.remove('open');
  overlay.classList.remove('open');
  toggle.innerHTML = '&#9776;';    // ☰ when closed
}}

toggle.addEventListener('click', () =>
  sidebar.classList.contains('open') ? closeNav() : openNav()
);
overlay.addEventListener('click', closeNav);

// Close sidebar after a nav link tap on mobile
links.forEach(l => l.addEventListener('click', () => {{
  if (window.innerWidth <= 768) closeNav();
}}));
</script>
</body>
</html>"""


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    force = "--no-cache" in sys.argv
    print("=" * 62)
    print("  Canada GDP Deep Dive: Resource Dependence & R&D Investment")
    print("=" * 62)

    data = fetch_all(cache_path="wb_cache.pkl", force=force)

    print("\nBuilding charts…")
    charts = {}
    builders = [
        ("gdp_ts",            chart_gdp_timeseries,          (data,)),
        ("canada_vs_us",      chart_canada_vs_us,            (data,)),
        ("gdp_bar",           chart_gdp_bar_recent,          (data,)),
        ("cum_growth",        chart_cumulative_growth,        (data,)),
        ("resource_ts",       chart_resource_timeseries,      (data,)),
        ("resource_breakdown",chart_canada_resource_breakdown,(data,)),
        ("resource_bar",      chart_resource_bar,             (data,)),
        ("resource_vs_manuf", chart_resource_vs_manufacturing,(data,)),
        ("rd_ts",             chart_rd_timeseries,            (data,)),
        ("rd_bar",            chart_rd_bar,                   (data,)),
        ("rd_sector",         lambda: chart_rd_by_sector(),   ()),
        ("hitech",            chart_hitech_exports,           (data,)),
        ("patents",           chart_patents_per_million,      (data,)),
        ("vc",                lambda: chart_venture_capital(), ()),
        ("resource_vs_rd",    chart_resource_vs_rd,           (data,)),
        ("rd_vs_gdp",         chart_rd_vs_gdp,                (data,)),
        ("manuf_vs_resources",chart_canada_manuf_vs_resources,(data,)),
        ("radar",             chart_radar,                    (data,)),
        ("table",             build_summary_table,            (data,)),
        ("temp_stacked",      lambda: chart_temp_residents_stacked(), ()),
        ("temp_pct",          chart_temp_pct_of_population,   (data,)),
        ("denominator_effect",chart_denominator_effect,       (data,)),
        ("temp_vs_gdp",       chart_temp_vs_gdppc_ratio,      (data,)),
    ]

    for key, fn, args in builders:
        print(f"  • {key}")
        try:
            charts[key] = fn(*args)
        except Exception as e:
            print(f"    [warn] {key}: {e}")
            charts[key] = f"<p style='color:#FF4D6D;padding:20px'>Chart unavailable: {e}</p>"

    print("\nAssembling HTML report…")
    html = build_report(data, charts)

    out = "index.html"
    with open(out, "w", encoding="utf-8") as f:
        f.write(html)
    size_kb = os.path.getsize(out) / 1024
    print(f"\n✓  Report written → {out}  ({size_kb:.0f} KB)")
    print(f"   file://{os.path.abspath(out)}")
    print("=" * 62)


if __name__ == "__main__":
    main()
