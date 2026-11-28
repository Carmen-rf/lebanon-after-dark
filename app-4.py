"""
Lebanon After Dark: watching the electricity crisis from space.
Streamlit app for MSBA 325. Data: NASA Black Marble monthly night lights (VNP46A3),
processed to 26 districts x 177 months (Jan 2012 - Sep 2026).
"""
import glob
import json
import re

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ----------------------------------------------------------------------------
# Settings
# ----------------------------------------------------------------------------
st.set_page_config(page_title="Lebanon After Dark", page_icon="🌙", layout="centered")

DATA_FILE = "lebanon_lights_monthly_clean.csv"
GEOJSON_PATTERN = "gadm*LBN_2*.json"   # GADM level-2 (districts) file

AMBER = "#D97706"      # light / Lebanon
BLUE = "#2B6CB0"       # "still behind"
GRAY = "#CBD2D9"       # context lines
SOFT = "#6B7280"       # secondary text
TEXT = "#1F2937"
DARK = "#374151"       # third highlight colour

LAGGING = ["BintJbayl", "Marjaayoun", "Nabatiyeh", "Jezzine", "Bcharre"]
NOISY = ["Hasbaya", "Hermel", "Bcharre", "Rachiaya"]
PRETTY = {"ElMetn": "El Metn", "BintJbayl": "Bint Jbeil", "WestBekaa": "West Bekaa",
          "Minieh-Danieh": "Minieh-Danniyeh", "Jubail": "Jbeil", "Kasrouane": "Keserwan",
          "Baalbeck": "Baalbek", "Sour": "Tyre", "Saida": "Sidon",
          "MountLebanon": "Mount Lebanon", "Baalbak-Hermel": "Baalbek-Hermel"}
# If a district name in the GADM file is spelled differently from our data,
# add it here:  "name in our CSV": "name in GADM"
ALIASES = {}

PLOT_CONFIG = {"displayModeBar": False, "scrollZoom": False}


def pretty(name):
    return PRETTY.get(name, name)


def norm(name):
    return re.sub(r"[^a-z]", "", str(name).lower())


_chart_no = [0]


def show(fig):
    """Full-width chart, no toolbar, no zoom (better on phones). Each chart gets its own key."""
    _chart_no[0] += 1
    key = f"chart_{_chart_no[0]}"
    try:
        st.plotly_chart(fig, width="stretch", config=PLOT_CONFIG, key=key)
    except TypeError:
        st.plotly_chart(fig, use_container_width=True, config=PLOT_CONFIG, key=key)


def style(fig, height=380, right=90):
    fig.update_layout(
        height=height, margin=dict(l=10, r=right, t=20, b=30),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=TEXT, size=13), showlegend=False,
        hovermode="x unified", dragmode=False,
    )
    fig.update_xaxes(showgrid=False, fixedrange=True, linecolor=GRAY, tickfont=dict(color=SOFT))
    fig.update_yaxes(gridcolor="rgba(0,0,0,0.07)", fixedrange=True, zeroline=False,
                     ticksuffix="%", tickfont=dict(color=SOFT))
    return fig


def label(fig, x, y, text, color, **kw):
    fig.add_annotation(x=x, y=y, text=text, showarrow=False, xanchor="left",
                       font=dict(color=color, size=13), **kw)


# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------
@st.cache_data
def load_data():
    m = pd.read_csv(DATA_FILE, parse_dates=["date"])
    m["year"] = m["date"].dt.year
    m["month"] = m["date"].dt.month
    m = m.sort_values(["district", "date"])
    m["index_smooth"] = m.groupby("district")["index_2019"].transform(
        lambda s: s.rolling(12, center=True).mean())
    return m


@st.cache_data
def load_geojson():
    files = glob.glob(GEOJSON_PATTERN)
    if not files:
        return None
    with open(files[0], encoding="utf-8") as f:
        gj = json.load(f)
    # Some districts appear as two pieces in GADM (a large one and a sliver across a
    # governorate border). Merge pieces with the same name into one shape, otherwise
    # the map colours only one piece and leaves the other blank.
    merged = {}
    for feat in gj["features"]:
        key = norm(feat["properties"].get("NAME_2", ""))
        geom = feat.get("geometry") or {}
        if geom.get("type") == "Polygon":
            polys = [geom["coordinates"]]
        elif geom.get("type") == "MultiPolygon":
            polys = list(geom["coordinates"])
        else:
            polys = []
        if key not in merged:
            merged[key] = {"type": "Feature", "id": key,
                           "properties": {"_key": key, "NAME_2": feat["properties"].get("NAME_2", "")},
                           "geometry": {"type": "MultiPolygon", "coordinates": []}}
        merged[key]["geometry"]["coordinates"].extend(polys)
    return {"type": "FeatureCollection", "features": list(merged.values())}


def index_series(total):
    """Monthly totals -> % of the 2019 average."""
    return total / total[total.index.year == 2019].mean() * 100


m = load_data()
gj = load_geojson()

national = m.groupby("date")["light_total"].sum()
nat_idx = index_series(national)
nat_smooth = nat_idx.rolling(12, center=True).mean()

latest_year = m["year"].max()
last_month = m.loc[m["year"] == latest_year, "month"].max()
months_label = f"Jan–{pd.Timestamp(2000, last_month, 1):%b} {latest_year}"
same_months = m[m["month"] <= last_month]
nat_same = same_months.groupby("year")["light_total"].sum()

nat_year = national.groupby(national.index.year).mean()
drop_pct = (nat_year[2022] / nat_year[2019] - 1) * 100
now_pct = nat_same[latest_year] / nat_same[2019] * 100
low_date = nat_idx.idxmin()
low_pct = nat_idx.min()

# District levels (same months each year, so the partial latest year is fair)
p = same_months.pivot_table(index="district", columns="year", values="light_total", aggfunc="mean")
levels = pd.DataFrame({
    "y2022": p[2022] / p[2019] * 100,
    "now": p[latest_year] / p[2019] * 100,
})

# ----------------------------------------------------------------------------
# Header
# ----------------------------------------------------------------------------
st.title("Lebanon After Dark")
st.markdown("##### Watching the electricity crisis from space, district by district")
st.caption("NASA satellites photograph Lebanon every night. We measured how much light "
           "each of its 26 districts gave off every month since 2012.")

# ----------------------------------------------------------------------------
# 1. Hero map
# ----------------------------------------------------------------------------
st.subheader("In three years, Lebanon went dark")


def district_map(year, height=430, highlight=None):
    yr = m[m["year"] == year].groupby("district").agg(
        bright=("light_mean", "mean"), total=("light_total", "mean")).reset_index()
    base = m[m["year"] == 2019].groupby("district")["light_total"].mean()
    yr["pct"] = (yr["total"] / yr["district"].map(base) * 100).round(0)
    yr["key"] = yr["district"].map(lambda d: norm(ALIASES.get(d, d)))
    yr["name"] = yr["district"].map(pretty)
    if highlight is None:
        all_bright = m.groupby(["district", "year"])["light_mean"].mean()
        lo, hi = np.log10(all_bright.min()), np.log10(all_bright.max())
        yr["c"] = np.log10(yr["bright"])
        fig = px.choropleth(
            yr, geojson=gj, locations="key", featureidkey="properties._key", color="c",
            range_color=(lo, hi),
            color_continuous_scale=["#F3F4F6", "#FDE7B0", "#F6B042", "#D97706", "#7C2D12"],
            custom_data=["name", "pct"])
        fig.update_traces(hovertemplate="<b>%{customdata[0]}</b><br>%{customdata[1]}% of its 2019 light<extra></extra>",
                          marker_line_color="#FFFFFF", marker_line_width=0.8)
        fig.update_layout(coloraxis_showscale=False)
    else:
        yr["sel"] = np.where(yr["district"] == highlight, "selected", "other")
        fig = px.choropleth(
            yr, geojson=gj, locations="key", featureidkey="properties._key", color="sel",
            color_discrete_map={"selected": AMBER, "other": "#E5E7EB"}, custom_data=["name"])
        fig.update_traces(hovertemplate="%{customdata[0]}<extra></extra>",
                          marker_line_color="#FFFFFF", marker_line_width=0.8)
    fig.update_geos(visible=False, bgcolor="rgba(0,0,0,0)", projection_type="mercator",
                    lonaxis_range=[35.05, 36.70], lataxis_range=[33.02, 34.72])
    fig.update_layout(height=height, margin=dict(l=0, r=0, t=0, b=0), showlegend=False,
                      paper_bgcolor="rgba(0,0,0,0)", dragmode=False)
    return fig


if gj is None:
    st.info("Map not shown: add the GADM district file (gadm41_LBN_2.json) to the data folder.")
else:
    matched = {f["properties"]["_key"] for f in gj["features"]}
    missing = [d for d in m["district"].unique() if norm(ALIASES.get(d, d)) not in matched]
    if missing:
        st.warning("These districts don't match the map file yet (add them to ALIASES in app.py): "
                   + ", ".join(missing))
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**2019**")
        show(district_map(2019))
    with c2:
        st.markdown("**2022**")
        show(district_map(2022))
    st.caption("Deeper orange = more light at night per square kilometre; pale = dark. Hover or tap a district for details.")
    with st.expander("Watch every year, 2012 to today"):
        yr = st.select_slider("Year", options=[int(y) for y in sorted(m["year"].unique())], value=2022)
        show(district_map(yr))

# ----------------------------------------------------------------------------
# 2. Headline numbers
# ----------------------------------------------------------------------------
k1, k2, k3 = st.columns(3)
k1.metric("Light lost, 2019 → 2022", f"{drop_pct:.0f}%")
k1.caption("of Lebanon's night-time light")
k2.metric("Darkest month", f"{low_date:%b %Y}")
k2.caption(f"only {low_pct:.0f}% of the 2019 level")
k3.metric("Where it stands now", f"{now_pct:.0f}%")
k3.caption(f"of the 2019 level ({months_label})")

# ----------------------------------------------------------------------------
# 3. National line
# ----------------------------------------------------------------------------
st.subheader(f"Lebanon lost {abs(drop_pct):.0f}% of its night light, then began a slow climb back")
st.caption("Total night-time light of Lebanon, as % of its 2019 average. "
           "Thin line: each month. Thick line: 12-month average.")

fig = go.Figure()
fig.add_vrect(x0="2021-08-01", x1="2021-10-31", fillcolor=AMBER, opacity=0.10, line_width=0)
fig.add_trace(go.Scatter(x=nat_idx.index, y=nat_idx, mode="lines",
                         line=dict(color=GRAY, width=1), name="Monthly",
                         hovertemplate="%{y:.0f}%"))
fig.add_trace(go.Scatter(x=nat_smooth.index, y=nat_smooth, mode="lines",
                         line=dict(color=AMBER, width=3.5), name="12-month average",
                         hovertemplate="%{y:.0f}%"))
peak = nat_smooth.idxmax()
fig.add_annotation(x=peak, y=nat_smooth[peak], text="2019 peak", showarrow=True,
                   arrowcolor=SOFT, ax=0, ay=-30, font=dict(color=TEXT))
fig.add_annotation(x="2019-12-01", y=nat_idx[pd.Timestamp("2019-12-01")], text="Dec 2019:<br>first big drop",
                   showarrow=True, arrowcolor=SOFT, ax=-70, ay=40, font=dict(color=TEXT, size=12))
fig.add_annotation(x="2021-09-15", y=112, text="The cliff<br>Aug–Oct 2021", showarrow=False,
                   font=dict(color=AMBER, size=12))
fig.add_annotation(x=low_date, y=low_pct, text=f"Darkest month<br>{low_date:%b %Y}: {low_pct:.0f}%",
                   showarrow=True, arrowcolor=SOFT, ax=40, ay=45, font=dict(color=TEXT, size=12))
last = nat_smooth.dropna().index[-1]
label(fig, last, nat_smooth[last], f" {now_pct:.0f}%<br> today", AMBER)
fig.add_hline(y=100, line_dash="dot", line_color=SOFT, line_width=1)
show(style(fig, height=420))

# ----------------------------------------------------------------------------
# 4. Before the crisis: Beirut vs the rest
# ----------------------------------------------------------------------------
st.subheader("Before the crisis, the rest of Lebanon was catching up with Beirut")
st.caption("Night-time light as % of each area's own 2019 level, 12-month average, 2012–2019.")

beirut = index_series(m[m["district"] == "Beirut"].groupby("date")["light_total"].sum())
rest = index_series(m[m["district"] != "Beirut"].groupby("date")["light_total"].sum())
pre = slice("2012-01-01", "2019-12-31")
b_s = beirut.rolling(12, center=True).mean()[pre]
r_s = rest.rolling(12, center=True).mean()[pre]

fig = go.Figure()
fig.add_trace(go.Scatter(x=r_s.index, y=r_s, mode="lines", line=dict(color=AMBER, width=3.5),
                         name="Rest of Lebanon", hovertemplate="%{y:.0f}%"))
fig.add_trace(go.Scatter(x=b_s.index, y=b_s, mode="lines", line=dict(color=SOFT, width=3),
                         name="Beirut", hovertemplate="%{y:.0f}%"))
x_b, x_r = pd.Timestamp("2013-09-01"), pd.Timestamp("2015-06-01")
fig.add_annotation(x=x_b, y=b_s[x_b], text="Beirut", showarrow=False, yshift=16,
                   font=dict(color=SOFT, size=14))
fig.add_annotation(x=x_r, y=r_s[x_r], text="Rest of Lebanon", showarrow=False, yshift=-18,
                   font=dict(color=AMBER, size=14))
show(style(fig, height=360, right=20))
st.caption("Beirut was already fully lit in 2012. The rest of the country grew steadily brighter "
           "until 2019. The crisis wiped that progress out.")

# ----------------------------------------------------------------------------
# 5. How it spread: governorates
# ----------------------------------------------------------------------------
st.subheader("Beirut went dark first. Akkar fell deepest")
st.caption("Night-time light by governorate as % of its 2019 level, 12-month average, 2019–2023.")

gov = m.groupby(["governorate", "date"])["light_total"].sum()
fig = go.Figure()
highlight = {"Beirut": AMBER, "Akkar": BLUE, "Baalbak-Hermel": DARK}
win = slice("2019-01-01", "2023-12-31")
series = {}
for g in sorted(m["governorate"].unique(), key=lambda x: x in highlight):
    s = index_series(gov[g]).rolling(12, center=True).mean()[win]
    series[g] = s
    hl = g in highlight
    fig.add_trace(go.Scatter(x=s.index, y=s, mode="lines", name=pretty(g),
                             line=dict(color=highlight.get(g, GRAY), width=3 if hl else 1.2),
                             hovertemplate=f"{pretty(g)}: " + "%{y:.0f}%<extra></extra>"))
fig.update_layout(hovermode="closest")
x_lab = pd.Timestamp("2020-12-01")
fig.add_annotation(x=x_lab, y=series["Beirut"][x_lab], text="Beirut fell first",
                   showarrow=True, arrowcolor=AMBER, ax=-60, ay=40, font=dict(color=AMBER))
fig.add_annotation(x=x_lab, y=series["Baalbak-Hermel"][x_lab], text="Baalbek-Hermel held on longest",
                   showarrow=True, arrowcolor=DARK, ax=60, ay=-35, font=dict(color=DARK))
ak = series["Akkar"]
fig.add_annotation(x=ak.idxmin(), y=ak.min(), text=f"Akkar fell to {ak.min():.0f}%",
                   showarrow=True, arrowcolor=BLUE, ax=-70, ay=10, font=dict(color=BLUE))
show(style(fig, height=420, right=20))

# ----------------------------------------------------------------------------
# 6. Recovery dumbbell
# ----------------------------------------------------------------------------
st.subheader(f"The lights are back to {now_pct:.0f}%, but not everywhere")
st.caption(f"Each district's light as % of its 2019 level (same months, Jan–{pd.Timestamp(2000, last_month, 1):%b}). "
           f"Gray dot: 2022. Colored dot: {latest_year}.")

lv = levels.sort_values("now")
names = [pretty(d) for d in lv.index]
fig = go.Figure()
xs, ys = [], []
for d, row in lv.iterrows():
    xs += [row["y2022"], row["now"], None]
    ys += [pretty(d), pretty(d), None]
fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", line=dict(color=GRAY, width=2), hoverinfo="skip"))
fig.add_trace(go.Scatter(x=lv["y2022"], y=names, mode="markers", marker=dict(color="#9CA3AF", size=9),
                         hovertemplate="%{y}, 2022: %{x:.0f}%<extra></extra>"))
colors = [BLUE if d in LAGGING else AMBER for d in lv.index]
fig.add_trace(go.Scatter(x=lv["now"], y=names, mode="markers", marker=dict(color=colors, size=11),
                         hovertemplate="%{y}, " + str(latest_year) + ": %{x:.0f}%<extra></extra>"))
fig.add_vline(x=100, line_dash="dot", line_color=SOFT, line_width=1)
fig.add_annotation(x=100, y=1.0, yref="paper", text="2019 level", showarrow=False,
                   yanchor="bottom", font=dict(color=SOFT, size=12))
style(fig, height=26 * len(lv) + 80, right=20)
fig.update_layout(hovermode="closest")
fig.update_xaxes(ticksuffix="%", showgrid=True, gridcolor="rgba(0,0,0,0.07)", range=[0, 115])
fig.update_yaxes(ticksuffix="", showgrid=False, tickfont=dict(color=TEXT))
show(fig)
st.caption("Blue: districts still furthest behind. Small rural districts (Hasbaya, Hermel, Bcharre, "
           "Rachiaya) give off little light, so their numbers jump around more; read them with care.")

# ----------------------------------------------------------------------------
# 7. Still behind: small multiples
# ----------------------------------------------------------------------------
st.subheader("These areas are still waiting for the lights to come back")
st.caption("Each district (blue) against Lebanon overall (gray), % of 2019 level, 12-month average.")

nat_recent = nat_smooth["2016-01-01":]
rows = [LAGGING[:3], LAGGING[3:]]
for row in rows:
    cols = st.columns(3)
    for col, d in zip(cols, row):
        s = m[m["district"] == d].set_index("date")["index_smooth"]["2016-01-01":]
        f = go.Figure()
        f.add_trace(go.Scatter(x=nat_recent.index, y=nat_recent, mode="lines",
                               line=dict(color=GRAY, width=1.5), hovertemplate="Lebanon: %{y:.0f}%<extra></extra>"))
        f.add_trace(go.Scatter(x=s.index, y=s, mode="lines", line=dict(color=BLUE, width=2.5),
                               hovertemplate=f"{pretty(d)}: " + "%{y:.0f}%<extra></extra>"))
        style(f, height=210, right=10)
        f.update_layout(hovermode="closest", margin=dict(l=5, r=10, t=10, b=25))
        f.update_yaxes(range=[0, 120], dtick=50)
        f.update_xaxes(tickvals=pd.to_datetime(["2016-01-01", "2019-01-01", "2022-01-01", "2025-01-01"]),
                       tickformat="%Y")
        with col:
            st.markdown(f"**{pretty(d)}** · now {levels.loc[d, 'now']:.0f}%")
            show(f)

# ----------------------------------------------------------------------------
# 8. Find your district
# ----------------------------------------------------------------------------
st.subheader("How did your district do?")
order = sorted(m["district"].unique(), key=pretty)
choice = st.selectbox("Choose a district", order, index=order.index("Beirut"), format_func=pretty)

d = m[m["district"] == choice].set_index("date")
low_d = d["index_2019"].idxmin()
a, b, c = st.columns(3)
a.metric("Darkest month", f"{low_d:%b %Y}")
a.caption(f"only {d['index_2019'].min():.0f}% of its 2019 level")
b.metric("Now", f"{levels.loc[choice, 'now']:.0f}%")
b.caption(f"of its 2019 level ({months_label})")
gap = levels.loc[choice, "now"] - now_pct
c.metric("Compared with Lebanon", f"{gap:+.0f} pts")
c.caption("ahead of the national recovery" if gap >= 0 else "behind the national recovery")

fig = go.Figure()
fig.add_trace(go.Scatter(x=d.index, y=d["index_2019"], mode="lines", line=dict(color=GRAY, width=1),
                         hovertemplate=pretty(choice) + " (month): %{y:.0f}%<extra></extra>"))
fig.add_trace(go.Scatter(x=nat_smooth.index, y=nat_smooth, mode="lines", line=dict(color=SOFT, width=2, dash="dot"),
                         hovertemplate="Lebanon: %{y:.0f}%<extra></extra>"))
fig.add_trace(go.Scatter(x=d.index, y=d["index_smooth"], mode="lines", line=dict(color=AMBER, width=3.5),
                         hovertemplate=pretty(choice) + ": %{y:.0f}%<extra></extra>"))
end_d = d["index_smooth"].dropna().index[-1]
label(fig, end_d, d["index_smooth"][end_d], " " + pretty(choice), AMBER)
label(fig, nat_smooth.dropna().index[-1], nat_smooth.dropna().iloc[-1], " Lebanon", SOFT, yshift=-14)
style(fig, height=380)
fig.update_layout(hovermode="closest")
show(fig)
if choice in NOISY:
    st.caption("Note: this district gives off little light, so its monthly numbers jump around a lot.")
if gj is not None:
    show(district_map(latest_year, height=320, highlight=choice))

# ----------------------------------------------------------------------------
# 9. Method
# ----------------------------------------------------------------------------
with st.expander("How we measured this"):
    st.markdown(
        """
**🛰 NASA satellite images → 📊 26 districts × 177 months → 🌙 this page**

- **Source:** NASA Black Marble monthly night-time lights (VNP46A3), Jan 2012 – Sep 2026.
- **Processing:** we added up the light inside each of Lebanon's 26 districts every month,
  then compared each month with the district's own 2019 average (2019 = 100%).
- **Cleaning:** four districts crossing governorate borders were split in the raw output;
  we merged them back and checked that nothing else changed.
- **Limits:** night light is a *proxy* for electricity, not a direct measure. Clouds, fires
  and glitches add noise, especially in small rural districts. Solar panels and generators
  that power homes but not street lights may be partly invisible from space.
"""
    )
st.caption("MSBA 325 · American University of Beirut · Data: NASA Black Marble (VNP46A3)")

