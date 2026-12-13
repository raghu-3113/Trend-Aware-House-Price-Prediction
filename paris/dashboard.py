"""Independent euro-denominated dashboard for public aggregate Paris statistics."""

import base64
import json
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from paris import SNAPSHOT, estimate

NAMES = [
    "Louvre",
    "Bourse",
    "Temple",
    "Hôtel-de-Ville",
    "Panthéon",
    "Luxembourg",
    "Palais-Bourbon",
    "Élysée",
    "Opéra",
    "Entrepôt",
    "Popincourt",
    "Reuilly",
    "Gobelins",
    "Observatoire",
    "Vaugirard",
    "Passy",
    "Batignolles-Monceau",
    "Butte-Montmartre",
    "Buttes-Chaumont",
    "Ménilmontant",
]
SOURCE = "https://www.data.gouv.fr/datasets/demandes-de-valeurs-foncieres-geolocalisees"
LICENSE = "https://www.etalab.gouv.fr/wp-content/uploads/2018/11/open-licence.pdf"


def district_name(number: int) -> str:
    return f"{number:02} · {NAMES[number - 1]}"


def euro(price: float) -> str:
    return f"€{price:,.0f}"


def curve(frame, description: str):
    series = (
        alt.Chart(frame)
        .mark_line(point=True, strokeWidth=2.5)
        .encode(
            x=alt.X("Quarter:O", axis=alt.Axis(labelAngle=-45), title=None),
            y=alt.Y(
                "Median:Q",
                scale=alt.Scale(zero=False),
                title="Median sale price (€/m²)",
                axis=alt.Axis(format=",.0f"),
            ),
            color=alt.Color(
                "Series:N",
                scale=alt.Scale(range=["#0b7463", "#bc622d"]),
                legend=alt.Legend(title=None, orient="top"),
            ),
            tooltip=["Quarter", "Series", alt.Tooltip("Median:Q", title="€/m²", format=",.0f")],
        )
    )
    st.altair_chart(
        series.properties(height=250).configure_view(stroke=None),
        width="stretch",
        theme=None,
        alt=description,
    )


def market(data, district, area):
    local = data["districts"][str(district)]
    value, low, high = estimate(data, district, area)
    previous = local["annual"]["2024"]["median"]
    last = local["annual"]["2025"]
    change = last["median"] / previous - 1
    skyline = Path(__file__).resolve().parents[1] / "assets/paris.svg"
    image = base64.b64encode(skyline.read_bytes()).decode()
    st.html(f"""<div class="hero"><img alt="" src="data:image/svg+xml;base64,{image}">
    <div class="kicker">Apartment estimate · Dec 2025</div><strong>{euro(value)}</strong>
    <div class="strip">{area} m² &nbsp; · &nbsp; {district_name(district)}</div>
    <small>90% target range &nbsp; {euro(low)} – {euro(high)}</small></div>""")
    coverage = data["test"]["districts"][str(district)]["coverage"]
    if coverage < 0.90:
        st.warning(
            f"In this district, the earlier model's range covered {coverage:.1%} of 2025 sales, below its 90% target. Treat the refitted range with caution."
        )
    a, b, c = st.columns(3)
    a.metric("2025 district median", euro(last["median"]) + " / m²", border=True)
    b.metric("Change from 2024", f"{change:+.1%}", border=True)
    c.metric("Eligible 2025 sales", f"{last['count']:,}", border=True)
    with st.container(key="panel_paris"):
        st.subheader("District vs Paris")
        st.caption(
            "Quarterly medians across all eligible sizes. Changes can reflect the mix of homes sold."
        )
        frame = pd.DataFrame(
            [
                {"Quarter": q, "Series": name, "Median": v["median"]}
                for name, group in [(district_name(district), local), ("Paris", data["city"])]
                for q, v in group["quarterly"].items()
            ]
        )
        curve(
            frame, "Quarterly median prices per square metre in the selected district and Paris"
        )
    st.caption(
        "The estimate uses Jan 2024 – Jun 2025 sales grouped by district and size. The interval uses errors from Jul – Dec 2025. Coverage varies by district. This historical estimate excludes condition and exact address."
    )


def forecast_view(data):
    result = data["forecast"]
    st.subheader("One quarter ahead · Paris")
    st.write(
        "Three simple forecasts competed on eight quarters in 2023–24. The last observed quarterly median had the lowest average absolute error."
    )
    a, b = st.columns(2)
    a.metric("Q1 2026 forecast at Dec 2025", euro(result["2026Q1"]) + " / m²", border=True)
    b.metric("2025 forecast MAE", euro(result["mae"]) + " / m²", border=True)
    st.caption(
        "Historical forecast from the archive cutoff. Q1 2026 sales are outside this snapshot."
    )
    rows = [
        {"Quarter": q, "Series": "Observed", "Median": v["median"]}
        for q, v in data["city"]["quarterly"].items()
        if q.startswith("2025")
    ]
    rows.extend(
        {"Quarter": q, "Series": "Forecast", "Median": v}
        for q, v in {**result["predictions"], "2026Q1": result["2026Q1"]}.items()
    )
    curve(
        pd.DataFrame(rows),
        "2025 walk-forward predictions versus recorded city medians and the Q1 2026 prediction",
    )
    st.caption(
        "Each 2025 prediction used only earlier quarters. Four test quarters give limited evidence. Quarterly release delays mean this is a retrospective simulation."
    )
    st.table(
        pd.DataFrame(
            [
                {"Baseline": k, "2023–24 validation MAE (€/m²)": round(v, 2)}
                for k, v in result["validation"].items()
            ]
        ).set_index("Baseline")
    )


def validation(data, district):
    test = data["test"]
    st.subheader("2025 holdout · Paris")
    st.write(
        f"Trained on {test['train']:,} sales from Jan 2023 through Jun 2024. Calibrated on {test['calibration']:,} sales from the next six months. Tested on {test['sales']:,} later sales."
    )
    a, b, c = st.columns(3)
    a.metric("Local model MAE", euro(test["mae"]), border=True)
    b.metric("Unseen district MAE", euro(test["unseen_mae"]), border=True)
    c.metric("90% interval coverage", f"{test['coverage']:.1%}", border=True)
    st.caption(
        "For the geographic test, each district was withheld in turn. Only sales in the other 19 districts informed the size-based estimate."
    )
    selected = test["districts"][str(district)]
    st.info(
        f"{district_name(district)} · {selected['sales']} test sales · {euro(selected['mae'])} local MAE · {selected['coverage']:.1%} covered"
    )
    st.subheader("Quarterly error drift")
    st.caption(
        "Frozen model compared with its Jul – Dec 2024 calibration error. An increase may reflect a different mix of properties."
    )
    rows = [
        {
            "Quarter": q,
            "Sales": x["sales"],
            "MAE": euro(x["mae"]),
            "vs calibration": f"{x['mae'] / test['calibration_mae'] - 1:+.1%}",
            "Coverage": f"{x['coverage']:.1%}",
        }
        for q, x in test["quarters"].items()
    ]
    st.table(pd.DataFrame(rows).set_index("Quarter"))
    st.caption(
        "These are historical monitoring results. The Market tab uses a later refit whose future coverage is unknown."
    )


def show():
    try:
        data = json.loads(SNAPSHOT.read_text(encoding="utf-8"))
        if data["version"] != 1 or len(data["districts"]) != 20:
            raise ValueError("Unexpected report")
    except (KeyError, TypeError, ValueError, OSError):
        st.error("Paris aggregates are unavailable. Rebuild them with python -m paris.build.")
        return
    with st.sidebar:
        st.html('<div class="kicker">Paris apartments</div>')
        district = st.selectbox(
            "Arrondissement", range(1, 21), index=10, format_func=district_name, key="district"
        )
        area = st.number_input("Built area (m²)", 15, 150, 50, key="paris_area")
        st.caption(
            "Area affects the apartment estimate. District selection also updates the validation summary. Forecasts cover Paris as a whole."
        )
        st.divider()
        st.markdown("**Transaction archive**")
        st.caption(f"{data['total']:,} sales · 20 districts · 2021–25")
        st.caption(
            f"[DGFiP / data.gouv.fr · Geo-DVF]({SOURCE})  \nUpdated 18 May 2026 · [Open Licence 2.0]({LICENSE})"
        )
    st.html('<h1 class="title">Paris apartment sales</h1>')
    market_tab, forecast_tab, checks, notes = st.tabs(
        ["Market", "Forecast", "Validation", "Data notes"], key="paris_view", on_change="rerun"
    )
    if market_tab.open:
        market(data, district, area)
    if forecast_tab.open:
        forecast_view(data)
    if checks.open:
        validation(data, district)
    if notes.open:
        st.subheader("How the sample was built")
        st.write(
            "France’s tax administration publishes deed dates and transaction values. This analysis uses single-row apartment sales of 15–150 m² with 1–6 main rooms and recorded prices of €1,000–50,000 per m². It excludes multi-row deeds to avoid assigning a bundled sale price to one apartment."
        )
        st.table(
            pd.DataFrame(data["years"]).T.rename(
                columns={"raw_rows": "Source rows", "accepted": "Eligible sales"}
            )
        )
        st.write(
            "Filtering by recorded price limits the evaluation to this sample. A deed can include several lots even on a single row. No address or individual deed appears in the published dashboard."
        )
        st.write(
            "The model uses the district median price per m² in four area bands. With fewer than 25 sales it falls back to the district median. A pooled split conformal interval uses absolute errors per m². Market shifts can reduce coverage."
        )
    st.caption(
        f"France · [DGFiP / data.gouv.fr]({SOURCE}) · 18 May 2026 · [Open Licence 2.0]({LICENSE}) · Independent analysis, no official endorsement."
    )
