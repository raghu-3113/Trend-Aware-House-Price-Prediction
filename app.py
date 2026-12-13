"""Streamlit entry point for TrendHaus."""

import base64
import logging

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from valuation import FEATURES, LABELS, ROOT, Valuation, load_data, projection

ASSETS = ROOT / "assets"
TEAL = "#0a7261"
GOLD = "#b35d23"


def money(amount: float) -> str:
    """Round to rupees and group digits in the Indian numbering system."""
    digits = str(round(abs(amount)))
    prefix, tail = digits[:-3], digits[-3:]
    parts = []
    while prefix:
        parts.insert(0, prefix[-2:])
        prefix = prefix[:-2]
    return ("−" if amount < 0 else "") + "₹" + ",".join([*parts, tail])


@st.cache_data(show_spinner=False)
def resources():
    image = base64.b64encode((ASSETS / "villa.svg").read_bytes()).decode()
    return Valuation.read(), load_data(), image


def svg_image(source: str) -> str:
    encoded = base64.b64encode(source.encode()).decode()
    return f'<img alt="" src="data:image/svg+xml;base64,{encoded}">'


def brand():
    logo = svg_image("""<svg xmlns="http://www.w3.org/2000/svg" width="35" height="35" viewBox="0 0 36 36" fill="none">
    <rect width="36" height="36" rx="10" fill="#10483f"/><path d="M7 26V16L18 7l11 9v10M13 26v-5m5 5v-9m5 9V14" stroke="#e2efcf" stroke-width="2.5" stroke-linejoin="round"/></svg>""")
    st.html(f'<div class="brand">{logo}TrendHaus</div>')


def property_inputs(model: Valuation) -> tuple[pd.DataFrame, int]:
    st.html('<div class="kicker">Property details</div>')

    def number(key: str, label: str, default: int, help_text=None):
        low, high = map(int, model.bounds[key])
        return st.number_input(label, low, high, default, key=key, help=help_text)

    area = number("area", "Floor area (sq ft)", 1500)
    left, right = st.columns(2)
    with left:
        bedrooms = number("bedrooms", "Bedrooms", 2)
        age = number("house_age", "Age (years)", 10, "Age at the 2025 reference year.")
    with right:
        bathrooms = number("bathrooms", "Bathrooms", 2)
        amenities = number("amenities_count", "Amenities", 5)
    distance = number("distance_city_center", "Distance to city centre (km)", 10)
    st.html('<div class="kicker">Market assumptions</div>')
    score = st.slider(
        "Location score",
        *map(int, model.bounds["location_score"]),
        7,
        help="Subjective neighbourhood quality, on the dataset’s 5–10 scale.",
    )
    demand = st.slider(
        "Demand index",
        *map(float, model.bounds["demand_index"]),
        0.75,
        0.01,
        help="Assumed demand. Higher values represent stronger interest.",
    )
    adjustment = st.slider(
        "Market adjustment",
        -10,
        20,
        5,
        format="%d%%",
        help="A one-time change to the model estimate. Set to zero for the unadjusted value.",
    )
    st.caption("Inputs follow the training ranges. Estimates update automatically.")
    return pd.DataFrame(
        [[area, bedrooms, bathrooms, age, score, amenities, distance, demand]], columns=FEATURES
    ), adjustment


def tiles(items):
    icons = [
        "M3 11L12 3l9 8v10h-6v-7H9v7H3Z",
        "M2 18l7-7 4 4 9-10m-7 0h7v7",
        "M3 3h18v18H3ZM8 3v4m5-4v4m-10 6h4m-4 4h4",
    ]
    cards = ""
    for (label, value), path in zip(items, icons, strict=True):
        icon = svg_image(f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="#107560"
        stroke-width="1.8" stroke-linejoin="round"><path d="{path}"/></svg>""")
        cards += f'<div class="tile"><div class="mini">{icon}{label}</div><b>{value}</b></div>'
    st.html(f'<div class="tiles">{cards}</div>')


def chart(plot, description: str, height=215):
    styled = (
        plot.properties(height=height, background="transparent")
        .configure_view(stroke=None)
        .configure_axis(
            labelColor="#526760",
            titleColor="#445c55",
            gridColor="#e5ece7",
            domain=False,
            labelFontSize=12,
            tickCount=6,
            titlePadding=12,
            ticks=False,
            labelPadding=8,
        )
    )
    st.altair_chart(styled, theme=None, width="stretch", alt=description)


def overview(data, image, area, rooms, base, price, adjustment):
    st.html(f"""<div class="hero"><img alt="" src="data:image/svg+xml;base64,{image}">
    <div class="kicker">Adjusted estimate</div>
    <strong>{money(price)}</strong>
    <div class="strip"><span class="pill">{adjustment:+d}%</span> Market adjustment</div>
    <small>{rooms} BHK &nbsp; · &nbsp; {area:,} sq ft &nbsp; · &nbsp; Demo data only</small></div>""")
    tiles(
        [
            ("Base estimate", money(base)),
            ("Adjustment", money(price - base)),
            ("Price / sq ft", money(price / area)),
        ]
    )
    peers = data.loc[
        (data.bedrooms == rooms) & data.area.between(area * 0.85, area * 1.15), "price"
    ]
    with st.container(key="panel_peers"):
        st.subheader("Similar homes")
        if len(peers) < 5:
            st.info("Too few homes of this size and bedroom count for comparison.")
            return
        st.caption(
            f"{len(peers)} records with {rooms} bedrooms and floor area within 15% of yours. Other features vary."
        )
        counts, edges = np.histogram(peers / 100000, bins=14)
        bins = pd.DataFrame({"start": edges[:-1], "end": edges[1:], "Homes": counts})
        bars = (
            alt.Chart(bins)
            .mark_bar(
                orient="vertical",
                color="#449b87",
                cornerRadiusTopLeft=4,
                cornerRadiusTopRight=4,
                stroke="white",
                strokeWidth=2,
            )
            .encode(
                x=alt.X("start:Q", title="Price (₹ lakh)", scale=alt.Scale(zero=False)),
                x2="end:Q",
                y=alt.Y("Homes:Q", axis=alt.Axis(tickMinStep=1)),
                y2=alt.datum(0),
                tooltip=[
                    alt.Tooltip("start", title="From (₹ lakh)", format=".1f"),
                    alt.Tooltip("end", title="To (₹ lakh)", format=".1f"),
                    "Homes",
                ],
            )
        )
        marker = (
            alt.Chart(pd.DataFrame({"estimate": [price / 100000]}))
            .mark_rule(color=GOLD, strokeWidth=2.5, strokeDash=[5, 3])
            .encode(x="estimate:Q")
        )
        st.html(
            f'<div style="font-size:.88rem;color:#405e55"><b style="color:{GOLD}">┊ Your estimate &nbsp; {price / 100000:.2f} lakh</b> &nbsp; · &nbsp; Sample median &nbsp; {money(peers.median())}</div>'
        )
        chart(
            bars + marker,
            "Distribution of similar homes with the adjusted estimate marked.",
            185,
        )


def drivers(model, frame, base):
    baseline, values = model.explain(frame)
    st.subheader("What moves the base estimate?")
    st.write(
        f"Start at the training average of **{money(baseline)}**. Each bar adds to or subtracts from that value to reach **{money(base)}**."
    )
    df = pd.DataFrame({"Feature": LABELS.values(), "Change": values[0]})
    bars = (
        alt.Chart(df)
        .mark_bar(cornerRadius=4, size=23)
        .encode(
            y=alt.Y("Feature:N", sort="-x", title=None),
            x=alt.X("Change:Q", title="Contribution (₹)", axis=alt.Axis(format="~s")),
            color=alt.condition(alt.datum.Change >= 0, alt.value(TEAL), alt.value(GOLD)),
            tooltip=["Feature", alt.Tooltip("Change:Q", title="Impact (₹)", format="+,.0f")],
        )
    )
    chart(bars, "Signed SHAP contributions to the unadjusted value.", 310)
    st.caption(
        "Linear SHAP compares each input with its training mean, assuming independent features. These are model effects, not causal effects. Market adjustment is applied separately."
    )
    with st.expander("View exact contributions"):
        st.dataframe(
            df.assign(Input=frame.iloc[0].values, Average=model.means), hide_index=True
        )


def compare(model, frame, adjustment):
    st.subheader("Compare floor areas")
    st.caption("Only the floor area changes. Both estimates include the sidebar adjustment.")
    low, high = map(int, model.bounds["area"])
    left, right = st.columns(2)
    a = left.number_input(
        "Area A (sq ft)", low, high, int(frame.area.iloc[0]), key="area_a", persist_state="page"
    )
    b = right.number_input(
        "Area B (sq ft)", low, high, 2000, key="area_b", persist_state="page"
    )
    areas = np.unique([a, b, *np.linspace(low, high, 65, dtype=int)])
    batch = frame.loc[frame.index.repeat(len(areas))].reset_index(drop=True).assign(area=areas)
    prices = model.predict(batch, adjustment)
    series = pd.DataFrame({"Area": areas, "Estimate": prices, "Per sq ft": prices / areas})
    pa, pb = series.set_index("Area").loc[[a, b], "Estimate"]
    tiles([("Area A", money(pa)), ("B minus A", money(pb - pa)), ("Area B", money(pb))])
    axis = st.segmented_control(
        "Measure",
        ["Estimate", "Per sq ft"],
        default="Per sq ft",
        required=True,
        key="measure",
        persist_state="page",
    )
    plot = alt.Chart(series).encode(
        x=alt.X("Area:Q", title="Area (sq ft)", scale=alt.Scale(zero=False)),
        y=alt.Y(
            axis + ":Q",
            title=axis + " (₹)",
            scale=alt.Scale(zero=False),
            axis=alt.Axis(format="~s"),
        ),
        tooltip=[
            "Area",
            alt.Tooltip("Estimate", format=",.0f"),
            alt.Tooltip("Per sq ft", format=",.0f"),
        ],
    )
    chart(
        plot.mark_line(color=TEAL)
        + plot.mark_circle(size=85, color=GOLD).transform_filter(
            alt.FieldOneOfPredicate(field="Area", oneOf=[a, b])
        ),
        "Price sensitivity to floor area",
    )


def growth_scenario(price):
    st.subheader("Explore a growth scenario")
    st.write(
        "The dataset has no sale dates. This is a compound-growth illustration based on your assumptions."
    )
    left, right = st.columns(2)
    growth = left.slider(
        "Annual change", -10, 15, 4, format="%d%%", key="growth", persist_state="page"
    )
    years = right.slider("Years ahead", 1, 10, 5, key="years", persist_state="page")
    path = projection(price, growth, years)
    future = path.Value.iloc[-1]
    tiles(
        [
            ("Starting value", money(price)),
            ("Total change", f"{(future / price - 1):+.1%}"),
            (f"Year {years}", money(future)),
        ]
    )
    plot = (
        alt.Chart(path)
        .mark_line(point=True, color=TEAL)
        .encode(
            x=alt.X("Year:O", title="Years from today"),
            y=alt.Y(
                "Value:Q",
                title="Scenario value (₹)",
                axis=alt.Axis(format="~s"),
                scale=alt.Scale(zero=False),
            ),
            tooltip=["Year", alt.Tooltip("Value", format=",.0f")],
        )
    )
    chart(plot, "Assumed annual change compounded from the adjusted price")
    st.caption(
        "Excludes rent, financing, taxes and transaction costs. This is not a market forecast or net return."
    )


def evaluation(report):
    st.subheader("Model evaluation")
    st.write(
        f"Linear regression · {report['training']:,} training records · {report['test']} held out"
    )
    st.warning(
        "Prices follow a highly regular pattern. Data provenance is unknown. These errors describe this sample only and cannot establish accuracy on real homes."
    )
    tiles(
        [
            ("Mean absolute error", money(report["mae"])),
            ("RMSE", money(report["rmse"])),
            ("R²", f"{report['r2']:.5f}"),
        ]
    )
    st.write(
        f"90% of absolute errors in the test sample were at or below **{money(report['p90_absolute_error'])}**. This is not a prediction interval."
    )
    st.markdown("**Model selection · five-fold cross-validation**")
    st.table(
        pd.DataFrame(
            [
                {"Model": name, "Mean MAE": money(s["mean"]), "Fold SD": money(s["std"])}
                for name, s in report["cv_mae"].items()
            ]
        ).set_index("Model")
    )
    st.caption(
        "Lowest mean absolute error wins. Metrics exclude market adjustments. Home age uses 2025 as a fixed reference. Map searches and coordinates are excluded."
    )


def main():
    st.set_page_config(
        page_title="TrendHaus · House price explorer",
        layout="wide",
        initial_sidebar_state="auto",
    )
    st.html(ASSETS / "style.css")
    with st.sidebar:
        brand()
        workspace = st.segmented_control(
            "Dashboard",
            ["India demo", "Paris sales"],
            default="Paris sales",
            required=True,
            key="dashboard",
            width="stretch",
        )
    if workspace == "Paris sales":
        from paris.dashboard import show

        show()
        return
    try:
        model, data, image = resources()
    except (OSError, ValueError, KeyError, TypeError):
        logging.exception("Valuation resources unavailable")
        st.error(
            "Model or data unavailable. Check the CSV and regenerate the model with train_model.py."
        )
        st.stop()
    with st.sidebar:
        frame, adjustment = property_inputs(model)
    area, rooms = int(frame.area.iloc[0]), int(frame.bedrooms.iloc[0])
    base = model.predict(frame)[0]
    price = model.predict(frame, adjustment)[0]
    with st.container(
        horizontal=True, vertical_alignment="center", horizontal_alignment="distribute"
    ):
        st.html('<h1 class="title">House price explorer</h1>', width="content")
        export = frame.assign(
            adjustment_percent=adjustment,
            base_inr=base,
            adjusted_inr=price,
            per_sq_ft_inr=price / area,
            model="linear-v1",
            usage="Demo only",
        )
        st.download_button(
            "Export CSV",
            export.to_csv(index=False, float_format="%.2f"),
            "valuation.csv",
            "text/csv",
            icon=":material/download:",
            on_click="ignore",
        )
    overview_tab, why, comparison, growth, map_tab, metrics = st.tabs(
        ["Overview", "Price drivers", "Compare", "Growth", "Map", "Model"],
        on_change="rerun",
        key="view",
    )
    if overview_tab.open:
        overview(data, image, area, rooms, base, price, adjustment)
    if why.open:
        with st.container(key="panel_drivers"):
            drivers(model, frame, base)
    if comparison.open:
        compare(model, frame, adjustment)
    if growth.open:
        growth_scenario(price)
    if map_tab.open:
        from location import show_map

        show_map(area, rooms, price)
    if metrics.open:
        evaluation(model.report)
    st.caption(
        "TrendHaus  /  Educational estimates in INR  ·  No live market feed or professional appraisal."
    )


if __name__ == "__main__":
    main()
