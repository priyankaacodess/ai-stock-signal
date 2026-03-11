from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
import streamlit.components.v1 as components

from src.data import fetch_price_data
from src.features import (
    FEATURE_COLUMNS,
    add_technical_features,
    latest_feature_row,
    training_dataset,
)
from src.model import predict_probability_up, train_model

st.set_page_config(page_title="AI Stock Signal Dashboard", layout="wide")


@st.cache_data(ttl=300)
def load_data(ticker: str, period: str) -> pd.DataFrame:
    return fetch_price_data(ticker=ticker, period=period, interval="1d")


def signal_from_probability(prob_up: float, buy_threshold: float, sell_threshold: float) -> str:
    if prob_up >= buy_threshold:
        return "BULLISH"
    if prob_up <= sell_threshold:
        return "BEARISH"
    return "NEUTRAL"


def build_price_figure(raw_df: pd.DataFrame, feature_df: pd.DataFrame) -> go.Figure:
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.04,
        row_heights=[0.75, 0.25],
        subplot_titles=("Price + Moving Averages", "Volume"),
    )

    fig.add_trace(
        go.Candlestick(
            x=raw_df.index,
            open=raw_df["Open"],
            high=raw_df["High"],
            low=raw_df["Low"],
            close=raw_df["Close"],
            name="OHLC",
        ),
        row=1,
        col=1,
    )

    fig.add_trace(
        go.Scatter(x=feature_df.index, y=feature_df["ma_5"], name="MA 5", line=dict(width=1.5)),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(x=feature_df.index, y=feature_df["ma_10"], name="MA 10", line=dict(width=1.5)),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(x=feature_df.index, y=feature_df["ma_20"], name="MA 20", line=dict(width=1.5)),
        row=1,
        col=1,
    )

    fig.add_trace(
        go.Bar(x=raw_df.index, y=raw_df["Volume"], name="Volume", opacity=0.5),
        row=2,
        col=1,
    )

    fig.update_layout(
        height=700,
        margin=dict(l=10, r=10, t=40, b=10),
        xaxis_rangeslider_visible=False,
        legend_orientation="h",
    )
    return fig


def build_probability_figure(
    score_df: pd.DataFrame, buy_threshold: float, sell_threshold: float
) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=score_df.index,
            y=score_df["prob_up"],
            mode="lines",
            name="P(up next day)",
            line=dict(width=2),
        )
    )

    fig.add_hline(y=buy_threshold, line_dash="dash", line_color="green")
    fig.add_hline(y=sell_threshold, line_dash="dash", line_color="red")

    fig.update_layout(
        title="Model Probability Signal",
        yaxis_title="Probability",
        xaxis_title="Date",
        yaxis=dict(range=[0, 1]),
        height=360,
        margin=dict(l=10, r=10, t=40, b=10),
    )
    return fig


def main() -> None:
    st.title("AI Stock Signal Dashboard")
    st.caption(
        "Live next-day movement probability using technical features + XGBoost retrained on each refresh."
    )

    with st.sidebar:
        st.header("Controls")
        ticker = st.text_input("Ticker", value="AAPL").upper().strip()
        period = st.selectbox("History", options=["1y", "2y", "3y", "5y", "10y"], index=2)
        buy_threshold = st.slider("Bullish threshold", min_value=0.50, max_value=0.80, value=0.55, step=0.01)
        sell_threshold = st.slider("Bearish threshold", min_value=0.20, max_value=0.50, value=0.45, step=0.01)

        auto_refresh = st.checkbox("Auto refresh", value=True)
        refresh_seconds = st.slider("Refresh every (sec)", min_value=30, max_value=600, value=120, step=30)

        st.caption("Data source: yfinance (daily candles)")

    if auto_refresh:
        components.html(
            f"""
            <script>
            setTimeout(function() {{
                window.parent.location.reload();
            }}, {refresh_seconds * 1000});
            </script>
            """,
            height=0,
        )

    if not ticker:
        st.warning("Enter a ticker to continue.")
        st.stop()

    try:
        with st.spinner("Loading market data and training model..."):
            raw_df = load_data(ticker=ticker, period=period)
            feature_df = add_technical_features(raw_df)
            train_df = training_dataset(feature_df)
            result = train_model(train_df, FEATURE_COLUMNS)
            latest_row = latest_feature_row(feature_df)[FEATURE_COLUMNS]
            latest_prob_up = predict_probability_up(result.model, latest_row)

            score_df = feature_df.dropna(subset=FEATURE_COLUMNS).copy()
            score_df["prob_up"] = result.model.predict_proba(score_df[FEATURE_COLUMNS])[:, 1]
    except Exception as err:  # noqa: BLE001
        st.error(f"Failed to build signal: {err}")
        st.stop()

    signal = signal_from_probability(latest_prob_up, buy_threshold=buy_threshold, sell_threshold=sell_threshold)
    signal_color = {"BULLISH": "green", "BEARISH": "red", "NEUTRAL": "orange"}[signal]

    last_date = raw_df.index[-1]
    last_close = raw_df["Close"].iloc[-1]

    if result.model_warning:
        st.warning(result.model_warning)

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("P(Next Day Up)", f"{latest_prob_up:.1%}")
    col2.metric("Live Signal", signal)
    col3.metric("Last Close", f"{last_close:,.2f}")
    col4.metric("Test Accuracy", f"{result.accuracy:.1%}")

    roc_text = "n/a (test set has one class)" if result.roc_auc is None else f"{result.roc_auc:.3f}"
    st.markdown(
        f"**Latest bar date:** {last_date:%Y-%m-%d}  |  "
        f"**Model:** {result.model_name}  |  "
        f"**ROC-AUC:** {roc_text}  |  "
        f"**Predicted Up Rate (test):** {result.test_predicted_up_rate:.1%}  |  "
        f"**Signal:** <span style='color:{signal_color};font-weight:700'>{signal}</span>",
        unsafe_allow_html=True,
    )

    st.plotly_chart(build_price_figure(raw_df=raw_df, feature_df=feature_df), use_container_width=True)

    recent_scores = score_df.tail(180)
    st.plotly_chart(
        build_probability_figure(
            score_df=recent_scores,
            buy_threshold=buy_threshold,
            sell_threshold=sell_threshold,
        ),
        use_container_width=True,
    )

    table_cols = [
        "Close",
        "Volume",
        "rsi_14",
        "macd",
        "volatility_10",
        "prob_up",
    ]
    st.subheader("Recent Feature + Signal Snapshot")
    st.dataframe(recent_scores[table_cols].tail(20).style.format({"prob_up": "{:.2%}"}), use_container_width=True)


if __name__ == "__main__":
    main()
