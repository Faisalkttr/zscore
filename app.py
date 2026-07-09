import math
import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objects as go

# set_page_config must be the FIRST Streamlit command, called exactly once.
st.set_page_config(page_title="Valuation Discipline Engine", layout="wide")
st.title("🛡️ Valuation Discipline Screening Engine")
st.subheader("Visualizing Standard Deviation Valuation Bands")

# 1. Dynamic User Input for Any Stock
ticker_input = st.text_input(
    "Enter Ticker Symbol (e.g., NVDA, ASML, PANW, CEG):", value="PANW"
).upper().strip()

# 2. Sidebar Parameters
st.sidebar.header("Parameters")
lookback_years = st.sidebar.slider("Historical Lookback (Years)", 3, 10, 5)
z_threshold = st.sidebar.number_input("Z-Score Danger Threshold", value=2.0, step=0.1)

st.sidebar.header("Tactical Z-Score")
rolling_window = st.sidebar.slider(
    "Rolling Window (Trading Days)", min_value=60, max_value=504, value=252, step=21,
    help="Window used for the bias-free, time-series z-score chart. 252 ≈ 1 trading year."
)
show_causal = st.sidebar.checkbox(
    "Also show Expanding (Causal) Z-Score",
    value=False,
    help="Uses only data available up to each date — no lookahead bias, but noisy early in the history."
)


@st.cache_data(ttl=86400)
def get_valuation_data(ticker, years):
    try:
        stock = yf.Ticker(ticker)
        financials = stock.quarterly_financials
        shares = stock.get_shares_full(
            start=pd.Timestamp.now() - pd.Timedelta(days=years * 365)
        )
        history = stock.history(period=f"{years}y", interval="1d")

        if financials is None or financials.empty or history.empty:
            return None, "No historical financial data found for this ticker."

        # Revenue row label can vary across yfinance versions/tickers.
        revenue_row = None
        for candidate in ["Total Revenue", "TotalRevenue", "Revenue"]:
            if candidate in financials.index:
                revenue_row = candidate
                break
        if revenue_row is None:
            return None, "Could not locate a revenue line item for this ticker."

        rev_data = financials.loc[revenue_row].dropna()
        if rev_data.empty:
            return None, "Revenue data is empty for this ticker."

        df_rev = pd.DataFrame(rev_data).sort_index()
        df_rev.columns = ["Total Revenue"]
        df_rev["Revenue_TTM"] = df_rev["Total Revenue"].rolling(window=4).sum()
        df_rev = df_rev.dropna()

        if df_rev.empty:
            return None, "Not enough quarters to compute a TTM revenue figure (need 4+)."

        df_daily = pd.DataFrame(history["Close"]).copy()

        # Build a time-varying share count series instead of applying a single
        # static figure across the whole history, so market cap reflects
        # actual dilution/buybacks over time.
        if shares is not None and not shares.empty:
            shares_series = shares.sort_index()
            shares_series.index = pd.to_datetime(shares_series.index)
            if shares_series.index.tz is not None:
                shares_series.index = shares_series.index.tz_localize(None)
            if df_daily.index.tz is not None:
                df_daily.index = df_daily.index.tz_localize(None)

            df_daily = pd.merge_asof(
                df_daily.sort_index(),
                shares_series.rename("Shares").to_frame().sort_index(),
                left_index=True,
                right_index=True,
                direction="backward",
            )
            # Fall back to sharesOutstanding for any leading rows with no match yet.
            fallback_shares = stock.info.get("sharesOutstanding")
            df_daily["Shares"] = df_daily["Shares"].fillna(fallback_shares)
        else:
            fallback_shares = stock.info.get("sharesOutstanding")
            if not fallback_shares:
                return None, "Could not retrieve share data to calculate market cap."
            df_daily["Shares"] = fallback_shares

        if df_daily["Shares"].isna().all():
            return None, "Could not retrieve share data to calculate market cap."

        df_daily["Market_Cap"] = df_daily["Close"] * df_daily["Shares"]

        # Vectorized as-of join of TTM revenue onto each trading day,
        # replacing the slow row-by-row Python loop.
        df_rev_sorted = df_rev[["Revenue_TTM"]].sort_index()
        df_rev_sorted.index = pd.to_datetime(df_rev_sorted.index)
        if df_rev_sorted.index.tz is not None:
            df_rev_sorted.index = df_rev_sorted.index.tz_localize(None)

        df_daily = pd.merge_asof(
            df_daily.sort_index(),
            df_rev_sorted,
            left_index=True,
            right_index=True,
            direction="backward",
        )

        df_daily["PS_Ratio"] = df_daily["Market_Cap"] / df_daily["Revenue_TTM"]
        df_daily = df_daily.replace([np.inf, -np.inf], np.nan).dropna(subset=["PS_Ratio"])

        if df_daily.empty:
            return None, "Could not compute a valid P/S history for this ticker."

        return df_daily, None
    except Exception as e:
        return None, f"{type(e).__name__}: {e}"


if ticker_input:
    with st.spinner(f"Analyzing {ticker_input}..."):
        df_data, error = get_valuation_data(ticker_input, lookback_years)

        if error:
            st.error(f"Error fetching {ticker_input}: {error}")
        elif df_data is not None and not df_data.empty:
            # Calculations
            current_ps = df_data["PS_Ratio"].iloc[-1]
            mean_ps = df_data["PS_Ratio"].mean()
            std_ps = df_data["PS_Ratio"].std()

            if not std_ps or np.isnan(std_ps) or std_ps == 0:
                st.warning(
                    "Not enough variation in historical P/S data to compute a "
                    "reliable z-score for this ticker."
                )
            else:
                z_score = (current_ps - mean_ps) / std_ps
                upper_band = mean_ps + (z_threshold * std_ps)
                lower_band = mean_ps - (z_threshold * std_ps)

                st.caption(
                    "**Structural Z-score** — a snapshot: today's P/S vs. the mean/std of the "
                    "*entire* lookback window. Valid only as a current reading. It is NOT plotted "
                    "as a historical line below, because doing so would let future data leak into "
                    "the judgment of past dates (lookahead bias)."
                )

                # Metric Columns
                col1, col2, col3, col4 = st.columns(4)
                col1.metric("Current P/S", f"{current_ps:.2f}")
                col2.metric("Historical Mean", f"{mean_ps:.2f}")
                col3.metric("Z-Score", f"{z_score:.2f}")

                if z_score >= z_threshold:
                    col4.error("⚠️ NEVER BUY")
                    # Upper-tail percentage under a normal-distribution assumption.
                    # Illustrative only — real P/S distributions are often right-skewed.
                    upper_tail_pct = 50 * (1 - math.erf(z_threshold / math.sqrt(2)))
                    st.error(
                        f"**Discipline Alert:** {ticker_input} is trading at "
                        f"**{z_score:.2f}σ** above its historical average. Under a normal-distribution "
                        f"assumption, that's roughly the top {upper_tail_pct:.1f}% tail of its valuation "
                        f"history (illustrative, not exact)."
                    )
                elif z_score <= -z_threshold:
                    col4.info("💎 Value Zone")
                    st.info(
                        f"**Potential Opportunity:** {ticker_input} is trading at "
                        f"**{z_score:.2f}σ** below its historical average, in the "
                        f"cheap tail of its valuation history."
                    )
                else:
                    col4.success("✅ Safe Zone")
                    st.success(
                        f"{ticker_input} is trading within an acceptable valuation "
                        f"range relative to its history."
                    )

                # Interactive Plotly Chart
                fig = go.Figure()
                fig.add_trace(go.Scatter(
                    x=df_data.index, y=df_data["PS_Ratio"], name="Current P/S",
                    line=dict(color="white", width=2)
                ))
                fig.add_trace(go.Scatter(
                    x=df_data.index, y=[mean_ps] * len(df_data), name="Mean",
                    line=dict(color="gray", dash="dash")
                ))
                fig.add_trace(go.Scatter(
                    x=df_data.index, y=[upper_band] * len(df_data),
                    name=f"+{z_threshold}σ Danger Band", line=dict(color="red", dash="dot")
                ))
                fig.add_trace(go.Scatter(
                    x=df_data.index, y=[lower_band] * len(df_data),
                    name=f"-{z_threshold}σ Value Band", line=dict(color="green", dash="dot")
                ))

                fig.update_layout(
                    title=f"{ticker_input} Historical Price-to-Sales & Standard Deviation Bands",
                    xaxis_title="Date",
                    yaxis_title="P/S Multiple",
                    template="plotly_dark",
                    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
                )
                st.plotly_chart(fig, use_container_width=True)

                # ---------------------------------------------------------------
                # Tactical (rolling) and optional causal (expanding) z-scores.
                # Both use only data available up to each date, so — unlike the
                # full-period structural z-score above — they are safe to plot
                # as a historical time series without lookahead bias.
                # ---------------------------------------------------------------
                st.markdown("---")
                st.subheader("Tactical Z-Score (Rolling, Bias-Free Time Series)")
                st.caption(
                    f"Each point uses only the trailing {rolling_window} trading days of P/S "
                    "history — no information from the future leaks into past readings, so this "
                    "line is valid for spotting historical extremes, not just today's."
                )

                df_ts = df_data.copy()
                roll_mean = df_ts["PS_Ratio"].rolling(rolling_window).mean()
                roll_std = df_ts["PS_Ratio"].rolling(rolling_window).std()
                df_ts["Z_tactical"] = (df_ts["PS_Ratio"] - roll_mean) / roll_std

                if show_causal:
                    # Expanding window: mean/std computed only from data up to and
                    # including each date. min_periods avoids wild early-history noise.
                    min_periods = max(30, rolling_window // 4)
                    exp_mean = df_ts["PS_Ratio"].expanding(min_periods=min_periods).mean()
                    exp_std = df_ts["PS_Ratio"].expanding(min_periods=min_periods).std()
                    df_ts["Z_causal"] = (df_ts["PS_Ratio"] - exp_mean) / exp_std

                df_ts = df_ts.replace([np.inf, -np.inf], np.nan)
                df_ts_plot = df_ts.dropna(subset=["Z_tactical"])

                if df_ts_plot.empty:
                    st.warning(
                        f"Not enough history to compute a {rolling_window}-day rolling z-score. "
                        "Try a shorter window or a longer lookback."
                    )
                else:
                    latest_tactical_z = df_ts_plot["Z_tactical"].iloc[-1]
                    tcol1, tcol2 = st.columns(2)
                    tcol1.metric("Current Tactical Z", f"{latest_tactical_z:.2f}")
                    if show_causal and not df_ts["Z_causal"].dropna().empty:
                        latest_causal_z = df_ts["Z_causal"].dropna().iloc[-1]
                        tcol2.metric("Current Causal Z", f"{latest_causal_z:.2f}")

                    fig2 = go.Figure()
                    fig2.add_trace(go.Scatter(
                        x=df_ts_plot.index, y=df_ts_plot["Z_tactical"],
                        name=f"Tactical Z ({rolling_window}d rolling)",
                        line=dict(color="cyan", width=2)
                    ))

                    if show_causal:
                        df_causal_plot = df_ts.dropna(subset=["Z_causal"])
                        if not df_causal_plot.empty:
                            fig2.add_trace(go.Scatter(
                                x=df_causal_plot.index, y=df_causal_plot["Z_causal"],
                                name="Causal Z (expanding)",
                                line=dict(color="orange", width=1.5, dash="dot")
                            ))

                    fig2.add_hline(y=z_threshold, line=dict(color="red", dash="dot"),
                                    annotation_text=f"+{z_threshold}σ")
                    fig2.add_hline(y=-z_threshold, line=dict(color="green", dash="dot"),
                                    annotation_text=f"-{z_threshold}σ")
                    fig2.add_hline(y=0, line=dict(color="gray", dash="dash"))

                    fig2.update_layout(
                        title=f"{ticker_input} Z-Score Time Series (Bias-Free)",
                        xaxis_title="Date",
                        yaxis_title="Z-Score",
                        template="plotly_dark",
                        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
                    )
                    st.plotly_chart(fig2, use_container_width=True)

                    st.caption(
                        "Interpretation: sustained readings above +σ or below -σ on this chart "
                        "are genuine historical extremes relative to what was knowable at the "
                        "time — unlike a chart of the full-period z-score, which would be smoothed "
                        "out by data that didn't exist yet."
                    )
