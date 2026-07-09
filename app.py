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
        shares = stock.get_shares_full(
            start=pd.Timestamp.now() - pd.Timedelta(days=years * 365)
        )
        history = stock.history(period=f"{years}y", interval="1d")

        if history.empty:
            return None, "No price history found for this ticker.", None, None

        def find_revenue_row(fin_df):
            if fin_df is None or fin_df.empty:
                return None
            for candidate in ["Total Revenue", "TotalRevenue", "Revenue"]:
                if candidate in fin_df.index:
                    return candidate
            return None

        def classify_frequency(series):
            """Classify reporting cadence by MEDIAN DATE SPACING, not row count —
            a semi-annual reporter with 2+ years of history can have 4+ rows and
            must not be mistaken for a quarterly reporter (that would sum two
            years of revenue into a 'TTM' figure)."""
            if len(series) < 2:
                return None, None
            gaps_days = series.sort_index().index.to_series().diff().dt.days.dropna()
            if gaps_days.empty:
                return None, None
            median_gap = gaps_days.median()
            if median_gap <= 130:
                return "quarterly", 4
            elif median_gap <= 250:
                return "semi-annual", 2
            else:
                return "annual", 1

        # --- Build TTM candidates from BOTH quarterly and annual data, then
        # pick whichever gives the EARLIEST starting date. Yahoo's free data
        # typically caps quarterly_financials at ~4-5 trailing quarters
        # regardless of the ticker's real history — with a window=4 rolling
        # sum, that can collapse to a single valid TTM point (dated at the
        # most recent quarter), leaving almost no historical coverage even
        # for well-covered US tickers. Annual filings usually reach further
        # back, so comparing actual coverage (not just row count) avoids
        # silently picking the source that gives you the least history.
        candidates = []  # list of (report_freq, window, df_rev)

        quarterly = stock.quarterly_financials
        q_row = find_revenue_row(quarterly)
        rev_q = quarterly.loc[q_row].dropna() if q_row else pd.Series(dtype=float)
        q_freq, q_window = classify_frequency(rev_q)
        if q_freq and len(rev_q) >= q_window:
            df_rev_q = pd.DataFrame(rev_q).sort_index()
            df_rev_q.columns = ["Revenue_Period"]
            df_rev_q["Revenue_TTM"] = df_rev_q["Revenue_Period"].rolling(window=q_window).sum()
            df_rev_q = df_rev_q.dropna()
            if not df_rev_q.empty:
                candidates.append((q_freq, q_window, df_rev_q))

        annual = stock.financials
        a_row = find_revenue_row(annual)
        rev_a = annual.loc[a_row].dropna() if a_row else pd.Series(dtype=float)
        if len(rev_a) >= 1:
            df_rev_a = pd.DataFrame(rev_a).sort_index()
            df_rev_a.columns = ["Revenue_Period"]
            df_rev_a["Revenue_TTM"] = df_rev_a["Revenue_Period"]  # already annual
            df_rev_a = df_rev_a.dropna()
            if not df_rev_a.empty:
                candidates.append(("annual", 1, df_rev_a))

        if not candidates:
            return None, (
                "Not enough financial history to compute revenue on any basis "
                "(quarterly, semi-annual, or annual) for this ticker."
            ), None, None

        # Pick the candidate with the earliest starting date -> most coverage.
        report_freq, window, df_rev_raw = min(candidates, key=lambda c: c[2].index.min())
        rev_data = df_rev_raw["Revenue_Period"]  # re-derive raw (pre-conversion) series

        # --- Currency mismatch check ---
        # Foreign ADRs (e.g. TLK, an Indonesian ADR priced in USD) often report
        # financials in the local reporting currency while the price series is
        # in a different currency. Left unconverted, Market_Cap / Revenue comes
        # out tiny and meaningless. Convert revenue into the price's currency
        # using historical FX rates, aligned to each report date.
        fx_note = None
        try:
            info = stock.info or {}
        except Exception:
            info = {}
        financial_currency = info.get("financialCurrency")
        price_currency = info.get("currency")

        if financial_currency and price_currency and financial_currency != price_currency:
            fx_symbol = f"{price_currency}{financial_currency}=X"
            try:
                fx_hist = yf.Ticker(fx_symbol).history(period=f"{years}y", interval="1d")["Close"]
            except Exception:
                fx_hist = pd.Series(dtype=float)

            if fx_hist is not None and not fx_hist.empty:
                fx_hist.index = pd.to_datetime(fx_hist.index)
                if fx_hist.index.tz is not None:
                    fx_hist.index = fx_hist.index.tz_localize(None)
                fx_series = fx_hist.sort_index().rename("FX_Rate").to_frame()

                rev_idx = pd.to_datetime(rev_data.index)
                if rev_idx.tz is not None:
                    rev_idx = rev_idx.tz_localize(None)
                rev_df = rev_data.copy()
                rev_df.index = rev_idx
                rev_df = rev_df.sort_index().rename("Revenue_Raw").to_frame()

                rev_df = pd.merge_asof(
                    rev_df, fx_series, left_index=True, right_index=True, direction="backward"
                )
                rev_df["FX_Rate"] = rev_df["FX_Rate"].bfill()

                if rev_df["FX_Rate"].isna().all():
                    fx_note = (
                        f"⚠️ Could not fetch an FX rate ({fx_symbol}) to reconcile "
                        f"revenue ({financial_currency}) with price ({price_currency}). "
                        f"Ratios below may be distorted by currency mismatch."
                    )
                else:
                    # fx_symbol quotes financial_currency per 1 unit of price_currency,
                    # so dividing converts revenue into price_currency.
                    rev_data = rev_df["Revenue_Raw"] / rev_df["FX_Rate"]
                    fx_note = (
                        f"Converted revenue from {financial_currency} to {price_currency} "
                        f"using historical {fx_symbol} rates."
                    )
            else:
                fx_note = (
                    f"⚠️ Revenue is reported in {financial_currency} but price is in "
                    f"{price_currency}, and an FX rate ({fx_symbol}) could not be fetched. "
                    f"Ratios below may be distorted by currency mismatch."
                )

        df_rev = pd.DataFrame(rev_data).sort_index()
        df_rev.columns = ["Revenue_Period"]
        df_rev["Revenue_TTM"] = df_rev["Revenue_Period"].rolling(window=window).sum()
        df_rev = df_rev.dropna()

        if df_rev.empty:
            return None, (
                f"Detected {report_freq} reporting but not enough periods to build a "
                f"trailing-twelve-month figure (need {window}+)."
            ), None, None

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
                return None, "Could not retrieve share data to calculate market cap.", None, None
            df_daily["Shares"] = fallback_shares

        if df_daily["Shares"].isna().all():
            return None, "Could not retrieve share data to calculate market cap.", None, None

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
            return None, "Could not compute a valid P/S history for this ticker.", None, None

        return df_daily, None, report_freq, fx_note
    except Exception as e:
        return None, f"{type(e).__name__}: {e}", None, None


if ticker_input:
    with st.spinner(f"Analyzing {ticker_input}..."):
        df_data, error, report_freq, fx_note = get_valuation_data(ticker_input, lookback_years)

        if error:
            st.error(f"Error fetching {ticker_input}: {error}")
        elif df_data is not None and not df_data.empty:
            if report_freq and report_freq != "quarterly":
                st.info(
                    f"ℹ️ {ticker_input} does not report quarterly. Falling back to "
                    f"**{report_freq}** revenue figures to build the trailing-twelve-month "
                    f"P/S ratio — expect a steppier (less smooth) revenue curve than for "
                    f"quarterly reporters."
                )
            if fx_note:
                if fx_note.startswith("⚠️"):
                    st.warning(fx_note)
                else:
                    st.info(f"💱 {fx_note}")
            # Calculations
            st.caption(
                f"📊 {len(df_data)} valid daily data point(s) found for {ticker_input} after "
                f"aligning price, share count, and revenue history."
            )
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
                def fmt_ratio(x):
                    # Adaptive precision: values that would round to 0.00 at 2dp
                    # still get shown meaningfully, rather than looking like zero.
                    if x == 0:
                        return "0.00"
                    return f"{x:.2f}" if abs(x) >= 0.01 else f"{x:.6f}"

                col1.metric("Current P/S", fmt_ratio(current_ps))
                col2.metric("Historical Mean", fmt_ratio(mean_ps))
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
                    available_rows = len(df_ts)
                    suggested_window = max(20, (available_rows // 21) * 21) if available_rows > 20 else available_rows
                    st.warning(
                        f"⚠️ Not enough usable P/S history to compute a {rolling_window}-day "
                        f"rolling z-score. You have **{available_rows} valid daily data point(s)** "
                        f"for {ticker_input} (after aligning price, shares, and revenue), which is "
                        f"fewer than the {rolling_window}-day window requires.\n\n"
                        f"This is usually because {ticker_input} reports revenue "
                        f"{'on a ' + report_freq + ' basis' if report_freq else 'infrequently'}, "
                        f"and/or the FX history used to convert currencies doesn't reach as far "
                        f"back as the price history — both shrink the usable overlap. "
                        f"Try a window of **{suggested_window} days or less** in the sidebar."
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
