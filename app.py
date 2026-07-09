import math
import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from concurrent.futures import ThreadPoolExecutor, as_completed

# 1. Page Configuration
st.set_page_config(page_title="Valuation Discipline Engine", layout="wide")
st.title("🛡️ Valuation Discipline Master Matrix Engine")
st.subheader("Automated Multi-Layer Watchlist Screening & Cross-Asset Z-Scoring")

# 2. Structural Watchlist Mapping Matrix (Parsed from your Asset Architecture Diagram)
WATCHLIST_MATRIX = {
    "INFRA: Layer 1 - Hard Assets": ["TPL", "ICTEY"],
    "INFRA: Layer 2 - Grid & Utilities": ["LIN", "GEV", "ETN", "NVT", "CEG", "PWR", "CWCO"],
    "INFRA: Layer 3 - Tech-Adjacent": ["VRT", "BE"],
    "ENERGY & COMMODITY: Monetary Royalties": ["FNV", "WPM"],
    "ENERGY & COMMODITY: Baseload Energy": ["CCJ", "CNQ", "XOM"],
    "ENERGY & COMMODITY: Industrial Materials": ["FCX", "BHP", "NEM", "COP"],
    "AI/SEMIS: Layer 1 - Physical Monopolies": ["TSM", "ASML", "SHECY", "6920.T"],
    "AI/SEMIS: Layer 2 - Architecture & Robotics": ["AVGO", "CDNS", "QCOM", "FANUY", "8035.T", "SNPS"],
    "AI/SEMIS: Layer 3 - Velocity Applications": ["NOW", "PANW", "STX"],
    "EM: International / ADRs": ["TLK", "VALE", "CEO", "CSUAY"],
    "ADDITIONAL: Human Healthcare": ["NVO", "AZN", "ISRG", "TMO"],
    "ADDITIONAL: Water & Waste Infra": ["XYL", "ECL", "WM", "RSG"],
    "ADDITIONAL: Rail & Logistic": ["CNI", "CP", "UNP"],
    "ADDITIONAL: Cyber Security": ["FTNT", "CHKP", "CRWD", "ZS"],
    "ADDITIONAL: Core Cross-Sectors": ["ANET", "SU", "EQT", "CVX", "SCCO", "NUE", "PH", "CAT"]
}

# 3. Sidebar Parameters
st.sidebar.header("System Controls")
selected_layer = st.sidebar.selectbox("Select Target Portfolio Layer to Scan:", list(WATCHLIST_MATRIX.keys()))
lookback_years = st.sidebar.slider("Historical Lookback (Years)", 3, 10, 5)
z_threshold = st.sidebar.number_input("Z-Score Danger Threshold", value=2.0, step=0.1)

st.sidebar.header("Tactical Rolling Chart")
rolling_window = st.sidebar.slider("Rolling Window (Trading Days)", 60, 504, 252, step=21)

# Custom Single Ticker Overlay Override
st.sidebar.markdown("---")
custom_ticker = st.sidebar.text_input("Deep Dive Single Ticker Focus:", value="").upper().strip()

# 4. Fully Synchronized Core Quantitative Logic Framework (Matching Single-Ticker Splice Logic)
def get_single_ticker_valuation(ticker, years):
    try:
        stock = yf.Ticker(ticker)
        try:
            info = stock.info or {}
        except Exception:
            info = {}
            
        shares = stock.get_shares_full(start=pd.Timestamp.now() - pd.Timedelta(days=years * 365))
        history = stock.history(period=f"{years}y", interval="1d")

        if history.empty:
            return None, "No price history found."

        def find_revenue_row(fin_df):
            if fin_df is None or fin_df.empty: return None
            for candidate in ["Total Revenue", "TotalRevenue", "Revenue"]:
                if candidate in fin_df.index: return candidate
            return None

        def classify_frequency(series):
            if len(series) < 2: return None, None
            gaps_days = series.sort_index().index.to_series().diff().dt.days.dropna()
            if gaps_days.empty: return None, None
            median_gap = gaps_days.median()
            if median_gap <= 130: return "quarterly", 4
            elif median_gap <= 250: return "semi-annual", 2
            else: return "annual", 1

        # Multi-currency translation isolation step
        financial_currency = info.get("financialCurrency")
        price_currency = info.get("currency")
        fx_series = None
        
        if financial_currency and price_currency and financial_currency != price_currency:
            fx_symbol = f"{price_currency}{financial_currency}=X"
            try:
                fx_hist = yf.Ticker(fx_symbol).history(period=f"{years}y", interval="1d")["Close"]
                if not fx_hist.empty:
                    fx_hist.index = pd.to_datetime(fx_hist.index).tz_localize(None)
                    fx_series = fx_hist.sort_index().rename("FX_Rate").to_frame()
            except Exception:
                pass

        def apply_fx(series):
            if fx_series is None or series.empty: return series
            idx = pd.to_datetime(series.index).tz_localize(None)
            df_ = series.copy()
            df_.index = idx
            df_ = df_.sort_index().rename("Revenue_Raw").to_frame()
            df_ = pd.merge_asof(df_, fx_series, left_index=True, right_index=True, direction="backward")
            df_["FX_Rate"] = df_["FX_Rate"].bfill()
            if df_["FX_Rate"].isna().all(): return series
            return df_["Revenue_Raw"] / df_["FX_Rate"]

        # Build TTM Revenue Splicing Framework (Identical to main engine)
        quarterly = stock.quarterly_financials
        q_row = find_revenue_row(quarterly)
        rev_q = quarterly.loc[q_row].dropna() if q_row else pd.Series(dtype=float)
        rev_q = apply_fx(rev_q)
        q_freq, q_window = classify_frequency(rev_q)

        df_rev_q = pd.DataFrame()
        if q_freq and len(rev_q) >= q_window:
            df_rev_q = pd.DataFrame(rev_q).sort_index()
            df_rev_q.columns = ["Revenue_Period"]
            df_rev_q["Revenue_TTM"] = df_rev_q["Revenue_Period"].rolling(window=q_window).sum()
            df_rev_q = df_rev_q.dropna()

        annual = stock.financials
        a_row = find_revenue_row(annual)
        rev_a = annual.loc[a_row].dropna() if a_row else pd.Series(dtype=float)
        rev_a = apply_fx(rev_a)

        df_rev_a = pd.DataFrame()
        if len(rev_a) >= 1:
            df_rev_a = pd.DataFrame(rev_a).sort_index()
            df_rev_a.columns = ["Revenue_Period"]
            df_rev_a["Revenue_TTM"] = df_rev_a["Revenue_Period"]
            df_rev_a = df_rev_a.dropna()

        # Hybrid data splice assignment logic
        if df_rev_q.empty and df_rev_a.empty:
            return None, "No revenue data found."
        elif not df_rev_q.empty and not df_rev_a.empty:
            q_start = df_rev_q.index.min()
            older_annual = df_rev_a[df_rev_a.index < q_start]
            if not older_annual.empty:
                df_rev = pd.concat([older_annual[["Revenue_TTM"]], df_rev_q[["Revenue_TTM"]]]).sort_index()
            else:
                df_rev = df_rev_q[["Revenue_TTM"]]
        elif not df_rev_q.empty:
            df_rev = df_rev_q[["Revenue_TTM"]]
        else:
            df_rev = df_rev_a[["Revenue_TTM"]]

        df_rev = df_rev.dropna()
        df_daily = pd.DataFrame(history["Close"]).copy()
        df_daily.index = pd.to_datetime(df_daily.index).tz_localize(None)

        fallback_shares = info.get("sharesOutstanding")
        if shares is not None and not shares.empty:
            shares_series = shares.sort_index()
            shares_series.index = pd.to_datetime(shares_series.index).tz_localize(None)
            df_daily = pd.merge_asof(df_daily.sort_index(), shares_series.rename("Shares").to_frame().sort_index(), left_index=True, right_index=True, direction="backward")
            df_daily["Shares"] = df_daily["Shares"].fillna(fallback_shares)
        else:
            if not fallback_shares: return None, "No shares metadata data available."
            df_daily["Shares"] = fallback_shares

        df_daily["Market_Cap"] = df_daily["Close"] * df_daily["Shares"]
        df_rev_sorted = df_rev[["Revenue_TTM"]].sort_index()
        df_rev_sorted.index = pd.to_datetime(df_rev_sorted.index).tz_localize(None)

        df_daily = pd.merge_asof(df_daily.sort_index(), df_rev_sorted, left_index=True, right_index=True, direction="backward")
        df_daily["PS_Ratio"] = df_daily["Market_Cap"] / df_daily["Revenue_TTM"]
        df_daily = df_daily.replace([np.inf, -np.inf], np.nan).dropna(subset=["PS_Ratio"])

        if df_daily.empty: return None, "Valid P/S mapping trace failed."
        return df_daily, None
    except Exception as e:
        return None, str(e)

# 5. Multithreaded Batch Execution Core Engine Loop
def process_batch_layer(tickers, years):
    results = {}
    with ThreadPoolExecutor(max_workers=5) as executor:
        future_to_ticker = {executor.submit(get_single_ticker_valuation, t, years): t for t in tickers}
        for future in as_completed(future_to_ticker):
            ticker = future_to_ticker[future]
            try:
                df, err = future.result()
                if err is None and df is not None:
                    results[ticker] = df
            except Exception:
                pass
    return results

# 6. Main Execution Pipeline Flow
target_tickers = WATCHLIST_MATRIX[selected_layer]
st.info(f"🔄 Scanning and analyzing Layer: **{selected_layer}** containing tickers: {', '.join(target_tickers)}")

with st.spinner("Processing Matrix Valuation Trace Profiles..."):
    batch_data = process_batch_layer(target_tickers, lookback_years)

if batch_data:
    summary_records = []
    for ticker, df in batch_data.items():
        current_ps = df["PS_Ratio"].iloc[-1]
        mean_ps = df["PS_Ratio"].mean()
        std_ps = df["PS_Ratio"].std()
        
        if std_ps and not np.isnan(std_ps) and std_ps != 0:
            z_score = (current_ps - mean_ps) / std_ps
            
            # Allocation discipline routing logic rules
            if z_score >= z_threshold:
                status = "⚠️ NEVER BUY"
            elif z_score <= -z_threshold:
                status = "💎 Value Zone"
            else:
                status = "✅ Safe Zone"
                
            summary_records.append({
                "Asset Ticker": ticker,
                "Current P/S Multiple": round(current_ps, 2),
                "Historical Mean P/S": round(mean_ps, 2),
                "Standard Dev (σ)": round(std_ps, 2),
                "Structural Z-Score": round(z_score, 2),
                "Discipline Status Stance": status
            })

    # Convert Records into an Automatically Sorted Matrix DataFrame via Structural Z-Score (Lowest Z first = Downside Margin of Safety)
    matrix_df = pd.DataFrame(summary_records)
    if not matrix_df.empty:
        matrix_df = matrix_df.sort_values(by="Structural Z-Score", ascending=True).reset_index(drop=True)
        
        st.subheader(f"📊 Downside Matrix Summary Table: {selected_layer}")
        st.caption("Automatically structured and ranked by lowest Z-Score (Maximum relative downside value/margin of safety first).")
        
        # Color Code Rendering Styling Rule
        def style_discipline(val):
            if "NEVER BUY" in str(val): return 'background-color: #991b1b; color: white;'
            elif "Value Zone" in str(val): return 'background-color: #065f46; color: white;'
            return 'background-color: #1e293b; color: #cbd5e1;'

        st.dataframe(
            matrix_df.style.map(style_discipline, subset=["Discipline Status Stance"]),
            use_container_width=True
        )

        # 7. Focus Target Segment Deep Dive Graphical Analysis Framework
        st.markdown("---")
        focus_asset = custom_ticker if (custom_ticker in batch_data) else matrix_df["Asset Ticker"].iloc[0]
        
        st.subheader(f"🔍 Technical Asset Deep-Dive Focus View: **{focus_asset}**")
        focus_df = batch_data[focus_asset]
        
        f_current = focus_df["PS_Ratio"].iloc[-1]
        f_mean = focus_df["PS_Ratio"].mean()
        f_std = focus_df["PS_Ratio"].std()
        f_upper = f_mean + (z_threshold * f_std)
        f_lower = f_mean - (z_threshold * f_std)

        fig = go.Figure()
        fig.add_trace(go.Scatter(x=focus_df.index, y=focus_df["PS_Ratio"], name="Current P/S Trace Line", line=dict(color="white", width=2)))
        fig.add_trace(go.Scatter(x=focus_df.index, y=[f_mean]*len(focus_df), name="Historical Baseline Mean", line=dict(color="gray", dash="dash")))
        fig.add_trace(go.Scatter(x=focus_df.index, y=[f_upper]*len(focus_df), name=f"+{z_threshold}σ Danger Threshold", line=dict(color="red", dash="dot")))
        fig.add_trace(go.Scatter(x=focus_df.index, y=[f_lower]*len(focus_df), name=f"-{z_threshold}σ Value Boundary Margin", line=dict(color="green", dash="dot")))
        fig.update_layout(title=f"{focus_asset} Multi-Year Structural Valuation Bands", template="plotly_dark", xaxis_title="Timeline Date", yaxis_title="P/S Multiplier")
        st.plotly_chart(fig, use_container_width=True)

        # Real Skewness Histogram Distribution Alignment Check 
        fig_hist = px.histogram(focus_df, x="PS_Ratio", nbins=40, title=f"📊 {focus_asset} Symmetrical Skewness Real-World Profile Map", template="plotly_dark")
        fig_hist.add_vline(x=f_current, line_color="cyan", line_width=3, annotation_text="Today's Current Valuation Spot Location")
        fig_hist.add_vline(x=f_mean, line_color="gray", line_dash="dash", annotation_text="Mean")
        st.plotly_chart(fig_hist, use_container_width=True)
    else:
        st.warning("Insufficient structural tracking variance found within this block layer slice matrix execution loop.")
else:
    st.error("Engine failed to resolve matrix data queries for this selective asset block architecture.")
