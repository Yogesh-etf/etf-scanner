import numpy as np
import pandas as pd
import yfinance as yf
import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# ==============================================================================
# 1. PAGE CONFIG & MOBILE-FRIENDLY COMPACT CSS
# ==============================================================================
st.set_page_config(page_title="M1 ETF Scanner", layout="wide", initial_sidebar_state="collapsed")

st.markdown("""
    <style>
        .block-container {
            padding-top: 1.1rem !important;
            padding-bottom: 1.5rem !important;
            padding-left: 0.8rem !important;
            padding-right: 0.8rem !important;
        }
        .mobile-header {
            font-size: 1.32rem;
            font-weight: 700;
            margin-bottom: 0.15rem;
            line-height: 1.3;
        }
        .mobile-sub {
            font-size: 0.82rem;
            color: #6b7280;
            margin-bottom: 0.75rem;
        }
    </style>
    <div class="mobile-header">📊 M1 Weekly ETF Scanner</div>
    <div class="mobile-sub">Weekly 20 EMA + RSI + Rising Mansfield RS (Mobile Ready)</div>
""", unsafe_allow_html=True)

BENCHMARK = "^CRSLDX"  # Nifty 500

ETF_UNIVERSE = {
    "MOREALTY.NS": "Equity",
    "PSUBNKBEES.NS": "Equity",
    "ITBEES.NS": "Equity",
    "PHARMABEES.NS": "Equity",
    "MODEFENCE.NS": "Equity",
    "GOLDBEES.NS": "Commodity",
    "HDFCSML250.NS": "Equity",
    "AUTOBEES.NS": "Equity",
    "JUNIORBEES.NS": "Equity",
    "MIDCAPIETF.NS": "Equity",
    "MOM30IETF.NS": "Equity",
    "VAL30IETF.NS": "Equity",
    "METALIETF.NS": "Equity",
    "CPSEETF.NS": "Equity",
    "COMMOIETF.NS": "Equity",
    "SILVERBEES.NS": "Commodity"
}

# ==============================================================================
# 2. TOP CONTROLS: REFRESH + ACTIVE FILTERS + PORTFOLIO SETTINGS (MOBILE 1-TAP)
# ==============================================================================
top_col1, top_col2 = st.columns([1, 1])
with top_col1:
    if st.button("🔄 Refresh Data", use_container_width=True):
        st.cache_data.clear()
        st.rerun()

with st.expander("🎛️ Active Entry Filters (On / Off)", expanded=False):
    f_col1, f_col2 = st.columns(2)
    with f_col1:
        use_ema20 = st.checkbox("LTP > Weekly 20 EMA", value=True)
        use_rsi_min = st.checkbox("Weekly RSI >= 60", value=True)
        use_rsi_max = st.checkbox("Weekly RSI <= 75 (Cap)", value=True)
    with f_col2:
        use_mrs_pos = st.checkbox("Mansfield RS > 0", value=True)
        use_rs_vel = st.checkbox("4W RS Change > 0 (Rising)", value=True)

with st.expander("💼 Capital & Slot Calculator", expanded=False):
    p_col1, p_col2, p_col3 = st.columns(3)
    with p_col1:
        total_capital = st.number_input("Capital (₹)", min_value=50000, value=1000000, step=50000)
    with p_col2:
        max_slots = st.number_input("Max Slots", min_value=2, max_value=8, value=4)
    with p_col3:
        open_slots = st.number_input("Empty Slots", min_value=0, max_value=8, value=1)
    per_slot_amt = total_capital / max_slots
    st.caption(f"Per Slot Budget: **₹{per_slot_amt:,.0f}** ({100/max_slots:.1f}%)")

# ==============================================================================
# 3. DATA FETCHING & TRADINGVIEW WILDER RSI(14)
# ==============================================================================
def calculate_tv_wilder_rsi(series, period=14):
    clean = series.dropna()
    if len(clean) <= period + 1:
        return pd.Series(index=series.index, data=np.nan)
    delta = clean.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = pd.Series(index=clean.index, dtype=float)
    avg_loss = pd.Series(index=clean.index, dtype=float)
    avg_gain.iloc[period] = gain.iloc[1:period+1].mean()
    avg_loss.iloc[period] = loss.iloc[1:period+1].mean()
    for i in range(period + 1, len(clean)):
        avg_gain.iloc[i] = (avg_gain.iloc[i-1] * (period - 1) + gain.iloc[i]) / period
        avg_loss.iloc[i] = (avg_loss.iloc[i-1] * (period - 1) + loss.iloc[i]) / period
    rsi = pd.Series(index=clean.index, dtype=float)
    for idx in range(period, len(clean)):
        al, ag = avg_loss.iloc[idx], avg_gain.iloc[idx]
        rsi.iloc[idx] = 100.0 if al == 0 else 100.0 - (100.0 / (1.0 + (ag / al)))
    return rsi.reindex(series.index)

@st.cache_data(ttl=900)
def fetch_market_data():
    tickers = list(ETF_UNIVERSE.keys()) + [BENCHMARK]
    raw = yf.download(tickers, period="2y", interval="1d", auto_adjust=False, progress=False)

    d_open = raw["Open"].ffill()
    d_high = raw["High"].ffill()
    d_low = raw["Low"].ffill()
    d_close = raw["Close"].ffill()

    w_open = d_open.resample("W-FRI").first()
    w_high = d_high.resample("W-FRI").max()
    w_low = d_low.resample("W-FRI").min()
    w_close = d_close.resample("W-FRI").last()

    bench_w = w_close[BENCHMARK].ffill()
    metrics_list = []
    weekly_charts = {}

    for ticker, asset_type in ETF_UNIVERSE.items():
        if ticker not in d_close.columns or d_close[ticker].dropna().empty:
            continue

        s_daily = d_close[ticker].dropna()
        ltp = float(s_daily.iloc[-1])
        prev_day = float(s_daily.iloc[-2]) if len(s_daily) >= 2 else ltp
        day_chg_pct = ((ltp - prev_day) / prev_day) * 100.0

        high_52w = float(d_high[ticker].dropna().tail(252).max())
        dist_52w_pct = ((ltp - high_52w) / high_52w) * 100.0

        s_w = w_close[ticker].dropna()
        if len(s_w) < 25:
            continue

        ema20_s = s_w.ewm(span=20, adjust=False).mean()
        rsi_s = calculate_tv_wilder_rsi(s_w, 14)

        ema20_now = float(ema20_s.iloc[-1])
        rsi_now = float(rsi_s.iloc[-1])

        rp = s_w / bench_w.reindex(s_w.index).ffill()
        rp_sma52 = rp.rolling(52, min_periods=20).mean()
        mrs_s = ((rp / rp_sma52) - 1.0) * 100.0

        mrs_now = float(mrs_s.iloc[-1])
        mrs_4w_ago = float(mrs_s.iloc[-5]) if len(mrs_s) >= 5 else mrs_now
        rs_vel_4w = mrs_now - mrs_4w_ago

        sym_clean = ticker.replace(".NS", "")
        metrics_list.append({
            "ETF": sym_clean,
            "Type": asset_type,
            "LTP": round(ltp, 2),
            "Chg%": round(day_chg_pct, 2),
            "52W%": round(dist_52w_pct, 2),
            "EMA20": round(ema20_now, 2),
            "RSI": round(rsi_now, 2),
            "MRS": round(mrs_now, 2),
            "RS 4W": round(rs_vel_4w, 2)
        })

        weekly_charts[sym_clean] = pd.DataFrame({
            "Open": w_open[ticker],
            "High": w_high[ticker],
            "Low": w_low[ticker],
            "Close": w_close[ticker],
            "EMA20": ema20_s,
            "RSI": rsi_s
        }).dropna().tail(55)

    return pd.DataFrame(metrics_list), weekly_charts

# ==============================================================================
# 4. APPLY DYNAMIC USER FILTERS & BUILD TABLE
# ==============================================================================
with st.spinner("Loading live ETF data..."):
    base_df, charts_dict = fetch_market_data()

actions = []
scores = []
qtys = []
sort_groups = []

for _, r in base_df.iterrows():
    ltp = r["LTP"]
    ema20 = r["EMA20"]
    rsi = r["RSI"]
    mrs = r["MRS"]
    rs_4w = r["RS 4W"]

    # Check active toggle conditions
    cond_ema = (ltp > ema20) if use_ema20 else True
    cond_rsi_min = (rsi >= 60.0) if use_rsi_min else True
    cond_rsi_max = (rsi <= 75.0) if use_rsi_max else True
    cond_mrs = (mrs > 0.0) if use_mrs_pos else True
    cond_vel = (rs_4w > 0.0) if use_rs_vel else True

    if ltp < ema20:
        actions.append("🔴 Exit")
        scores.append(0.0)
        qtys.append(0)
        sort_groups.append(4)
    elif cond_ema and cond_rsi_min and cond_rsi_max and cond_mrs and cond_vel:
        actions.append("🟢 Buy")
        sc = round(rsi + (2.0 * max(0.0, rs_4w)), 1)
        scores.append(sc)
        qtys.append(int(per_slot_amt // ltp))
        sort_groups.append(1)
    elif cond_ema and cond_rsi_min and cond_rsi_max and (not cond_mrs or not cond_vel):
        actions.append("🟡 Watch RS")
        scores.append(round(rsi, 1))
        qtys.append(0)
        sort_groups.append(2)
    elif rsi >= 56.0:
        actions.append("🔵 Hold")
        scores.append(round(rsi, 1))
        qtys.append(0)
        sort_groups.append(3)
    else:
        actions.append("🟠 Near Exit")
        scores.append(round(rsi, 1))
        qtys.append(0)
        sort_groups.append(3)

display_df = base_df.copy()
display_df["Action"] = actions
display_df["Score"] = scores
display_df["Qty"] = qtys
display_df["_grp"] = sort_groups

# Reorder columns so Action & key numbers appear right next to frozen ETF column on mobile
col_order = ["ETF", "Action", "LTP", "RSI", "EMA20", "MRS", "RS 4W", "Score", "Qty", "Chg%", "52W%", "Type"]
display_df = (
    display_df.sort_values(by=["_grp", "Score", "RSI"], ascending=[True, False, False])[col_order]
    .reset_index(drop=True)
)

# ==============================================================================
# 5. ACTION SUMMARY & PINNED-COLUMN MOBILE TABLE
# ==============================================================================
fresh_buys = display_df[display_df["Action"] == "🟢 Buy"]
exit_list = display_df[display_df["Action"] == "🔴 Exit"]

m1, m2, m3 = st.columns(3)
m1.metric("🟢 Buy Signals", len(fresh_buys))
m2.metric("🔴 Exit Signals", len(exit_list))
m3.metric("Top Pick", fresh_buys.iloc[0]["ETF"] if not fresh_buys.empty else "LIQUIDCASE")

if not fresh_buys.empty and open_slots > 0:
    picks = fresh_buys.head(open_slots)
    msg = " | ".join([f"**{row['ETF']}** ({row['Qty']} Qty @ ₹{row['LTP']})" for _, row in picks.iterrows()])
    st.success(f"🎯 **Buy ({open_slots} Slot):** {msg}")
elif fresh_buys.empty and open_slots > 0:
    st.info("⏳ No ETF matches active filters. Park empty slot cash in **LIQUIDCASE**.")

# Frozen 'ETF' column using pinned=True
st.dataframe(
    display_df,
    use_container_width=True,
    hide_index=True,
    height=590,
    column_config={
        "ETF": st.column_config.TextColumn("ETF", pinned=True, width="small"),
        "Action": st.column_config.TextColumn("Action", width="small"),
        "LTP": st.column_config.NumberColumn("LTP", format="%.2f", width="small"),
        "RSI": st.column_config.NumberColumn("RSI", format="%.1f", width="small"),
        "EMA20": st.column_config.NumberColumn("EMA20", format="%.2f", width="small"),
        "MRS": st.column_config.NumberColumn("Mansfield RS", format="%.2f", width="small"),
        "RS 4W": st.column_config.NumberColumn("RS 4W Chg", format="%+.2f", width="small"),
        "Score": st.column_config.NumberColumn("Score", format="%.1f", width="small"),
        "Qty": st.column_config.NumberColumn("Qty", format="%d", width="small"),
        "Chg%": st.column_config.NumberColumn("Chg%", format="%+.2f%%", width="small"),
        "52W%": st.column_config.NumberColumn("52W%", format="%.1f%%", width="small"),
        "Type": st.column_config.TextColumn("Type", width="small")
    }
)

# ==============================================================================
# 6. WEEKLY CHART INSPECTOR
# ==============================================================================
st.markdown("#### 📈 Weekly Chart Check")
selected_etf = st.selectbox("Select ETF:", options=display_df["ETF"].tolist(), label_visibility="collapsed")

if selected_etf in charts_dict:
    cdf = charts_dict[selected_etf]
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.06, row_heights=[0.72, 0.28])
    fig.add_trace(go.Candlestick(
        x=cdf.index, open=cdf["Open"], high=cdf["High"], low=cdf["Low"], close=cdf["Close"], name=selected_etf
    ), row=1, col=1)
    fig.add_trace(go.Scatter(
        x=cdf.index, y=cdf["EMA20"], mode="lines", name="20 EMA", line=dict(color="#2563eb", width=2)
    ), row=1, col=1)
    fig.add_trace(go.Scatter(
        x=cdf.index, y=cdf["RSI"], mode="lines", name="RSI(14)", line=dict(color="#9333ea", width=2)
    ), row=2, col=1)
    fig.add_hline(y=75, line_dash="dash", line_color="red", row=2, col=1)
    fig.add_hline(y=60, line_dash="dash", line_color="green", row=2, col=1)
    fig.update_layout(
        height=440, xaxis_rangeslider_visible=False, template="plotly_white",
        margin=dict(l=5, r=5, t=15, b=5), hovermode="x unified", showlegend=False
    )
    st.plotly_chart(fig, use_container_width=True)
