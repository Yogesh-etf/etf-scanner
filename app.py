import numpy as np
import pandas as pd
import yfinance as yf
import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# ==============================================================================
# 1. PAGE CONFIG & ETF UNIVERSE (16 ETFs + NIFTY 500 BENCHMARK)
# ==============================================================================
st.set_page_config(page_title="M1 ETF Momentum Scanner", layout="wide")

st.title("📊 M1 Weekly ETF Momentum Scanner (Rising RS Edition)")
st.caption("Rules: Weekly Close > 20 EMA | RSI(14) 60–75 | Mansfield RS > 0 | 4W RS Velocity > 0")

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
# 2. SIDEBAR: PORTFOLIO SLOT CALCULATOR & REFRESH
# ==============================================================================
with st.sidebar:
    st.header("⚙️ Portfolio Settings")
    total_capital = st.number_input("Total Capital (₹)", min_value=50000, value=1000000, step=50000)
    max_slots = st.slider("Max Portfolio Slots", min_value=2, max_value=6, value=4)
    open_slots = st.number_input("Currently Empty Slots", min_value=0, max_value=max_slots, value=1)
    per_slot_amt = total_capital / max_slots
    st.info(f"**Per Slot Allocation:** ₹{per_slot_amt:,.0f} ({100/max_slots:.1f}%)")

    if st.button("🔄 Refresh Live Data", use_container_width=True):
        st.cache_data.clear()
        st.rerun()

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

@st.cache_data(ttl=900)  # 15-minute cache
def load_scanner_data():
    tickers = list(ETF_UNIVERSE.keys()) + [BENCHMARK]
    raw = yf.download(tickers, period="2y", interval="1d", auto_adjust=False, progress=False)

    if isinstance(raw.columns, pd.MultiIndex):
        d_open = raw["Open"].ffill()
        d_high = raw["High"].ffill()
        d_low = raw["Low"].ffill()
        d_close = raw["Close"].ffill()
    else:
        raise ValueError("Unexpected Yahoo Finance data format.")

    # Resample to Weekly Friday candles (includes live current week data)
    w_open = d_open.resample("W-FRI").first()
    w_high = d_high.resample("W-FRI").max()
    w_low = d_low.resample("W-FRI").min()
    w_close = d_close.resample("W-FRI").last()

    bench_w = w_close[BENCHMARK].ffill()
    rows = []
    weekly_charts = {}

    for ticker, asset_type in ETF_UNIVERSE.items():
        if ticker not in d_close.columns or d_close[ticker].dropna().empty:
            continue

        s_daily = d_close[ticker].dropna()
        ltp = float(s_daily.iloc[-1])
        prev_day = float(s_daily.iloc[-2]) if len(s_daily) >= 2 else ltp
        day_chg_pct = ((ltp - prev_day) / prev_day) * 100.0

        # 52-Week High distance
        high_52w = float(d_high[ticker].dropna().tail(252).max())
        dist_52w_pct = ((ltp - high_52w) / high_52w) * 100.0

        # Weekly indicators
        s_w = w_close[ticker].dropna()
        if len(s_w) < 25:
            continue

        ema20_s = s_w.ewm(span=20, adjust=False).mean()
        rsi_s = calculate_tv_wilder_rsi(s_w, 14)

        ema20_now = float(ema20_s.iloc[-1])
        rsi_now = float(rsi_s.iloc[-1])

        # Mansfield RS vs Nifty 500 (52-week baseline) & 4W RS Velocity
        rp = s_w / bench_w.reindex(s_w.index).ffill()
        rp_sma52 = rp.rolling(52, min_periods=20).mean()
        mrs_s = ((rp / rp_sma52) - 1.0) * 100.0

        mrs_now = float(mrs_s.iloc[-1])
        mrs_4w_ago = float(mrs_s.iloc[-5]) if len(mrs_s) >= 5 else mrs_now
        rs_vel_4w = mrs_now - mrs_4w_ago

        # Action Classification (Strict Rising RS M1 Rules)
        if ltp < ema20_now:
            action = "🔴 Exit Now"
            priority_rank = 4
            priority_score = 0.0
        elif (60.0 <= rsi_now <= 75.0) and (mrs_now > 0) and (rs_vel_4w > 0):
            action = "🟢 Fresh Buy"
            priority_rank = 1
            priority_score = round(rsi_now + (2.0 * rs_vel_4w), 1)
        elif (60.0 <= rsi_now <= 75.0) and (mrs_now <= 0 or rs_vel_4w <= 0):
            action = "🟡 Watch (Weak RS)"
            priority_rank = 2
            priority_score = round(rsi_now, 1)
        elif (rsi_now > 75.0) or (56.0 <= rsi_now < 60.0):
            action = "🔵 Safe Hold"
            priority_rank = 3
            priority_score = round(rsi_now, 1)
        else:
            action = "🟠 Near Exit"
            priority_rank = 3
            priority_score = round(rsi_now, 1)

        sym_clean = ticker.replace(".NS", "")
        qty_to_buy = int(per_slot_amt // ltp) if action == "🟢 Fresh Buy" else 0

        rows.append({
            "ETF": sym_clean,
            "Type": asset_type,
            "LTP": round(ltp, 2),
            "Chg (%)": round(day_chg_pct, 2),
            "52W High (%)": round(dist_52w_pct, 2),
            "EMA 20": round(ema20_now, 2),
            "RSI": round(rsi_now, 2),
            "Mansfield RS": round(mrs_now, 2),
            "RS 4W Chg": round(rs_vel_4w, 2),
            "Priority Score": priority_score,
            "Action": action,
            "Slot Qty": qty_to_buy,
            "_sort_group": priority_rank
        })

        # Store chart data
        chart_df = pd.DataFrame({
            "Open": w_open[ticker],
            "High": w_high[ticker],
            "Low": w_low[ticker],
            "Close": w_close[ticker],
            "EMA20": ema20_s,
            "RSI": rsi_s
        }).dropna().tail(60)
        weekly_charts[sym_clean] = chart_df

    df_out = pd.DataFrame(rows)
    df_out = df_out.sort_values(by=["_sort_group", "Priority Score", "RSI"], ascending=[True, False, False])
    return df_out.drop(columns=["_sort_group"]).reset_index(drop=True), weekly_charts

# ==============================================================================
# 4. RENDER DASHBOARD & SCANNER TABLE
# ==============================================================================
with st.spinner("Fetching live NSE ETF data..."):
    scanner_df, charts_dict = load_scanner_data()

fresh_buys = scanner_df[scanner_df["Action"] == "🟢 Fresh Buy"]
exit_list = scanner_df[scanner_df["Action"] == "🔴 Exit Now"]

# Top Summary Metrics
c1, c2, c3, c4 = st.columns(4)
c1.metric("🟢 Fresh Buy Candidates", len(fresh_buys))
c2.metric("🔴 Exit Signals (< 20 EMA)", len(exit_list))
c3.metric("Top Priority ETF", fresh_buys.iloc[0]["ETF"] if not fresh_buys.empty else "None (Park in LIQUIDCASE)")
c4.metric("Deployable Cash (Open Slots)", f"₹{open_slots * per_slot_amt:,.0f}")

if not fresh_buys.empty and open_slots > 0:
    top_picks = fresh_buys.head(open_slots)
    pick_summary = ", ".join([f"**{r['ETF']}** ({r['Slot Qty']} Qty @ ₹{r['LTP']})" for _, r in top_picks.iterrows()])
    st.success(f"🎯 **Actionable Buy for {open_slots} Empty Slot(s):** {pick_summary}")
elif fresh_buys.empty and open_slots > 0:
    st.warning("⏳ **No ETF qualifies for Fresh Buy today.** Keep empty slot capital parked in **LIQUIDCASE**.")

# Main Scanner Table
st.subheader("📋 Weekly ETF Momentum & Rising RS Table")
st.dataframe(
    scanner_df,
    use_container_width=True,
    hide_index=True,
    height=610
)

# ==============================================================================
# 5. INTERACTIVE WEEKLY CANDLESTICK + 20 EMA + RSI CHART
# ==============================================================================
st.subheader("📈 Weekly Chart Verification (Candlestick + 20 EMA + RSI)")
selected_etf = st.selectbox("Select ETF to inspect weekly chart:", options=scanner_df["ETF"].tolist())

if selected_etf in charts_dict:
    cdf = charts_dict[selected_etf]
    fig = make_subplots(
        rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.06, row_heights=[0.72, 0.28]
    )
    fig.add_trace(go.Candlestick(
        x=cdf.index, open=cdf["Open"], high=cdf["High"], low=cdf["Low"], close=cdf["Close"],
        name=selected_etf
    ), row=1, col=1)
    fig.add_trace(go.Scatter(
        x=cdf.index, y=cdf["EMA20"], mode="lines", name="Weekly 20 EMA",
        line=dict(color="#2563eb", width=2)
    ), row=1, col=1)
    fig.add_trace(go.Scatter(
        x=cdf.index, y=cdf["RSI"], mode="lines", name="Weekly RSI(14)",
        line=dict(color="#9333ea", width=2)
    ), row=2, col=1)

    fig.add_hline(y=75, line_dash="dash", line_color="red", row=2, col=1)
    fig.add_hline(y=60, line_dash="dash", line_color="green", row=2, col=1)

    fig.update_layout(
        height=520, xaxis_rangeslider_visible=False, template="plotly_white",
        margin=dict(l=10, r=10, t=25, b=10), hovermode="x unified"
    )
    st.plotly_chart(fig, use_container_width=True)
    
