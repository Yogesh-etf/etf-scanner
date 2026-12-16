import numpy as np
import pandas as pd
import yfinance as yf
import streamlit as st

# ==============================================================================
# 1. PAGE CONFIG & MOBILE-FRIENDLY CSS
# ==============================================================================
st.set_page_config(page_title="M1 ETF Scanner", layout="wide", initial_sidebar_state="collapsed")

st.markdown("""
    <style>
        .block-container {
            padding-top: 3.1rem !important;
            padding-bottom: 1rem !important;
            padding-left: 0.7rem !important;
            padding-right: 0.7rem !important;
        }
        div[data-testid="stVerticalBlock"] > div[data-testid="stHorizontalBlock"]:first-of-type {
            display: flex !important;
            flex-direction: row !important;
            flex-wrap: nowrap !important;
            align-items: center !important;
            gap: 0.6rem !important;
            margin-bottom: 0.4rem !important;
        }
        div[data-testid="stVerticalBlock"] > div[data-testid="stHorizontalBlock"]:first-of-type > div:first-child {
            width: 54px !important;
            min-width: 54px !important;
            max-width: 54px !important;
            flex: 0 0 54px !important;
        }
        div[data-testid="stVerticalBlock"] > div[data-testid="stHorizontalBlock"]:first-of-type > div:nth-child(2) {
            flex: 1 1 auto !important;
            min-width: 0 !important;
        }
        div[data-testid="stVerticalBlock"] > div[data-testid="stHorizontalBlock"]:first-of-type button {
            width: 50px !important;
            min-width: 50px !important;
            height: 40px !important;
            min-height: 40px !important;
            padding: 0 !important;
            font-size: 1.15rem !important;
            border-radius: 8px !important;
        }
        .mobile-header {
            font-size: 1.18rem;
            font-weight: 700;
            line-height: 1.2;
            margin: 0;
        }
        .mobile-sub {
            font-size: 0.75rem;
            color: #6b7280;
            margin: 0.15rem 0 0 0;
        }
    </style>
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
# 2. LEFT SIDEBAR: ACTIVE ENTRY FILTERS & CAPITAL ALLOCATION
# ==============================================================================
with st.sidebar:
    st.header("🎛️ Active Entry Filters")
    use_ema20 = st.checkbox("LTP > Weekly 20 EMA", value=True)
    use_rsi_min = st.checkbox("Weekly RSI >= 60", value=True)
    use_rsi_max = st.checkbox("Weekly RSI <= 75 (Upper Cap)", value=True)
    use_mrs_pos = st.checkbox("Mansfield RS > 0", value=True)
    use_rs_vel = st.checkbox("4W RS Change > 0 (Rising)", value=True)

    st.divider()
    st.header("💼 Capital & Slot Allocation")
    total_capital = st.number_input("Total Capital (₹)", min_value=50000, value=1000000, step=50000)
    max_slots = st.number_input("Max Slots", min_value=2, max_value=8, value=4)
    open_slots = st.number_input("Empty Slots", min_value=0, max_value=8, value=1)
    per_slot_amt = total_capital / max_slots
    st.info(f"**Per Slot:** ₹{per_slot_amt:,.0f} ({100/max_slots:.1f}%)")

# ==============================================================================
# 3. EXACT ZERODHA / TRADINGVIEW WILDER RSI(14) & 10Y + INTRADAY SYNC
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

@st.cache_data(ttl=60)
def fetch_live_market_data():
    tickers = list(ETF_UNIVERSE.keys()) + [BENCHMARK]

    # Step A: 10Y Split-Adjusted Daily Data (Zerodha Wilder RSI convergence mate)
    raw_hist = yf.download(tickers, period="10y", interval="1d", auto_adjust=True, progress=False)
    if isinstance(raw_hist.columns, pd.MultiIndex):
        d_high = raw_hist["High"].copy()
        d_close = raw_hist["Close"].copy()
    else:
        d_high = raw_hist[["High"]].copy()
        d_close = raw_hist[["Close"]].copy()

    d_high.index = pd.to_datetime(d_high.index).tz_localize(None).normalize()
    d_close.index = pd.to_datetime(d_close.index).tz_localize(None).normalize()
    d_high = d_high[~d_high.index.duplicated(keep="last")].sort_index()
    d_close = d_close[~d_close.index.duplicated(keep="last")].sort_index()

    # Step B: Sync last 5 days from 5m intraday feed (fixes missing yesterday close at morning)
    now_ist = pd.Timestamp.now(tz="Asia/Kolkata")
    try:
        raw_intra = yf.download(tickers, period="5d", interval="5m", auto_adjust=True, progress=False)
        if not raw_intra.empty and isinstance(raw_intra.columns, pd.MultiIndex) and "Close" in raw_intra.columns.get_level_values(0):
            intra_c = raw_intra["Close"].copy()
            intra_h = raw_intra["High"].copy()

            if intra_c.index.tz is not None:
                intra_c.index = intra_c.index.tz_convert("Asia/Kolkata").tz_localize(None)
                intra_h.index = intra_h.index.tz_convert("Asia/Kolkata").tz_localize(None)

            intra_daily_c = intra_c.groupby(intra_c.index.normalize()).last()
            intra_daily_h = intra_h.groupby(intra_h.index.normalize()).max()

            for dt_idx in intra_daily_c.index:
                if dt_idx not in d_close.index:
                    d_close.loc[dt_idx] = np.nan
                    d_high.loc[dt_idx] = np.nan

                for t in tickers:
                    if t in intra_daily_c.columns and pd.notna(intra_daily_c.loc[dt_idx, t]):
                        # Update if daily bar is missing OR if it's the latest 2 trading days
                        if pd.isna(d_close.loc[dt_idx, t]) or dt_idx >= d_close.index[-2]:
                            d_close.loc[dt_idx, t] = float(intra_daily_c.loc[dt_idx, t])
                        if t in intra_daily_h.columns and pd.notna(intra_daily_h.loc[dt_idx, t]):
                            cur_h = d_high.loc[dt_idx, t]
                            new_h = float(intra_daily_h.loc[dt_idx, t])
                            d_high.loc[dt_idx, t] = new_h if pd.isna(cur_h) else max(float(cur_h), new_h)
    except Exception:
        pass

    d_high = d_high.sort_index().ffill()
    d_close = d_close.sort_index().ffill()

    # Step C: Resample to Weekly Friday candles (matching Zerodha Weekly timeframe)
    w_close = d_close.resample("W-FRI").last()
    bench_w = w_close[BENCHMARK].ffill()

    metrics_list = []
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

        metrics_list.append({
            "ETF": ticker.replace(".NS", ""),
            "Type": asset_type,
            "LTP": round(ltp, 2),
            "Chg%": round(day_chg_pct, 2),
            "52W%": round(dist_52w_pct, 2),
            "EMA20": round(ema20_now, 2),
            "RSI": round(rsi_now, 2),
            "MRS": round(mrs_now, 2),
            "RS 4W": round(rs_vel_4w, 2)
        })

    last_bar_dt = d_close.index[-1].strftime("%d-%b-%Y")
    updated_str = f"Last Candle: {last_bar_dt} | Synced: {now_ist.strftime('%I:%M %p IST')}"
    return pd.DataFrame(metrics_list), updated_str

# ==============================================================================
# 4. TOP-LEFT REFRESH ICON + HEADER & LIVE DATA LOAD
# ==============================================================================
h_col1, h_col2 = st.columns([1, 8])
with h_col1:
    if st.button("🔄", help="Refresh Live Data"):
        st.cache_data.clear()
        st.rerun()

with st.spinner("Syncing 10Y history & latest closing RSI..."):
    base_df, last_updated = fetch_live_market_data()

with h_col2:
    st.markdown(f"""
        <div class="mobile-header">📊 M1 Weekly ETF Scanner</div>
        <div class="mobile-sub">{last_updated}</div>
    """, unsafe_allow_html=True)

# ==============================================================================
# 5. APPLY SIDEBAR FILTERS & RENDER PINNED MOBILE TABLE
# ==============================================================================
actions, scores, qtys, sort_groups = [], [], [], []

for _, r in base_df.iterrows():
    ltp, ema20, rsi, mrs, rs_4w = r["LTP"], r["EMA20"], r["RSI"], r["MRS"], r["RS 4W"]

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
        scores.append(round(rsi + (2.0 * max(0.0, rs_4w)), 1))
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

col_order = ["ETF", "Action", "LTP", "RSI", "EMA20", "MRS", "RS 4W", "Score", "Qty", "Chg%", "52W%", "Type"]
display_df = (
    display_df.sort_values(by=["_grp", "Score", "RSI"], ascending=[True, False, False])[col_order]
    .reset_index(drop=True)
)

fresh_buys = display_df[display_df["Action"] == "🟢 Buy"]
exit_list = display_df[display_df["Action"] == "🔴 Exit"]

if not fresh_buys.empty and open_slots > 0:
    picks = fresh_buys.head(open_slots)
    msg = " | ".join([f"**{row['ETF']}** ({row['Qty']} Qty @ ₹{row['LTP']})" for _, row in picks.iterrows()])
    st.success(f"🎯 **Buy ({open_slots} Slot):** {msg}")
elif fresh_buys.empty and open_slots > 0:
    st.info(f"⏳ **0 Buy Signals** (Exits: {len(exit_list)}) — Park empty slot in **LIQUIDCASE**.")

st.dataframe(
    display_df,
    use_container_width=True,
    hide_index=True,
    height=605,
    column_config={
        "ETF": st.column_config.TextColumn("ETF", pinned=True, width="small"),
        "Action": st.column_config.TextColumn("Action", width="small"),
        "LTP": st.column_config.NumberColumn("LTP", format="%.2f", width="small"),
        "RSI": st.column_config.NumberColumn("RSI", format="%.2f", width="small"),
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
