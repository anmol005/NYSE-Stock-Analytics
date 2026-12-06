import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error

st.set_page_config(
    page_title="NYSE Stock Analytics",
    page_icon="📈",
    layout="wide"
)

# ---------- Dark dashboard styling ----------
st.markdown("""
<style>
    .stApp { background: #0b1220; color: #e5e7eb; }
    [data-testid="stSidebar"] { background: #111827; }
    [data-testid="stMetric"] {
        background: #111c2e; border: 1px solid #263449;
        padding: 14px; border-radius: 12px;
    }
    div[data-testid="stDataFrame"] { border: 1px solid #263449; }
    h1, h2, h3 { color: #f8fafc; }
    .small-note { color: #9ca3af; font-size: 0.9rem; }
</style>
""", unsafe_allow_html=True)

st.title("📈 NYSE Stock Analytics & LSTM Forecasting")
st.caption("Historical market exploration and an educational next-trading-day forecasting demo.")

# ---------- File loading ----------
st.sidebar.header("1. Upload NYSE datasets")
st.sidebar.caption("Upload the four CSV files supplied with your project.")

def load_csv(uploaded_file, filename):
    if uploaded_file is not None:
        return pd.read_csv(uploaded_file)
    local_path = os.path.join("data", filename)
    if os.path.exists(local_path):
        return pd.read_csv(local_path)
    return None

import os
price_adj_file = st.sidebar.file_uploader(
    "prices-split-adjusted.csv", type="csv", key="adj"
)
prices_file = st.sidebar.file_uploader("prices.csv", type="csv", key="prices")
fund_file = st.sidebar.file_uploader("fundamentals.csv", type="csv", key="fund")
sec_file = st.sidebar.file_uploader("securities.csv", type="csv", key="sec")

price_df = load_csv(price_adj_file, "prices-split-adjusted.csv")
prices_df = load_csv(prices_file, "prices.csv")
fund_df = load_csv(fund_file, "fundamentals.csv")
sec_df = load_csv(sec_file, "securities.csv")

if price_df is None:
    st.info("Upload **prices-split-adjusted.csv** in the sidebar to begin. The other three files are optional for the supplementary panels.")
    st.stop()

required_price_cols = {"date", "symbol", "open", "close", "low", "high", "volume"}
missing_cols = required_price_cols - set(price_df.columns)
if missing_cols:
    st.error(f"The split-adjusted price file is missing columns: {', '.join(sorted(missing_cols))}")
    st.stop()

price_df["date"] = pd.to_datetime(price_df["date"], errors="coerce")
price_df["symbol"] = price_df["symbol"].astype(str).str.strip().str.upper()
for col in ["open", "close", "low", "high", "volume"]:
    price_df[col] = pd.to_numeric(price_df[col], errors="coerce")
price_df = price_df.dropna(subset=["date", "symbol", "close"]).copy()

symbols = sorted(price_df["symbol"].dropna().unique().tolist())
default_symbol_index = symbols.index("AAPL") if "AAPL" in symbols else 0
selected_symbol = st.sidebar.selectbox("Select stock symbol", symbols, index=default_symbol_index)

stock = (
    price_df.loc[price_df["symbol"] == selected_symbol]
    .sort_values("date")
    .drop_duplicates()
    .reset_index(drop=True)
)

if stock.empty:
    st.warning("No records found for this stock.")
    st.stop()

# ---------- Company profile ----------
profile = None
if sec_df is not None and "Ticker symbol" in sec_df.columns:
    profile_rows = sec_df[
        sec_df["Ticker symbol"].astype(str).str.upper() == selected_symbol
    ]
    if not profile_rows.empty:
        profile = profile_rows.iloc[0]

company_name = str(profile["Security"]) if profile is not None and "Security" in profile.index else selected_symbol
sector = str(profile["GICS Sector"]) if profile is not None and "GICS Sector" in profile.index else "Not available"
industry = str(profile["GICS Sub Industry"]) if profile is not None and "GICS Sub Industry" in profile.index else "Not available"

st.subheader(f"{company_name} ({selected_symbol})")
st.caption(f"Sector: {sector}  |  Industry: {industry}")

# ---------- KPI row ----------
latest_close = float(stock["close"].iloc[-1])
first_close = float(stock["close"].iloc[0])
change_pct = ((latest_close / first_close) - 1) * 100 if first_close else 0
c1, c2, c3, c4 = st.columns(4)
c1.metric("Latest available close", f"${latest_close:,.2f}")
c2.metric("Observations", f"{len(stock):,}")
c3.metric("First-to-last change", f"{change_pct:,.2f}%")
c4.metric("Date coverage", f"{stock['date'].min():%Y}–{stock['date'].max():%Y}")

tab_overview, tab_fund, tab_compare, tab_lstm = st.tabs([
    "Market Overview", "Fundamentals", "Price File Comparison", "LSTM Forecast"
])

# ---------- Market overview ----------
with tab_overview:
    st.subheader("Historical closing price")
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=stock["date"], y=stock["close"], mode="lines",
        name="Closing price", line=dict(color="#38bdf8", width=1.8)
    ))
    fig.update_layout(
        template="plotly_dark", height=430,
        xaxis_title="Date", yaxis_title="Closing price (USD)",
        margin=dict(l=20, r=20, t=35, b=20)
    )
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Trading volume")
    vol_fig = go.Figure()
    vol_fig.add_trace(go.Scatter(
        x=stock["date"], y=stock["volume"], mode="lines",
        name="Volume", line=dict(color="#a78bfa", width=1.4)
    ))
    vol_fig.update_layout(
        template="plotly_dark", height=350,
        xaxis_title="Date", yaxis_title="Shares traded",
        margin=dict(l=20, r=20, t=35, b=20)
    )
    st.plotly_chart(vol_fig, use_container_width=True)

    with st.expander("View selected stock data"):
        st.dataframe(stock, use_container_width=True, hide_index=True)

# ---------- Fundamentals ----------
with tab_fund:
    st.subheader("Company financial fundamentals")
    if fund_df is None:
        st.info("Upload fundamentals.csv in the sidebar to view annual financial information.")
    elif "Ticker Symbol" not in fund_df.columns:
        st.warning("The uploaded fundamentals file does not contain the expected 'Ticker Symbol' column.")
    else:
        f = fund_df[fund_df["Ticker Symbol"].astype(str).str.upper() == selected_symbol].copy()
        if f.empty:
            st.info(f"No fundamentals records were found for {selected_symbol}.")
        else:
            if "Period Ending" in f.columns:
                f["Period Ending"] = pd.to_datetime(f["Period Ending"], errors="coerce")
                f = f.sort_values("Period Ending")
            preferred = [
                "Period Ending", "Total Revenue", "Net Income", "Total Assets",
                "Total Liabilities", "Gross Profit", "Operating Income",
                "Earnings Per Share", "Profit Margin"
            ]
            display_cols = [c for c in preferred if c in f.columns]
            st.caption("Annual/company financial fields from fundamentals.csv. These are supplementary and are not inputs to the univariate LSTM.")
            st.dataframe(f[display_cols] if display_cols else f, use_container_width=True, hide_index=True)

            chart_col = "Total Revenue" if "Total Revenue" in f.columns else None
            if chart_col and "Period Ending" in f.columns:
                f[chart_col] = pd.to_numeric(f[chart_col], errors="coerce")
                fin_fig = go.Figure()
                fin_fig.add_trace(go.Bar(
                    x=f["Period Ending"].dt.year.astype(str),
                    y=f[chart_col], marker_color="#34d399", name=chart_col
                ))
                fin_fig.update_layout(
                    template="plotly_dark", height=330,
                    title="Annual total revenue", xaxis_title="Financial year",
                    yaxis_title="Reported value"
                )
                st.plotly_chart(fin_fig, use_container_width=True)

# ---------- Compare price files ----------
with tab_compare:
    st.subheader("Split-adjusted vs. prices.csv")
    if prices_df is None:
        st.info("Upload prices.csv to compare the two price files.")
    else:
        needed = {"date", "symbol", "close"}
        if not needed.issubset(prices_df.columns):
            st.warning("prices.csv must contain date, symbol and close columns for comparison.")
        else:
            other = prices_df[prices_df["symbol"].astype(str).str.upper() == selected_symbol].copy()
            other["date"] = pd.to_datetime(other["date"], errors="coerce")
            other["close"] = pd.to_numeric(other["close"], errors="coerce")
            other = other.dropna(subset=["date", "close"])
            left = stock[["date", "close"]].rename(columns={"close": "Split-adjusted close"})
            right = other[["date", "close"]].rename(columns={"close": "prices.csv close"})
            joined = left.merge(right, on="date", how="inner").sort_values("date")
            if joined.empty:
                st.info("No matching dates were available for comparison.")
            else:
                comp = go.Figure()
                comp.add_trace(go.Scatter(x=joined["date"], y=joined["Split-adjusted close"], name="Split-adjusted", mode="lines"))
                comp.add_trace(go.Scatter(x=joined["date"], y=joined["prices.csv close"], name="prices.csv", mode="lines"))
                comp.update_layout(template="plotly_dark", height=400, title="Closing price comparison", xaxis_title="Date", yaxis_title="Price (USD)")
                st.plotly_chart(comp, use_container_width=True)
                joined["Absolute difference"] = (joined["Split-adjusted close"] - joined["prices.csv close"]).abs()
                st.metric("Mean absolute difference between files", f"${joined['Absolute difference'].mean():.4f}")
                st.caption("This panel compares the two supplied files; the LSTM uses only prices-split-adjusted.csv as specified in the assignment.")

# ---------- LSTM ----------
with tab_lstm:
    st.subheader("30-trading-day LSTM forecast")
    st.write("This educational model uses the previous 30 closing prices to estimate the next trading day's close.")
    st.caption("The app trains the model when this tab is opened. Training uses a chronological 80:20 split and does not shuffle time-series sequences.")

    if len(stock) < 100:
        st.warning("There are not enough observations for this demo. Select a stock with at least 100 observations.")
    else:
        train_button = st.button("Train / refresh LSTM model", type="primary")
        if train_button or "lstm_result" not in st.session_state or st.session_state.get("lstm_symbol") != selected_symbol:
            try:
                with st.spinner("Training the LSTM model. This may take a little while..."):
                    from tensorflow.keras.models import Sequential
                    from tensorflow.keras.layers import Input, LSTM, Dense

                    values = stock[["close"]].astype("float32").values
                    split_idx = int(len(values) * 0.80)
                    train_values = values[:split_idx]
                    test_values = values[split_idx:]

                    scaler = MinMaxScaler(feature_range=(0, 1))
                    train_scaled = scaler.fit_transform(train_values)
                    test_scaled = scaler.transform(test_values)

                    X_train, y_train = [], []
                    for i in range(30, len(train_scaled)):
                        X_train.append(train_scaled[i-30:i, 0])
                        y_train.append(train_scaled[i, 0])

                    test_window = np.concatenate((train_scaled[-30:], test_scaled), axis=0)
                    X_test, y_test = [], []
                    for i in range(30, len(test_window)):
                        X_test.append(test_window[i-30:i, 0])
                        y_test.append(test_window[i, 0])

                    X_train = np.array(X_train).reshape(-1, 30, 1)
                    y_train = np.array(y_train)
                    X_test = np.array(X_test).reshape(-1, 30, 1)
                    y_test = np.array(y_test)

                    model = Sequential([
                        Input(shape=(30, 1)),
                        LSTM(32),
                        Dense(1)
                    ])
                    model.compile(optimizer="adam", loss="mean_squared_error")
                    history = model.fit(
                        X_train, y_train, epochs=20, batch_size=32,
                        validation_split=0.10, shuffle=False, verbose=0
                    )

                    pred_scaled = model.predict(X_test, verbose=0)
                    pred = scaler.inverse_transform(pred_scaled).flatten()
                    actual = scaler.inverse_transform(y_test.reshape(-1, 1)).flatten()
                    mae = mean_absolute_error(actual, pred)
                    rmse = np.sqrt(mean_squared_error(actual, pred))

                    # Next-step estimate from the latest 30 available observations.
                    latest_window = scaler.transform(values[-30:]).reshape(1, 30, 1)
                    next_scaled = model.predict(latest_window, verbose=0)
                    next_close = float(scaler.inverse_transform(next_scaled)[0, 0])

                    st.session_state["lstm_result"] = {
                        "pred": pred, "actual": actual, "mae": mae, "rmse": rmse,
                        "history": history.history, "next_close": next_close,
                        "test_dates": stock["date"].iloc[split_idx:].reset_index(drop=True),
                        "split_idx": split_idx, "train_shape": X_train.shape,
                        "test_shape": X_test.shape
                    }
                    st.session_state["lstm_symbol"] = selected_symbol
            except Exception as e:
                st.error(f"Model training failed: {e}")
                st.info("Check that TensorFlow is installed and the selected stock has enough valid observations.")

        result = st.session_state.get("lstm_result")
        if result is not None and st.session_state.get("lstm_symbol") == selected_symbol:
            m1, m2, m3 = st.columns(3)
            m1.metric("MAE", f"${result['mae']:.4f}")
            m2.metric("RMSE", f"${result['rmse']:.4f}")
            m3.metric("Next-step model estimate", f"${result['next_close']:.2f}")

            st.caption("The next-step estimate is a model output based on the latest 30 rows in the selected historical dataset. It is not a live market quote or investment recommendation.")

            pred_fig = go.Figure()
            pred_fig.add_trace(go.Scatter(x=result["test_dates"], y=result["actual"], name="Actual", mode="lines"))
            pred_fig.add_trace(go.Scatter(x=result["test_dates"], y=result["pred"], name="Predicted", mode="lines"))
            pred_fig.update_layout(template="plotly_dark", height=420, title="Actual vs predicted closing prices", xaxis_title="Date", yaxis_title="Closing price (USD)")
            st.plotly_chart(pred_fig, use_container_width=True)

            loss_fig = go.Figure()
            loss_fig.add_trace(go.Scatter(y=result["history"]["loss"], name="Training loss", mode="lines"))
            loss_fig.add_trace(go.Scatter(y=result["history"]["val_loss"], name="Validation loss", mode="lines"))
            loss_fig.update_layout(template="plotly_dark", height=330, title="Training and validation loss", xaxis_title="Epoch", yaxis_title="MSE")
            st.plotly_chart(loss_fig, use_container_width=True)

            st.write("Input shapes:", result["train_shape"], "| Test shape:", result["test_shape"])

st.divider()
st.markdown(
    '<p class="small-note">Educational project only. Historical model performance does not guarantee future results. '
    'This dashboard is not financial advice.</p>',
    unsafe_allow_html=True
)
