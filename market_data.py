import os
import numpy as np
import pandas as pd
import yfinance as yf

TV_SYMBOL = os.environ.get("TV_SYMBOL", "NG1!")
TV_EXCHANGE = os.environ.get("TV_EXCHANGE", "NYMEX")
YF_TICKER = "NG=F"


def fetch_candles_tv(interval_name: str, n_bars: int = 120) -> pd.DataFrame | None:
    """Pokusí se stáhnout svíčky přímo z TradingView (neoficiální knihovna)."""
    try:
        from tvDatafeed import TvDatafeed, Interval

        interval_map = {
            "1h": Interval.in_1_hour,
            "30m": Interval.in_30_minute,
            "15m": Interval.in_15_minute,
        }
        tv = TvDatafeed()
        df = tv.get_hist(
            symbol=TV_SYMBOL,
            exchange=TV_EXCHANGE,
            interval=interval_map[interval_name],
            n_bars=n_bars,
        )
        if df is None or df.empty:
            return None
        df = df[["open", "high", "low", "close", "volume"]].copy()
        df.index = pd.to_datetime(df.index, utc=True)
        return df
    except Exception as e:
        print(f"[WARN] TradingView fetch selhal pro {interval_name}: {e}")
        return None


def fetch_candles_yf(interval_name: str) -> pd.DataFrame:
    """Záložní zdroj dat přes Yahoo Finance (NG=F)."""
    period_map = {"1h": "14d", "30m": "7d", "15m": "5d"}
    df = yf.download(
        YF_TICKER,
        period=period_map[interval_name],
        interval=interval_name,
        progress=False,
        auto_adjust=False,
    )
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.rename(
        columns={
            "Open": "open",
            "High": "high",
            "Low": "low",
            "Close": "close",
            "Volume": "volume",
        }
    )
    df = df[["open", "high", "low", "close", "volume"]].dropna()
    if df.index.tz is None:
        df.index = df.index.tz_localize("UTC")
    else:
        df.index = df.index.tz_convert("UTC")
    return df.tail(120)


def get_market_data() -> tuple[dict[str, pd.DataFrame], str]:
    """Stáhne data pro 1h, 30m a 15m s fallbackem."""
    data = {}
    used_fallback = False
    for tf in ["1h", "30m", "15m"]:
        df = fetch_candles_tv(tf)
        if df is None or len(df) < 30:
            df = fetch_candles_yf(tf)
            used_fallback = True
        data[tf] = df

    source = (
        f"Yahoo Finance ({YF_TICKER} - fallback)"
        if used_fallback
        else f"TradingView ({TV_EXCHANGE}:{TV_SYMBOL})"
    )
    return data, source


def calculate_volume_profile(df: pd.DataFrame, bins: int = 20) -> dict:
    """Spočítá Point of Control (POC) a 3 nejsilnější objemové zóny (HVN)."""
    low_min, high_max = df["low"].min(), df["high"].max()
    if high_max <= low_min:
        return {"poc": round(float(df["close"].iloc[-1]), 4), "top_volume_nodes": []}

    edges = np.linspace(low_min, high_max, bins + 1)
    vol_by_bin = np.zeros(bins)
    typical_price = (df["high"] + df["low"] + df["close"]) / 3.0

    for price, vol in zip(typical_price, df["volume"]):
        idx = int(np.clip(np.searchsorted(edges, price, side="right") - 1, 0, bins - 1))
        vol_by_bin[idx] += float(vol)

    centers = (edges[:-1] + edges[1:]) / 2.0
    poc_idx = int(np.argmax(vol_by_bin))
    top_indices = np.argsort(vol_by_bin)[-3:][::-1]

    return {
        "poc": round(float(centers[poc_idx]), 4),
        "top_volume_nodes": [
            {"price": round(float(centers[i]), 4), "volume": int(vol_by_bin[i])}
            for i in top_indices
        ],
    }


def find_support_resistance(df: pd.DataFrame, window: int = 5) -> dict:
    """Najde lokální swing highs (rezistence) a swing lows (supporty)."""
    highs, lows = [], []
    for i in range(window, len(df) - window):
        if df["high"].iloc[i] == df["high"].iloc[i - window : i + window + 1].max():
            highs.append(round(float(df["high"].iloc[i]), 4))
        if df["low"].iloc[i] == df["low"].iloc[i - window : i + window + 1].min():
            lows.append(round(float(df["low"].iloc[i]), 4))

    current_price = float(df["close"].iloc[-1])
    resistances = sorted({h for h in highs if h >= current_price})[:4]
    supports = sorted({l for l in lows if l <= current_price}, reverse=True)[:4]
    return {"supports": supports, "resistances": resistances}


def format_candles_for_prompt(df: pd.DataFrame, n: int = 24) -> str:
    """Převede posledních N svíček na kompaktní CSV text pro LLM."""
    recent = df.tail(n).copy()
    lines = ["time_utc,open,high,low,close,volume"]
    for ts, row in recent.iterrows():
        lines.append(
            f"{ts.strftime('%Y-%m-%d %H:%M')},"
            f"{row['open']:.4f},{row['high']:.4f},{row['low']:.4f},"
            f"{row['close']:.4f},{int(row['volume'])}"
        )
    return "\n".join(lines)
