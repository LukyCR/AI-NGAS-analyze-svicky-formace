import json
import os
import random
import re
import string
import time
import numpy as np
import pandas as pd
from websocket import create_connection

TV_WS_URL = "wss://data.tradingview.com/socket.io/websocket"
TV_SYMBOL = os.environ.get("TV_SYMBOL", "NGAS")
TV_EXCHANGE = os.environ.get("TV_EXCHANGE", "FX")

INTERVAL_MAP = {
    "1h": "60",
    "30m": "30",
    "15m": "15",
}


def _gen_session_id(prefix: str = "cs_") -> str:
    chars = string.ascii_lowercase + string.digits
    return prefix + "".join(random.choices(chars, k=12))


def _frame_message(func: str, params: list) -> str:
    payload = json.dumps({"m": func, "p": params}, separators=(",", ":"))
    return f"~m~{len(payload)}~m~{payload}"


def _fetch_tv_once(full_symbol: str, tv_interval: str, n_bars: int = 120) -> pd.DataFrame:
    """Stáhne OHLCV svíčky přímo přes TradingView WebSocket protokol."""
    ws = create_connection(
        TV_WS_URL,
        header=[
            "Origin: https://www.tradingview.com",
            "User-Agent: Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36",
        ],
        timeout=15,
    )
    chart_session = _gen_session_id("cs_")
    bars: list[dict] = []

    try:
        ws.send(_frame_message("set_auth_token", ["unauthorized_user_token"]))
        ws.send(_frame_message("chart_create_session", [chart_session, ""]))
        symbol_spec = json.dumps(
            {"symbol": full_symbol, "adjustment": "splits"},
            separators=(",", ":"),
        )
        ws.send(_frame_message("resolve_symbol", [chart_session, "sds_sym_1", f"={symbol_spec}"]))
        ws.send(
            _frame_message(
                "create_series",
                [chart_session, "sds_1", "s1", "sds_sym_1", tv_interval, n_bars, ""],
            )
        )

        deadline = time.time() + 15
        while time.time() < deadline:
            raw = ws.recv()
            if not raw:
                continue

            for chunk in re.split(r"~m~\d+~m~", raw):
                if not chunk:
                    continue
                if chunk.startswith("~h~"):
                    ws.send(f"~m~{len(chunk)}~m~{chunk}")
                    continue

                try:
                    msg = json.loads(chunk)
                except json.JSONDecodeError:
                    continue

                method = msg.get("m")
                params = msg.get("p", [])

                if method == "symbol_error":
                    raise RuntimeError(f"TradingView nezná symbol {full_symbol}: {params}")
                if method == "protocol_error":
                    raise RuntimeError(f"TradingView protocol error: {params}")

                if method == "timescale_update" and len(params) > 1 and isinstance(params[1], dict):
                    series = params[1].get("sds_1", {}).get("s", [])
                    for entry in series:
                        v = entry.get("v", [])
                        if len(v) >= 5:
                            bars.append(
                                {
                                    "time": int(v[0]),
                                    "open": float(v[1]),
                                    "high": float(v[2]),
                                    "low": float(v[3]),
                                    "close": float(v[4]),
                                    "volume": float(v[5]) if len(v) > 5 and v[5] is not None else 0.0,
                                }
                            )

                if method == "series_completed" and bars:
                    break
            else:
                continue
            break
    finally:
        ws.close()

    if not bars:
        raise RuntimeError(f"TradingView nevrátil žádné svíčky pro {full_symbol} ({tv_interval})")

    df = pd.DataFrame(bars).drop_duplicates(subset="time").sort_values("time")
    df["time"] = pd.to_datetime(df["time"], unit="s", utc=True)
    df = df.set_index("time")[["open", "high", "low", "close", "volume"]]
    return df.tail(n_bars)


def fetch_candles_tv(interval_name: str, n_bars: int = 120, retries: int = 3) -> pd.DataFrame:
    """Stáhne svíčky z TradingView s automatickým opakováním při výpadku spojení."""
    full_symbol = f"{TV_EXCHANGE}:{TV_SYMBOL}"
    tv_interval = INTERVAL_MAP[interval_name]
    last_err = None

    for attempt in range(1, retries + 1):
        try:
            return _fetch_tv_once(full_symbol, tv_interval, n_bars=n_bars)
        except Exception as e:
            last_err = e
            print(f"[WARN] TradingView pokus {attempt}/{retries} selhal ({interval_name}): {e}")
            if attempt < retries:
                time.sleep(2 * attempt)

    raise RuntimeError(f"Nepodařilo se stáhnout data z TradingView ({full_symbol} {interval_name}): {last_err}")


def get_market_data() -> tuple[dict[str, pd.DataFrame], str]:
    """Stáhne data pro 1h, 30m a 15m přímo z TradingView."""
    data = {}
    for tf in ["1h", "30m", "15m"]:
        data[tf] = fetch_candles_tv(tf)
        time.sleep(0.5)
    return data, f"TradingView ({TV_EXCHANGE}:{TV_SYMBOL})"


def calculate_volume_profile(df: pd.DataFrame, bins: int = 20) -> dict:
    """Spočítá Point of Control (POC) a 3 nejsilnější objemové zóny (HVN)."""
    low_min, high_max = df["low"].min(), df["high"].max()
    if high_max <= low_min or df["volume"].sum() <= 0:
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


def detect_candlestick_patterns(df: pd.DataFrame) -> list[dict]:
    """Matematicky detekuje klíčové svíčkové formace na celém DataFrame."""
    df = df.sort_index()
    patterns: list[dict] = []

    if len(df) < 12:
        return patterns

    for i in range(2, len(df)):
        ts = df.index[i]
        o, h, l, c = (
            float(df["open"].iloc[i]),
            float(df["high"].iloc[i]),
            float(df["low"].iloc[i]),
            float(df["close"].iloc[i]),
        )
        po, ph, pl, pc = (
            float(df["open"].iloc[i - 1]),
            float(df["high"].iloc[i - 1]),
            float(df["low"].iloc[i - 1]),
            float(df["close"].iloc[i - 1]),
        )
        p2o, p2c = float(df["open"].iloc[i - 2]), float(df["close"].iloc[i - 2])

        rng = h - l
        if rng <= 0:
            continue

        body = abs(c - o)
        prev_body = abs(pc - po)
        upper_wick = h - max(o, c)
        lower_wick = min(o, c) - l

        found = None

        # 1. Bullish / Bearish Pin Bar (Hammer / Shooting Star)
        if lower_wick >= max(body * 2.0, rng * 0.55) and upper_wick <= rng * 0.25:
            found = ("Pin Bar (Bull)", "bullish")
        elif upper_wick >= max(body * 2.0, rng * 0.55) and lower_wick <= rng * 0.25:
            found = ("Pin Bar (Bear)", "bearish")

        # 2. Bullish / Bearish Engulfing
        elif pc < po and c > o and o <= pc and c >= po and body > prev_body * 1.05:
            found = ("Engulfing (Bull)", "bullish")
        elif pc > po and c < o and o >= pc and c <= po and body > prev_body * 1.05:
            found = ("Engulfing (Bear)", "bearish")

        # 3. Morning Star / Evening Star (3-svíčkový obrat)
        elif (
            p2c < p2o
            and prev_body < abs(p2c - p2o) * 0.45
            and c > o
            and c > (p2o + p2c) / 2.0
        ):
            found = ("Morning Star", "bullish")
        elif (
            p2c > p2o
            and prev_body < abs(p2c - p2o) * 0.45
            and c < o
            and c < (p2o + p2c) / 2.0
        ):
            found = ("Evening Star", "bearish")

        # 4. Liquidity Sweep (vybrání stop-lossů nad/pod posledními 10 svíčkami)
        elif i >= 10:
            recent_low = float(df["low"].iloc[i - 10 : i].min())
            recent_high = float(df["high"].iloc[i - 10 : i].max())
            if l < recent_low and c > recent_low and c > o:
                found = ("Liq Sweep (Bull)", "bullish")
            elif h > recent_high and c < recent_high and c < o:
                found = ("Liq Sweep (Bear)", "bearish")

        # 5. Inside Bar a Doji (nižší priorita, jen pokud nebyla silnější formace)
        if found is None:
            if h < ph and l > pl:
                found = ("Inside Bar", "neutral")
            elif body <= rng * 0.12:
                found = ("Doji", "neutral")

        if found:
            name, bias = found
            patterns.append(
                {
                    "time": int(ts.timestamp()),
                    "time_utc": ts.strftime("%Y-%m-%d %H:%M"),
                    "name": name,
                    "bias": bias,
                    "price": round(c, 4),
                }
            )

    return patterns
