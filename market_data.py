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

        if lower_wick >= max(body * 2.0, rng * 0.55) and upper_wick <= rng * 0.25:
            found = ("Pin Bar (Bull)", "bullish")
        elif upper_wick >= max(body * 2.0, rng * 0.55) and lower_wick <= rng * 0.25:
            found = ("Pin Bar (Bear)", "bearish")
        elif pc < po and c > o and o <= pc and c >= po and body > prev_body * 1.05:
            found = ("Engulfing (Bull)", "bullish")
        elif pc > po and c < o and o >= pc and c <= po and body > prev_body * 1.05:
            found = ("Engulfing (Bear)", "bearish")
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
        elif i >= 10:
            recent_low = float(df["low"].iloc[i - 10 : i].min())
            recent_high = float(df["high"].iloc[i - 10 : i].max())
            if l < recent_low and c > recent_low and c > o:
                found = ("SFP / Sweep (Bull)", "bullish")
            elif h > recent_high and c < recent_high and c < o:
                found = ("SFP / Sweep (Bear)", "bearish")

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


def detect_institutional_pa(df: pd.DataFrame, swing_window: int = 3) -> dict:
    """
    Detekuje institucionální Price Action & Liquidity struktury:
    BOS, CHoCH/MSS, Order Blocks (OB), FVG/Imbalance, EQH/EQL, PDH/PDL,
    Quasimodo (QML) a Premium/Discount (50% Equilibrium).
    """
    df = df.sort_index()
    n = len(df)
    if n < 20:
        return {
            "structure_events": [],
            "fvgs": [],
            "order_blocks": [],
            "eqh": [],
            "eql": [],
            "qml": [],
            "pdh": None,
            "pdl": None,
            "equilibrium": None,
            "zone_status": "UNKNOWN",
        }

    # 1. Swing Highs & Swing Lows
    swing_highs: list[tuple[int, int, float]] = []
    swing_lows: list[tuple[int, int, float]] = []
    for i in range(swing_window, n - swing_window):
        hi = float(df["high"].iloc[i])
        lo = float(df["low"].iloc[i])
        ts = int(df.index[i].timestamp())
        if hi == float(df["high"].iloc[i - swing_window : i + swing_window + 1].max()):
            swing_highs.append((i, ts, hi))
        if lo == float(df["low"].iloc[i - swing_window : i + swing_window + 1].min()):
            swing_lows.append((i, ts, lo))

    # 2. BOS & CHoCH/MSS + Order Blocks
    structure_events: list[dict] = []
    order_blocks: list[dict] = []
    trend = None  # "bull" | "bear"
    last_sh = swing_highs[0] if swing_highs else None
    last_sl = swing_lows[0] if swing_lows else None

    sh_idx_map = {idx: (ts, val) for idx, ts, val in swing_highs}
    sl_idx_map = {idx: (ts, val) for idx, ts, val in swing_lows}

    for i in range(swing_window + 1, n):
        if i - 1 in sh_idx_map:
            last_sh = (i - 1, sh_idx_map[i - 1][0], sh_idx_map[i - 1][1])
        if i - 1 in sl_idx_map:
            last_sl = (i - 1, sl_idx_map[i - 1][0], sl_idx_map[i - 1][1])

        close_i = float(df["close"].iloc[i])
        ts_i = int(df.index[i].timestamp())

        if last_sh and close_i > last_sh[2]:
            ev_type = "CHoCH (Bull)" if trend == "bear" else "BOS (Bull)"
            structure_events.append(
                {
                    "time": ts_i,
                    "type": ev_type,
                    "bias": "bullish",
                    "price": round(last_sh[2], 4),
                }
            )
            # Hledání nejlepšího Bullish Order Blocku (poslední medvědí svíčka před silným impulsním pohybem)
            for j in range(i - 1, max(0, i - 12), -1):
                j_open = float(df["open"].iloc[j])
                j_close = float(df["close"].iloc[j])
                if j_close < j_open:
                    mitigated = False
                    ob_low = float(df["low"].iloc[j])
                    for k in range(j + 1, i + 1):
                        if float(df["low"].iloc[k]) < ob_low:
                            mitigated = True
                            break
                    if not mitigated or j == i - 1:
                        order_blocks.append(
                            {
                                "bias": "bullish",
                                "high": round(float(df["high"].iloc[j]), 4),
                                "low": round(float(df["low"].iloc[j]), 4),
                                "mid": round(float((df["high"].iloc[j] + df["low"].iloc[j]) / 2.0), 4),
                                "time": int(df.index[j].timestamp()),
                                "mitigated": mitigated,
                            }
                        )
                        break
            trend = "bull"
            last_sh = None

        elif last_sl and close_i < last_sl[2]:
            ev_type = "CHoCH (Bear)" if trend == "bull" else "BOS (Bear)"
            structure_events.append(
                {
                    "time": ts_i,
                    "type": ev_type,
                    "bias": "bearish",
                    "price": round(last_sl[2], 4),
                }
            )
            # Hledání nejlepšího Bearish Order Blocku (poslední býčí svíčka před propadem)
            for j in range(i - 1, max(0, i - 12), -1):
                j_open = float(df["open"].iloc[j])
                j_close = float(df["close"].iloc[j])
                if j_close > j_open:
                    mitigated = False
                    ob_high = float(df["high"].iloc[j])
                    for k in range(j + 1, i + 1):
                        if float(df["high"].iloc[k]) > ob_high:
                            mitigated = True
                            break
                    if not mitigated or j == i - 1:
                        order_blocks.append(
                            {
                                "bias": "bearish",
                                "high": round(float(df["high"].iloc[j]), 4),
                                "low": round(float(df["low"].iloc[j]), 4),
                                "mid": round(float((df["high"].iloc[j] + df["low"].iloc[j]) / 2.0), 4),
                                "time": int(df.index[j].timestamp()),
                                "mitigated": mitigated,
                            }
                        )
                        break
            trend = "bear"
            last_sl = None

    # 3. Nevyplněné FVG (Fair Value Gap / Imbalance) za posledních 40 svíček
    fvgs: list[dict] = []
    start_fvg = max(2, n - 40)
    for i in range(start_fvg, n):
        h_prev2 = float(df["high"].iloc[i - 2])
        l_prev2 = float(df["low"].iloc[i - 2])
        h_curr = float(df["high"].iloc[i])
        l_curr = float(df["low"].iloc[i])

        if l_curr > h_prev2:
            # Kontrola, zda FVG nebyl později zcela vyplněn
            subsequent_low = float(df["low"].iloc[i + 1 :].min()) if i + 1 < n else l_curr
            if subsequent_low > h_prev2:
                fvgs.append(
                    {
                        "bias": "bullish",
                        "top": round(l_curr, 4),
                        "bottom": round(h_prev2, 4),
                        "mid": round((l_curr + h_prev2) / 2.0, 4),
                        "time": int(df.index[i - 1].timestamp()),
                    }
                )
        elif h_curr < l_prev2:
            subsequent_high = float(df["high"].iloc[i + 1 :].max()) if i + 1 < n else h_curr
            if subsequent_high < l_prev2:
                fvgs.append(
                    {
                        "bias": "bearish",
                        "top": round(l_prev2, 4),
                        "bottom": round(h_curr, 4),
                        "mid": round((l_prev2 + h_curr) / 2.0, 4),
                        "time": int(df.index[i - 1].timestamp()),
                    }
                )

    # 4. Equal Highs (EQH) & Equal Lows (EQL) – tolerance 0.15 %
    eqh: list[float] = []
    for a in range(len(swing_highs)):
        for b in range(a + 1, len(swing_highs)):
            p1, p2 = swing_highs[a][2], swing_highs[b][2]
            if abs(p1 - p2) / max(p1, 1e-6) <= 0.0015:
                eqh.append(round((p1 + p2) / 2.0, 4))
    eqh = sorted(set(eqh))[-2:]

    eql: list[float] = []
    for a in range(len(swing_lows)):
        for b in range(a + 1, len(swing_lows)):
            p1, p2 = swing_lows[a][2], swing_lows[b][2]
            if abs(p1 - p2) / max(p1, 1e-6) <= 0.0015:
                eql.append(round((p1 + p2) / 2.0, 4))
    eql = sorted(set(eql))[:2]

    # 5. Quasimodo (QML) – detekce posledního HH->LL nebo LL->HH
    qml: list[dict] = []
    if len(swing_highs) >= 2 and len(swing_lows) >= 2:
        sh1, sh2 = swing_highs[-2], swing_highs[-1]
        sl1, sl2 = swing_lows[-2], swing_lows[-1]
        if sh2[2] > sh1[2] and sl2[2] < sl1[2] and sl2[0] > sh2[0]:
            qml.append({"bias": "bearish", "price": round(sh1[2], 4), "label": "Bear QML"})
        if sl2[2] < sl1[2] and sh2[2] > sh1[2] and sh2[0] > sl2[0]:
            qml.append({"bias": "bullish", "price": round(sl1[2], 4), "label": "Bull QML"})

    # 6. Previous Day High / Low (PDH / PDL)
    dates = sorted(set(df.index.date))
    pdh, pdl = None, None
    if len(dates) >= 2:
        prev_day = dates[-2]
        prev_df = df[df.index.date == prev_day]
        if not prev_df.empty:
            pdh = round(float(prev_df["high"].max()), 4)
            pdl = round(float(prev_df["low"].min()), 4)

    # 7. Premium / Discount & 50% Equilibrium za posledních 60 svíček
    recent_range = df.tail(60)
    rng_high = float(recent_range["high"].max())
    rng_low = float(recent_range["low"].min())
    eq = round((rng_high + rng_low) / 2.0, 4)
    curr_close = float(df["close"].iloc[-1])
    zone_status = "PREMIUM (nad 50%)" if curr_close > eq else "DISCOUNT (pod 50%)"

    return {
        "structure_events": structure_events[-8:],
        "fvgs": fvgs[-3:],
        "order_blocks": order_blocks[-3:],
        "eqh": eqh,
        "eql": eql,
        "qml": qml,
        "pdh": pdh,
        "pdl": pdl,
        "equilibrium": eq,
        "zone_status": zone_status,
    }
