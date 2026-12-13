import os
import json
from collections import defaultdict
from datetime import datetime, timezone
import pandas as pd

HISTORY_FILE = "history.json"
MAX_HISTORY_ITEMS = 200


def load_history() -> list[dict]:
    """Načte historii predikcí z JSON souboru."""
    if not os.path.exists(HISTORY_FILE):
        return []
    with open(HISTORY_FILE, "r", encoding="utf-8") as f:
        try:
            return json.load(f)
        except json.JSONDecodeError:
            return []


def save_history(history: list[dict]) -> None:
    """Uloží posledních N záznamů zpět do JSON souboru."""
    trimmed = history[-MAX_HISTORY_ITEMS:]
    with open(HISTORY_FILE, "w", encoding="utf-8") as f:
        json.dump(trimmed, f, indent=2, ensure_ascii=False)


def evaluate_history(history: list[dict], df_15m: pd.DataFrame) -> list[dict]:
    """Vyhodnotí nevyřízené predikce (PENDING) podle reálného průběhu 15m svíček."""
    now = datetime.now(timezone.utc)

    for item in history:
        if item.get("status") != "PENDING":
            continue

        direction = item.get("action", "WAIT")
        if direction not in ("LONG", "SHORT"):
            item["status"] = "SKIPPED"
            item["outcome_note"] = "Bez vstupu (WAIT)"
            continue

        pred_time = datetime.fromisoformat(item["timestamp_utc"])
        future_candles = df_15m[df_15m.index > pred_time]
        if future_candles.empty:
            continue

        entry = item.get("entry_price")
        sl = item.get("stop_loss")
        tp = item.get("take_profit")
        if not all(isinstance(v, (int, float)) for v in [entry, sl, tp]):
            continue

        hit_status = None
        for ts, c in future_candles.iterrows():
            ts_str = ts.strftime("%m-%d %H:%M")
            if direction == "LONG":
                if c["low"] <= sl:
                    hit_status = ("LOSS", f"Zasažen SL ({sl}) na svíčce {ts_str}")
                    break
                if c["high"] >= tp:
                    hit_status = ("WIN", f"Zasažen TP ({tp}) na svíčce {ts_str}")
                    break
            elif direction == "SHORT":
                if c["high"] >= sl:
                    hit_status = ("LOSS", f"Zasažen SL ({sl}) na svíčce {ts_str}")
                    break
                if c["low"] <= tp:
                    hit_status = ("WIN", f"Zasažen TP ({tp}) na svíčce {ts_str}")
                    break

        if hit_status:
            item["status"], item["outcome_note"] = hit_status
        elif (now - pred_time).total_seconds() > 6 * 3600:
            last_close = float(df_15m["close"].iloc[-1])
            pnl = (last_close - entry) if direction == "LONG" else (entry - last_close)
            item["status"] = "WIN" if pnl > 0 else "LOSS"
            item["outcome_note"] = f"Expirace 6h, zavřeno na {last_close:.4f} (PnL: {pnl:+.4f})"

    return history


def compute_learning_stats(history: list[dict]) -> dict:
    """Spočítá statistiku úspěšnosti podle typu Price Action setupu a směru pro učení AI."""
    evaluated = [h for h in history if h.get("status") in ("WIN", "LOSS")]
    by_setup = defaultdict(lambda: {"wins": 0, "losses": 0})
    by_dir = defaultdict(lambda: {"wins": 0, "losses": 0})

    for h in evaluated:
        key = "wins" if h["status"] == "WIN" else "losses"
        setup = h.get("setup_type") or "Neuvedený setup"
        direction = h.get("action") or "UNKNOWN"
        by_setup[setup][key] += 1
        by_dir[direction][key] += 1

    def _fmt(bucket: dict) -> dict:
        out = {}
        for k, v in bucket.items():
            total = v["wins"] + v["losses"]
            out[k] = {
                "wins": v["wins"],
                "losses": v["losses"],
                "win_rate_pct": round(v["wins"] / total * 100, 1) if total else 0.0,
            }
        return out

    return {
        "total_evaluated": len(evaluated),
        "by_direction": _fmt(by_dir),
        "by_setup": _fmt(by_setup),
    }
