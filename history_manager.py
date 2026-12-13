import os
import json
from collections import defaultdict
from datetime import datetime, timedelta, timezone
import pandas as pd

from zoneinfo import ZoneInfo

PRAGUE_TZ = ZoneInfo("Europe/Prague")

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


def evaluate_forecast_accuracy(history: list[dict], df_1h: pd.DataFrame) -> list[dict]:
    """
    Porovná predikované 6h trajektorie (predicted_path_6h) se skutečnými 1H zavíracími cenami
    a uloží reálnou cestu i chybu (MAE, bias, směr) do history.json pro učení AI.
    """
    if df_1h.empty:
        return history

    now = datetime.now(timezone.utc)
    df_sorted = df_1h.sort_index()
    candle_times = df_sorted.index
    candle_closes = df_sorted["close"].to_numpy(dtype=float)

    for item in history:
        if item.get("forecast_complete"):
            continue

        pred_path = item.get("predicted_path_6h")
        if not isinstance(pred_path, list) or not pred_path:
            continue

        try:
            pred_time = datetime.fromisoformat(item["timestamp_utc"])
            if pred_time.tzinfo is None:
                pred_time = pred_time.replace(tzinfo=timezone.utc)
        except Exception:
            continue

        base_hour = pred_time.replace(minute=0, second=0, microsecond=0)
        existing_actual = item.get("actual_path_6h")
        if not isinstance(existing_actual, list) or len(existing_actual) != len(pred_path):
            actual_path = [None] * len(pred_path)
        else:
            actual_path = list(existing_actual)

        for idx in range(len(pred_path)):
            if actual_path[idx] is not None:
                continue
            target_ts = base_hour + timedelta(hours=idx + 1)
            diffs = abs((candle_times - target_ts).total_seconds())
            min_pos = int(diffs.argmin())
            if diffs[min_pos] <= 1800:
                actual_path[idx] = round(float(candle_closes[min_pos]), 4)

        item["actual_path_6h"] = actual_path

        pairs = [
            (float(p), float(a))
            for p, a in zip(pred_path, actual_path)
            if isinstance(p, (int, float)) and isinstance(a, (int, float))
        ]

        if pairs:
            abs_errors = [abs(p - a) for p, a in pairs]
            signed_errors = [p - a for p, a in pairs]
            mae = round(sum(abs_errors) / len(abs_errors), 4)
            bias = round(sum(signed_errors) / len(signed_errors), 4)

            start_price = item.get("current_price")
            direction_hit = None
            if isinstance(start_price, (int, float)):
                last_pred, last_actual = pairs[-1]
                pred_delta = last_pred - float(start_price)
                act_delta = last_actual - float(start_price)
                if pred_delta != 0 and act_delta != 0:
                    direction_hit = (pred_delta > 0) == (act_delta > 0)

            item["forecast_eval"] = {
                "points_evaluated": len(pairs),
                "total_points": len(pred_path),
                "mae": mae,
                "bias": bias,
                "direction_hit": direction_hit,
            }

        # Uzavřeme vyhodnocení, pokud máme všech 6 bodů nebo uplynulo > 72h (např. přes víkend)
        if all(a is not None for a in actual_path) or (now - pred_time).total_seconds() > 72 * 3600:
            item["forecast_complete"] = True

    return history


def compute_learning_stats(history: list[dict]) -> dict:
    """Spočítá statistiku úspěšnosti podle setupu, směru i přesnosti cenových predikcí."""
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

    # Statistika přesnosti 6h křivek (predikce vs. skutečnost)
    fc_items = [
        h["forecast_eval"]
        for h in history
        if isinstance(h.get("forecast_eval"), dict) and h["forecast_eval"].get("points_evaluated", 0) > 0
    ]
    if fc_items:
        avg_mae = round(sum(f["mae"] for f in fc_items) / len(fc_items), 4)
        avg_bias = round(sum(f["bias"] for f in fc_items) / len(fc_items), 4)
        dir_checks = [f["direction_hit"] for f in fc_items if isinstance(f.get("direction_hit"), bool)]
        dir_acc = round(sum(1 for d in dir_checks if d) / len(dir_checks) * 100, 1) if dir_checks else 0.0
    else:
        avg_mae, avg_bias, dir_acc = 0.0, 0.0, 0.0

    return {
        "total_evaluated": len(evaluated),
        "by_direction": _fmt(by_dir),
        "by_setup": _fmt(by_setup),
        "forecast_accuracy": {
            "evaluated_forecasts": len(fc_items),
            "avg_mae": avg_mae,
            "avg_bias": avg_bias,
            "direction_accuracy_pct": dir_acc,
        },
    }
