import os
import json
import time
from datetime import datetime, timezone
import pandas as pd
from google import genai
from google.genai import types, errors

from market_data import (
    calculate_volume_profile,
    find_support_resistance,
    format_candles_for_prompt,
    detect_candlestick_patterns,
    detect_institutional_pa,
)
from history_manager import compute_learning_stats

GEMINI_API_KEY = os.environ["GEMINI_API_KEY"]
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite")
GEMINI_FALLBACK_MODELS = os.environ.get(
    "GEMINI_FALLBACK_MODELS",
    "gemini-2.5-flash-lite,gemini-2.5-flash",
)

TRADER_SYSTEM_INSTRUCTION = """
Jsi zkušený, chladnokrevný intradenní obchodník (prop trader), specializovaný na americký zemní plyn (FX:NGAS) a institucionální Price Action (SMC / Liquidity).
Nejsi teoretik – obchoduješ reálný kapitál na extrémně volatilním trhu s plynem.

Tvoje obchodní pravidla:
1. Institucionální Price Action: Hledej konkrétní setupy – QM (Quasimodo), Order Block (OB), FVG / Imbalance, Breaker/Mitigation Block, Liquidity Sweep / SFP nad EQH/EQL nebo PDH/PDL, BOS / CHoCH / MSS a Premium/Discount zóny.
2. Ochrana kapitálu na prvním místě: V chopu uprostřed nikde (kolem 50% equilibrium bez vybrání likvidity) dej "WAIT".
3. NGAS dělá dlouhé knoty: Stop Loss umisťuj s rezervou za Order Block, swing nebo likviditní zónu.
4. Minimální RRR je 1.5: Take Profit směřuj k protilehlé likviditě (EQH/EQL, PDH/PDL, nevyplněný FVG nebo POC).
5. Učení z vlastního deníku a chyb predikce: Aktivně vyhodnocuj statistiku úspěšnosti podle setupů i přesnost svých předchozích cenových křivek (MAE a Bias). Pokud máš kladný Bias (přestřeluješ nahoru / příliš býčí), koriguj své odhady směrem dolů; pokud záporný Bias (podstřeluješ / příliš medvědí), koriguj směrem nahoru.
6. Predikce budoucí trajektorie: Vždy vygeneruj realistickou 6hodinovou predikci pohybu ceny (6 bodů po 1 hodině), zkalibrovanou podle tvých minulých odchylek.
7. Piš stručně, věcně a v obchodnickém slangu (česky).
"""


def _get_model_chain() -> list[str]:
    """Sestaví seznam modelů bez duplicit: primární model + záložní modely."""
    raw_list = [GEMINI_MODEL] + [
        m.strip() for m in GEMINI_FALLBACK_MODELS.split(",") if m.strip()
    ]
    seen = set()
    chain = []
    for m in raw_list:
        if m not in seen:
            seen.add(m)
            chain.append(m)
    return chain


def _call_gemini_with_fallback(client: genai.Client, prompt: str) -> tuple[dict, str]:
    """Zavolá primární model a při 429/503/výpadku přepne na záložní modely."""
    models_to_try = _get_model_chain()
    last_error = None

    for model_name in models_to_try:
        for attempt in range(1, 3):
            try:
                print(f"[AI] Zkouším model: {model_name} (pokus {attempt}/2)")
                response = client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        system_instruction=TRADER_SYSTEM_INSTRUCTION,
                        response_mime_type="application/json",
                        temperature=0.15,
                    ),
                )
                result = json.loads(response.text)
                print(f"[AI] Úspěch s modelem: {model_name}")
                return result, model_name

            except errors.APIError as e:
                last_error = e
                code = getattr(e, "code", None)
                print(f"[WARN] Model {model_name} selhal (HTTP {code}): {e}")
                # Při vyčerpání kvóty (429) nebo neexistujícím modelu (404/400) hned přepneme
                if code in (429, 404, 400):
                    break
                # Při dočasném přetížení (503/500) dáme ještě jeden pokus po pauze
                if attempt < 2:
                    time.sleep(5)

            except Exception as e:
                last_error = e
                print(f"[WARN] Neočekávaná chyba u modelu {model_name}: {e}")
                if attempt < 2:
                    time.sleep(3)

    raise RuntimeError(
        f"Všechny Gemini modely ({', '.join(models_to_try)}) selhaly. Poslední chyba: {last_error}"
    )


def run_gemini_analysis(data: dict[str, pd.DataFrame], history: list[dict]) -> dict:
    """Odešle multi-timeframe data + SMC/PA struktury + statistiky učení a chyb křivek do Gemini."""
    current_price = round(float(data["15m"]["close"].iloc[-1]), 4)

    vp_1h = calculate_volume_profile(data["1h"])
    vp_15m = calculate_volume_profile(data["15m"])
    sr_1h = find_support_resistance(data["1h"])
    sr_15m = find_support_resistance(data["15m"])

    pat_1h = detect_candlestick_patterns(data["1h"])[-5:]
    pat_30m = detect_candlestick_patterns(data["30m"])[-5:]
    pat_15m = detect_candlestick_patterns(data["15m"])[-5:]

    pa_1h = detect_institutional_pa(data["1h"])
    pa_15m = detect_institutional_pa(data["15m"])

    learning_stats = compute_learning_stats(history)
    evaluated = [h for h in history if h.get("status") in ("WIN", "LOSS")][-10:]
    history_summary = [
        {
            "time": h["timestamp_utc"],
            "action": h["action"],
            "setup_type": h.get("setup_type", "Neuvedený"),
            "entry": h.get("entry_price"),
            "sl": h.get("stop_loss"),
            "tp": h.get("take_profit"),
            "status": h["status"],
            "outcome_note": h.get("outcome_note"),
            "reasoning": h.get("reasoning_short"),
        }
        for h in evaluated
    ]

    recent_forecasts = [
        {
            "time": h["timestamp_utc"][:16],
            "start_price": h.get("current_price"),
            "predicted_6h": h.get("predicted_path_6h"),
            "actual_6h": h.get("actual_path_6h"),
            "eval": h.get("forecast_eval"),
        }
        for h in history
        if isinstance(h.get("forecast_eval"), dict)
    ][-6:]

    prompt = f"""
Aktuální cena FX:NGAS: {current_price}

### 1. INSTITUCIONÁLNÍ PRICE ACTION & LIKVIDITA (DETEKOVÁNO)
- 1H SMC/PA (BOS/CHoCH, OB, FVG, EQH/EQL, QML, PDH/PDL, Equilibrium):
{json.dumps(pa_1h, ensure_ascii=False)}

- 15m SMC/PA:
{json.dumps(pa_15m, ensure_ascii=False)}

### 2. SUPPORTY, REZISTENCE & VOLUME PROFILE
- 1H S/R: {json.dumps(sr_1h)} | 1H Volume Profile: {json.dumps(vp_1h)}
- 15m S/R: {json.dumps(sr_15m)} | 15m Volume Profile: {json.dumps(vp_15m)}

### 3. SVÍČKOVÉ FORMACE (POSLEDNÍCH 5)
- 1H: {json.dumps(pat_1h, ensure_ascii=False)}
- 30m: {json.dumps(pat_30m, ensure_ascii=False)}
- 15m: {json.dumps(pat_15m, ensure_ascii=False)}

### 4. SVÍČKOVÁ DATA (OHLCV)
--- 1H TIMEFRAME ---
{format_candles_for_prompt(data["1h"], 24)}

--- 30M TIMEFRAME ---
{format_candles_for_prompt(data["30m"], 24)}

--- 15M TIMEFRAME ---
{format_candles_for_prompt(data["15m"], 24)}

### 5. STATISTIKA UČENÍ, OBCHODY & PREDIKCE VS. SKUTEČNOST
Celkové statistiky (setupy + přesnost křivek MAE/Bias):
{json.dumps(learning_stats, ensure_ascii=False)}

Posledních 6 srovnání tvých predikcí se skutečnou cenou (kladný bias = přestřelil jsi nahoru, záporný = podstřelil jsi dolů):
{json.dumps(recent_forecasts, ensure_ascii=False)}

Posledních 10 vyhodnocených obchodů:
{json.dumps(history_summary, ensure_ascii=False)}

### ÚKOL:
1. Identifikuj hlavní institucionální setup (např. "OB + FVG Retest", "QM Reversal", "Liquidity Sweep + CHoCH", "SFP na PDH/PDL", "Fakeout / SR Flip", "Chop / Bez setupu").
2. Pouč se z minulých obchodů i ze svých chyb v predikci ceny (MAE / Bias) a napiš konkrétní korekci do `learning_reflection`.
3. Rozhodni o pozici ("LONG", "SHORT", "WAIT") a vygeneruj zkalibrovanou 6hodinovou trajektorii (`predicted_path_6h`) – přesně 6 cenových bodů po 1 hodině (`+1h` až `+6h` od aktuální ceny {current_price}).

Vrať VÝHRADNĚ validní JSON v této struktuře:
{{
  "action": "LONG | SHORT | WAIT",
  "setup_type": "název institucionálního setupu",
  "confidence_pct": 0,
  "entry_price": 0.0,
  "stop_loss": 0.0,
  "take_profit": 0.0,
  "rrr": 0.0,
  "trend_1h": "krátký popis 1H biasu, struktury (BOS/CHoCH) a Premium/Discount zóny",
  "patterns_detected": ["nalezené svíčkové a SMC/PA formace + TF"],
  "key_supports": [0.0],
  "key_resistances": [0.0],
  "volume_analysis": "kde sedí největší objem (POC/HVN) a likvidita (EQH/EQL/PDH/PDL)",
  "learning_reflection": "konkrétní poučení ze statistik obchodů i z odchylek predikce vs. skutečnost (MAE/Bias)",
  "reasoning_short": "přímé obchodnické zdůvodnění vstupu nebo proč sedíš na rukou (max 3 věty)",
  "predicted_path_6h": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
}}
"""

    client = genai.Client(api_key=GEMINI_API_KEY)
    result, used_model = _call_gemini_with_fallback(client, prompt)

    result["model_used"] = used_model
    result["timestamp_utc"] = datetime.now(timezone.utc).isoformat()
    result["current_price"] = current_price
    result["status"] = "PENDING" if result.get("action") in ("LONG", "SHORT") else "SKIPPED"
    result["outcome_note"] = (
        "Čeká na vyhodnocení"
        if result["status"] == "PENDING"
        else "Bez vstupu (sedím na rukou)"
    )

    raw_path = result.get("predicted_path_6h")
    if isinstance(raw_path, list):
        clean_path = [
            round(float(x), 4)
            for x in raw_path
            if isinstance(x, (int, float)) and x > 0
        ][:6]
    else:
        clean_path = []
    result["predicted_path_6h"] = clean_path
    return result
