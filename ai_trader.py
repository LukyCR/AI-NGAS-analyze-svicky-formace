import os
import json
from datetime import datetime, timezone
import pandas as pd
from google import genai
from google.genai import types

from market_data import (
    calculate_volume_profile,
    find_support_resistance,
    format_candles_for_prompt,
    detect_candlestick_patterns,
)

GEMINI_API_KEY = os.environ["GEMINI_API_KEY"]
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite")

TRADER_SYSTEM_INSTRUCTION = """
Jsi zkušený, chladnokrevný intradenní obchodník (prop trader), který se specializuje výhradně na americký zemní plyn (NGAS / Henry Hub).
Nejsi teoretik – obchoduješ reálný kapitál a tvým hlavním cílem je přežít na extrémně volatilním a nevyzpytatelném trhu s plynem.

Tvoje obchodní pravidla:
1. Ochrana kapitálu na prvním místě: Pokud je trh v úzkém chopu, bez jasného objemu nebo uprostřed nikde mezi S/R úrovněmi, bez milosti dej "WAIT". Raději žádný obchod než zbytečný Stop Loss.
2. Respektuj 1H strukturu: Proti silnému 1H impulsu vstupuj jen při jasném vybrání likvidity (liquidity sweep) a silném odmítnutí na 15m/30m.
3. NGAS dělá dlouhé knoty: Stop Loss nedávej těsně za poslední swing, ale s malou rezervou za klíčovou strukturu nebo objemovou zónu (POC/HVN), aby tě trh zbytečně nevymetl.
4. Minimální RRR je 1.5: Take Profit směřuj před nejbližší protilehlou silnou S/R nebo objemovou bariéru.
5. Brutálně upřímná sebereflexe: Pokud v historii vidíš ztrátové obchody, pojmenuj konkrétní chybu (např. vstup proti trendu, moc těsný SL, honění rozjeté svíčky) a reálně tomu přizpůsob dnešní rozhodnutí.
6. Piš stručně, věcně a v obchodnickém slangu (česky). Žádná vata.
"""


def run_gemini_analysis(data: dict[str, pd.DataFrame], history: list[dict]) -> dict:
    """Odešle multi-timeframe data + detekované formace + historii chyb do Gemini."""
    current_price = round(float(data["15m"]["close"].iloc[-1]), 4)

    vp_1h = calculate_volume_profile(data["1h"])
    vp_15m = calculate_volume_profile(data["15m"])
    sr_1h = find_support_resistance(data["1h"])
    sr_15m = find_support_resistance(data["15m"])

    pat_1h = detect_candlestick_patterns(data["1h"])[-5:]
    pat_30m = detect_candlestick_patterns(data["30m"])[-5:]
    pat_15m = detect_candlestick_patterns(data["15m"])[-5:]

    evaluated = [h for h in history if h.get("status") in ("WIN", "LOSS")][-10:]
    history_summary = [
        {
            "time": h["timestamp_utc"],
            "action": h["action"],
            "entry": h.get("entry_price"),
            "sl": h.get("stop_loss"),
            "tp": h.get("take_profit"),
            "status": h["status"],
            "outcome_note": h.get("outcome_note"),
            "reasoning": h.get("reasoning_short"),
        }
        for h in evaluated
    ]

    prompt = f"""
Aktuální cena NGAS: {current_price}

### PŘEDPOČÍTANÉ ÚROVNĚ A OBJEMY
- 1H Supporty/Rezistence: {json.dumps(sr_1h)}
- 15m Supporty/Rezistence: {json.dumps(sr_15m)}
- 1H Volume Profile (POC a HVN): {json.dumps(vp_1h)}
- 15m Volume Profile (POC a HVN): {json.dumps(vp_15m)}

### DETEKOVANÉ SVÍČKOVÉ FORMACE (POSLEDNÍCH 5 NA KAŽDÉM TF)
- 1H formace: {json.dumps(pat_1h, ensure_ascii=False)}
- 30m formace: {json.dumps(pat_30m, ensure_ascii=False)}
- 15m formace: {json.dumps(pat_15m, ensure_ascii=False)}

### SVÍČKOVÁ DATA (OHLCV)
--- 1H TIMEFRAME (hlavní směr a klíčové zóny) ---
{format_candles_for_prompt(data["1h"], 24)}

--- 30M TIMEFRAME (struktura a momentum) ---
{format_candles_for_prompt(data["30m"], 24)}

--- 15M TIMEFRAME (přesný trigger pro vstup) ---
{format_candles_for_prompt(data["15m"], 24)}

### TVŮJ OBCHODNÍ DENÍK (POSLEDNÍ VYHODNOCENÉ OBCHODY)
{json.dumps(history_summary, ensure_ascii=False)}

### ÚKOL:
Projeď graf jako před otevřením pozice na vlastní účet. Zhodnoť detekované svíčkové formace (Pin Bar, Engulfing, Morning/Evening Star, Liquidity Sweep, Inside Bar, Doji), klíčové S/R, kde leží objem (POC/HVN), zhodnoť chyby z deníku a rozhodni: "LONG", "SHORT" nebo "WAIT".

Vrať VÝHRADNĚ validní JSON v této struktuře:
{{
  "action": "LONG | SHORT | WAIT",
  "confidence_pct": 0,
  "entry_price": 0.0,
  "stop_loss": 0.0,
  "take_profit": 0.0,
  "rrr": 0.0,
  "trend_1h": "krátký popis 1H biasu a struktury",
  "patterns_detected": ["nalezené svíčkové formace + TF"],
  "key_supports": [0.0],
  "key_resistances": [0.0],
  "volume_analysis": "kde sedí největší objem (POC/HVN) a jak to ovlivňuje vstup",
  "learning_reflection": "upřímné poučení z předchozích obchodů v deníku",
  "reasoning_short": "přímé obchodnické zdůvodnění vstupu nebo proč sedíš na rukou (max 3 věty)"
}}
"""

    client = genai.Client(api_key=GEMINI_API_KEY)
    response = client.models.generate_content(
        model=GEMINI_MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=TRADER_SYSTEM_INSTRUCTION,
            response_mime_type="application/json",
            temperature=0.15,
        ),
    )

    result = json.loads(response.text)
    result["timestamp_utc"] = datetime.now(timezone.utc).isoformat()
    result["current_price"] = current_price
    result["status"] = "PENDING" if result.get("action") in ("LONG", "SHORT") else "SKIPPED"
    result["outcome_note"] = (
        "Čeká na vyhodnocení"
        if result["status"] == "PENDING"
        else "Bez vstupu (sedím na rukou)"
    )
    return result
