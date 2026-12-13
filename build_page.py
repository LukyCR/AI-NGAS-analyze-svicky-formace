import html
import json
import pandas as pd

from market_data import (
    get_market_data,
    calculate_volume_profile,
    find_support_resistance,
    detect_candlestick_patterns,
)
from history_manager import load_history, save_history, evaluate_history
from ai_trader import run_gemini_analysis, GEMINI_MODEL

HTML_FILE = "index.html"


def df_to_chart_candles(df: pd.DataFrame) -> list[dict]:
    """Převede DataFrame se svíčkami do formátu pro Lightweight Charts."""
    candles = []
    seen_times = set()
    for ts, row in df.sort_index().iterrows():
        t = int(ts.timestamp())
        if t in seen_times:
            continue
        seen_times.add(t)
        candles.append(
            {
                "time": t,
                "open": round(float(row["open"]), 4),
                "high": round(float(row["high"]), 4),
                "low": round(float(row["low"]), 4),
                "close": round(float(row["close"]), 4),
            }
        )
    return candles


def safe_json_for_script(obj) -> str:
    """Bezpečně serializuje JSON pro vložení do <script> tagu."""
    return json.dumps(obj, ensure_ascii=False).replace("</", "<\\/")


def build_levels_payload(data: dict[str, pd.DataFrame]) -> dict:
    """Připraví předpočítané S/R úrovně a Volume Profile POC pro 1h a 15m."""
    levels = {}
    for tf in ("1h", "15m"):
        vp = calculate_volume_profile(data[tf])
        sr = find_support_resistance(data[tf])
        levels[tf] = {
            "poc": vp.get("poc"),
            "supports": sr.get("supports", []),
            "resistances": sr.get("resistances", []),
        }
    return levels


def generate_html(
    history: list[dict], data: dict[str, pd.DataFrame], source: str
) -> None:
    """Vygeneruje statickou HTML stránku s grafem predikcí, S/R + POC a svíčkových formací."""
    latest = history[-1]
    evaluated = [h for h in history if h.get("status") in ("WIN", "LOSS")]
    wins = sum(1 for h in evaluated if h["status"] == "WIN")
    win_rate = (wins / len(evaluated) * 100) if evaluated else 0.0

    action = latest.get("action", "WAIT")
    badge_color = {"LONG": "#16a34a", "SHORT": "#dc2626", "WAIT": "#ca8a04"}.get(
        action, "#64748b"
    )

    patterns_html = "".join(
        f"<li>{html.escape(str(p))}</li>"
        for p in latest.get("patterns_detected", [])
    )

    recent_start = max(0, len(history) - 50)
    rows_html = ""
    for idx in range(len(history) - 1, recent_start - 1, -1):
        item = history[idx]
        st = item.get("status", "PENDING")
        st_color = {
            "WIN": "#22c55e",
            "LOSS": "#ef4444",
            "PENDING": "#38bdf8",
        }.get(st, "#94a3b8")
        ts_short = item.get("timestamp_utc", "")[:16].replace("T", " ")
        rows_html += f"""
        <tr class="history-row" data-idx="{idx}" onclick="selectPrediction({idx})">
            <td>{html.escape(ts_short)} UTC</td>
            <td><strong>{html.escape(str(item.get('action')))}</strong></td>
            <td>{item.get('entry_price', '-')}</td>
            <td>{item.get('stop_loss', '-')}</td>
            <td>{item.get('take_profit', '-')}</td>
            <td style="color:{st_color}; font-weight:bold;">{html.escape(st)}</td>
            <td>{html.escape(str(item.get('outcome_note', '')))}</td>
        </tr>
        """

    candles_payload = {
        "1h": df_to_chart_candles(data["1h"]),
        "15m": df_to_chart_candles(data["15m"]),
    }
    levels_payload = build_levels_payload(data)
    patterns_payload = {
        "1h": detect_candlestick_patterns(data["1h"]),
        "15m": detect_candlestick_patterns(data["15m"]),
    }

    template = """<!DOCTYPE html>
<html lang="cs">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>NGAS AI Trader Dashboard</title>
    <script src="https://unpkg.com/lightweight-charts@4.2.0/dist/lightweight-charts.standalone.production.js"></script>
    <style>
        body { font-family: system-ui, -apple-system, sans-serif; background: #0f172a; color: #e2e8f0; margin: 0; padding: 24px; }
        .container { max-width: 1180px; margin: 0 auto; }
        .header { display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 12px; border-bottom: 1px solid #1e293b; padding-bottom: 16px; }
        .badge { background: __BADGE_COLOR__; color: #fff; padding: 8px 18px; border-radius: 8px; font-size: 1.25rem; font-weight: 700; }
        .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 16px; margin: 20px 0; }
        .card { background: #1e293b; padding: 18px; border-radius: 12px; border: 1px solid #334155; }
        .label { font-size: 0.85rem; color: #94a3b8; margin-bottom: 6px; }
        .value { font-size: 1.4rem; font-weight: 700; }
        .section { background: #1e293b; padding: 20px; border-radius: 12px; border: 1px solid #334155; margin-bottom: 20px; }
        h2 { margin-top: 0; font-size: 1.15rem; color: #38bdf8; }
        table { width: 100%; border-collapse: collapse; font-size: 0.9rem; }
        th, td { text-align: left; padding: 10px; border-bottom: 1px solid #334155; }
        th { color: #94a3b8; }
        .history-row { cursor: pointer; transition: background 0.15s; }
        .history-row:hover { background: #26354d; }
        .history-row.active-row { background: #1d4ed833; outline: 1px solid #38bdf8; }
        .meta { font-size: 0.85rem; color: #94a3b8; }
        .chart-toolbar { display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 10px; margin-bottom: 12px; }
        .btn-group { display: flex; gap: 8px; align-items: center; flex-wrap: wrap; }
        .btn { background: #0f172a; color: #cbd5e1; border: 1px solid #334155; padding: 6px 12px; border-radius: 6px; cursor: pointer; font-size: 0.85rem; }
        .btn.active { background: #0284c7; color: #fff; border-color: #0284c7; }
        #tv-chart { width: 100%; height: 480px; border-radius: 8px; overflow: hidden; }
        .selected-detail { margin-top: 12px; padding: 12px 14px; background: #0f172a; border: 1px solid #334155; border-radius: 8px; font-size: 0.9rem; }
        .legend { display: flex; gap: 14px; flex-wrap: wrap; font-size: 0.82rem; color: #94a3b8; }
        .dot { display: inline-block; width: 10px; height: 10px; border-radius: 50%; margin-right: 5px; }
    </style>
</head>
<body>
<div class="container">
    <div class="header">
        <div>
            <h1 style="margin:0;">NGAS Intraday AI Trader (1H / 30m / 15m)</h1>
            <div class="meta">Aktualizováno: __UPDATED_AT__ UTC | Zdroj: __SOURCE__ | Model: __MODEL__</div>
        </div>
        <div class="badge">__ACTION__ (__CONFIDENCE__%)</div>
    </div>

    <div class="grid">
        <div class="card"><div class="label">Aktuální cena</div><div class="value">__CURRENT_PRICE__</div></div>
        <div class="card"><div class="label">Vstup (Entry)</div><div class="value">__ENTRY_PRICE__</div></div>
        <div class="card"><div class="label">Stop Loss</div><div class="value" style="color:#f87171;">__STOP_LOSS__</div></div>
        <div class="card"><div class="label">Take Profit (RRR __RRR__)</div><div class="value" style="color:#4ade80;">__TAKE_PROFIT__</div></div>
        <div class="card"><div class="label">Historický Win Rate</div><div class="value">__WIN_RATE__% (__WINS__/__TOTAL_EVAL__)</div></div>
    </div>

    <div class="section">
        <div class="chart-toolbar">
            <div>
                <h2 style="margin-bottom:4px;">Graf NGAS &amp; Historie AI predikcí</h2>
                <div class="legend">
                    <span><span class="dot" style="background:#22c55e;"></span>LONG / Bull formace</span>
                    <span><span class="dot" style="background:#ef4444;"></span>SHORT / Bear formace</span>
                    <span><span class="dot" style="background:#eab308;"></span>WAIT</span>
                    <span><span class="dot" style="background:#14b8a6;"></span>Support</span>
                    <span><span class="dot" style="background:#f97316;"></span>Rezistence</span>
                    <span><span class="dot" style="background:#a855f7;"></span>POC</span>
                </div>
            </div>
            <div class="btn-group">
                <button class="btn active" id="btn-1h" onclick="setTimeframe('1h')">1H</button>
                <button class="btn" id="btn-15m" onclick="setTimeframe('15m')">15m</button>
                <button class="btn active" id="btn-levels" onclick="toggleLevels()">S/R + POC</button>
                <button class="btn active" id="btn-patterns" onclick="togglePatterns()">Formace</button>
                <label class="btn" style="display:flex; align-items:center; gap:6px;">
                    <input type="checkbox" id="toggle-wait" checked onchange="renderMarkers()"> WAIT
                </label>
            </div>
        </div>
        <div id="tv-chart"></div>
        <div id="selected-detail" class="selected-detail"></div>
    </div>

    <div class="section">
        <h2>Aktuální obchodní plán &amp; 1H Kontext</h2>
        <p><strong>1H Bias:</strong> __TREND_1H__</p>
        <p><strong>Rozhodnutí tradera:</strong> __REASONING__</p>
    </div>

    <div class="grid" style="grid-template-columns: repeat(auto-fit, minmax(300px, 1fr));">
        <div class="section" style="margin-bottom:0;">
            <h2>Svíčkové formace &amp; S/R zóny</h2>
            <ul>__PATTERNS__</ul>
            <p><strong>Supporty:</strong> __SUPPORTS__</p>
            <p><strong>Rezistence:</strong> __RESISTANCES__</p>
        </div>
        <div class="section" style="margin-bottom:0;">
            <h2>Objemy (Volume Profile) &amp; Sebereflexe AI</h2>
            <p><strong>Objemy:</strong> __VOLUME_ANALYSIS__</p>
            <p><strong>Poučení z deníku:</strong> __LEARNING_REFLECTION__</p>
        </div>
    </div>

    <div class="section" style="margin-top:20px; overflow-x:auto;">
        <h2>Historie predikcí (posledních 50 – klikni pro zobrazení v grafu)</h2>
        <table>
            <thead>
                <tr><th>Čas</th><th>Akce</th><th>Entry</th><th>SL</th><th>TP</th><th>Výsledek</th><th>Poznámka</th></tr>
            </thead>
            <tbody>__ROWS__</tbody>
        </table>
    </div>
</div>

<script>
const CANDLES = __CANDLES_JSON__;
const HISTORY = __HISTORY_JSON__;
const LEVELS = __LEVELS_JSON__;
const PATTERNS = __PATTERNS_JSON__;

let currentTf = "1h";
let selectedIdx = HISTORY.length - 1;
let showLevels = true;
let showPatterns = true;
let tradePriceLines = [];
let levelPriceLines = [];

const chartContainer = document.getElementById("tv-chart");
const chart = LightweightCharts.createChart(chartContainer, {
    layout: { background: { color: "#0f172a" }, textColor: "#cbd5e1" },
    grid: { vertLines: { color: "#1e293b" }, horzLines: { color: "#1e293b" } },
    crosshair: { mode: LightweightCharts.CrosshairMode.Normal },
    rightPriceScale: { borderColor: "#334155" },
    timeScale: { borderColor: "#334155", timeVisible: true, secondsVisible: false },
});

const candleSeries = chart.addCandlestickSeries({
    upColor: "#22c55e",
    downColor: "#ef4444",
    borderVisible: false,
    wickUpColor: "#22c55e",
    wickDownColor: "#ef4444",
});

function snapToCandleTime(isoTimestamp, candles) {
    if (!candles.length) return null;
    const target = Math.floor(new Date(isoTimestamp).getTime() / 1000);
    if (Number.isNaN(target)) return null;
    const first = candles[0].time;
    const last = candles[candles.length - 1].time;
    if (target < first - 3600) return null;
    if (target > last) return last;

    let closest = candles[0].time;
    let minDiff = Math.abs(target - closest);
    for (let i = 1; i < candles.length; i++) {
        const diff = Math.abs(target - candles[i].time);
        if (diff < minDiff) {
            minDiff = diff;
            closest = candles[i].time;
        }
    }
    return closest;
}

function renderMarkers() {
    const candles = CANDLES[currentTf] || [];
    const showWait = document.getElementById("toggle-wait").checked;
    const markers = [];

    if (showPatterns) {
        const tfPatterns = PATTERNS[currentTf] || [];
        tfPatterns.forEach(p => {
            if (p.bias === "bullish") {
                markers.push({
                    time: p.time,
                    position: "belowBar",
                    color: "#4ade80",
                    shape: "square",
                    text: p.name,
                });
            } else if (p.bias === "bearish") {
                markers.push({
                    time: p.time,
                    position: "aboveBar",
                    color: "#fb7185",
                    shape: "square",
                    text: p.name,
                });
            } else {
                markers.push({
                    time: p.time,
                    position: "aboveBar",
                    color: "#94a3b8",
                    shape: "circle",
                    text: p.name,
                });
            }
        });
    }

    HISTORY.forEach((item, idx) => {
        const action = item.action || "WAIT";
        if (action === "WAIT" && !showWait) return;

        const snappedTime = snapToCandleTime(item.timestamp_utc, candles);
        if (snappedTime === null) return;

        const statusTag = item.status && item.status !== "SKIPPED" ? ` (${item.status})` : "";
        let marker = { time: snappedTime, text: `${action}${statusTag}` };

        if (action === "LONG") {
            marker.position = "belowBar";
            marker.color = "#22c55e";
            marker.shape = "arrowUp";
        } else if (action === "SHORT") {
            marker.position = "aboveBar";
            marker.color = "#ef4444";
            marker.shape = "arrowDown";
        } else {
            marker.position = "aboveBar";
            marker.color = "#eab308";
            marker.shape = "circle";
        }

        if (idx === selectedIdx) {
            marker.text = "★ " + marker.text;
        }
        markers.push(marker);
    });

    markers.sort((a, b) => a.time - b.time);
    candleSeries.setMarkers(markers);
}

function clearLines(arr) {
    arr.forEach(line => candleSeries.removePriceLine(line));
    arr.length = 0;
}

function drawPredictionLines(item) {
    clearLines(tradePriceLines);
    if (!item || (item.action !== "LONG" && item.action !== "SHORT")) return;

    const addLine = (price, title, color, style) => {
        if (typeof price === "number" && Number.isFinite(price) && price > 0) {
            tradePriceLines.push(candleSeries.createPriceLine({
                price,
                color,
                lineWidth: 2,
                lineStyle: style,
                axisLabelVisible: true,
                title,
            }));
        }
    };

    addLine(item.entry_price, `${item.action} Entry`, "#38bdf8", LightweightCharts.LineStyle.Solid);
    addLine(item.stop_loss, "SL", "#f87171", LightweightCharts.LineStyle.Dashed);
    addLine(item.take_profit, "TP", "#4ade80", LightweightCharts.LineStyle.Dashed);
}

function drawLevelLines() {
    clearLines(levelPriceLines);
    if (!showLevels) return;

    const tfLevels = LEVELS[currentTf] || {};
    const selected = HISTORY[selectedIdx] || {};

    const validNums = arr =>
        Array.isArray(arr)
            ? arr.map(Number).filter(v => Number.isFinite(v) && v > 0)
            : [];

    const aiSupports = validNums(selected.key_supports);
    const aiResistances = validNums(selected.key_resistances);
    const supports = aiSupports.length ? aiSupports : validNums(tfLevels.supports);
    const resistances = aiResistances.length ? aiResistances : validNums(tfLevels.resistances);

    supports.forEach((price, i) => {
        levelPriceLines.push(candleSeries.createPriceLine({
            price,
            color: "#14b8a6",
            lineWidth: 1,
            lineStyle: LightweightCharts.LineStyle.Dotted,
            axisLabelVisible: true,
            title: `S${i + 1}`,
        }));
    });

    resistances.forEach((price, i) => {
        levelPriceLines.push(candleSeries.createPriceLine({
            price,
            color: "#f97316",
            lineWidth: 1,
            lineStyle: LightweightCharts.LineStyle.Dotted,
            axisLabelVisible: true,
            title: `R${i + 1}`,
        }));
    });

    const poc = Number(tfLevels.poc);
    if (Number.isFinite(poc) && poc > 0) {
        levelPriceLines.push(candleSeries.createPriceLine({
            price: poc,
            color: "#a855f7",
            lineWidth: 2,
            lineStyle: LightweightCharts.LineStyle.LargeDashed,
            axisLabelVisible: true,
            title: `POC (${currentTf.toUpperCase()})`,
        }));
    }
}

function toggleLevels() {
    showLevels = !showLevels;
    document.getElementById("btn-levels").classList.toggle("active", showLevels);
    drawLevelLines();
}

function togglePatterns() {
    showPatterns = !showPatterns;
    document.getElementById("btn-patterns").classList.toggle("active", showPatterns);
    renderMarkers();
}

function escapeHtml(str) {
    return String(str ?? "")
        .replace(/&/g, "&amp;")
        .replace(/</g, "&lt;")
        .replace(/>/g, "&gt;");
}

function selectPrediction(idx) {
    if (idx < 0 || idx >= HISTORY.length) return;
    selectedIdx = idx;
    const item = HISTORY[idx];

    document.querySelectorAll(".history-row").forEach(tr => {
        tr.classList.toggle("active-row", Number(tr.dataset.idx) === idx);
    });

    drawPredictionLines(item);
    drawLevelLines();
    renderMarkers();

    const ts = (item.timestamp_utc || "").slice(0, 16).replace("T", " ");
    const box = document.getElementById("selected-detail");
    box.innerHTML = `
        <strong>Vybraná analýza (${escapeHtml(ts)} UTC):</strong>
        ${escapeHtml(item.action)} | Stav: <strong>${escapeHtml(item.status)}</strong>
        | Entry: ${escapeHtml(item.entry_price)} | SL: ${escapeHtml(item.stop_loss)} | TP: ${escapeHtml(item.take_profit)}
        <div style="margin-top:6px; color:#cbd5e1;"><strong>Zdůvodnění:</strong> ${escapeHtml(item.reasoning_short)}</div>
        <div style="margin-top:4px; color:#94a3b8;"><strong>Sebereflexe:</strong> ${escapeHtml(item.learning_reflection)}</div>
    `;
}

function setTimeframe(tf) {
    currentTf = tf;
    document.getElementById("btn-1h").classList.toggle("active", tf === "1h");
    document.getElementById("btn-15m").classList.toggle("active", tf === "15m");
    candleSeries.setData(CANDLES[tf] || []);
    renderMarkers();
    drawPredictionLines(HISTORY[selectedIdx]);
    drawLevelLines();
    chart.timeScale().fitContent();
}

window.addEventListener("resize", () => {
    chart.applyOptions({ width: chartContainer.clientWidth });
});

setTimeframe("1h");
selectPrediction(selectedIdx);
</script>
</body>
</html>
"""

    replacements = {
        "__BADGE_COLOR__": badge_color,
        "__UPDATED_AT__": html.escape(latest["timestamp_utc"][:19].replace("T", " ")),
        "__SOURCE__": html.escape(source),
        "__MODEL__": html.escape(GEMINI_MODEL),
        "__ACTION__": html.escape(str(action)),
        "__CONFIDENCE__": html.escape(str(latest.get("confidence_pct", 0))),
        "__CURRENT_PRICE__": html.escape(str(latest.get("current_price", "-"))),
        "__ENTRY_PRICE__": html.escape(str(latest.get("entry_price", "-"))),
        "__STOP_LOSS__": html.escape(str(latest.get("stop_loss", "-"))),
        "__TAKE_PROFIT__": html.escape(str(latest.get("take_profit", "-"))),
        "__RRR__": html.escape(str(latest.get("rrr", "-"))),
        "__WIN_RATE__": f"{win_rate:.1f}",
        "__WINS__": str(wins),
        "__TOTAL_EVAL__": str(len(evaluated)),
        "__TREND_1H__": html.escape(str(latest.get("trend_1h", ""))),
        "__REASONING__": html.escape(str(latest.get("reasoning_short", ""))),
        "__PATTERNS__": patterns_html,
        "__SUPPORTS__": html.escape(str(latest.get("key_supports", []))),
        "__RESISTANCES__": html.escape(str(latest.get("key_resistances", []))),
        "__VOLUME_ANALYSIS__": html.escape(str(latest.get("volume_analysis", ""))),
        "__LEARNING_REFLECTION__": html.escape(str(latest.get("learning_reflection", ""))),
        "__ROWS__": rows_html,
        "__CANDLES_JSON__": safe_json_for_script(candles_payload),
        "__HISTORY_JSON__": safe_json_for_script(history),
        "__LEVELS_JSON__": safe_json_for_script(levels_payload),
        "__PATTERNS_JSON__": safe_json_for_script(patterns_payload),
    }

    page = template
    for key, val in replacements.items():
        page = page.replace(key, val)

    with open(HTML_FILE, "w", encoding="utf-8") as f:
        f.write(page)


def main() -> None:
    data, source = get_market_data()
    history = load_history()
    history = evaluate_history(history, data["15m"])
    analysis = run_gemini_analysis(data, history)
    history.append(analysis)
    save_history(history)
    generate_html(history, data, source)
    print(f"Hotovo: {analysis['action']} @ {analysis['current_price']} (zdroj: {source})")


if __name__ == "__main__":
    main()
