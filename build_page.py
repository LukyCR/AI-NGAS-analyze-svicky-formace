import html
import json
from datetime import datetime, timezone
from zoneinfo import ZoneInfo
import pandas as pd

from market_data import (
    get_market_data,
    calculate_volume_profile,
    find_support_resistance,
    detect_candlestick_patterns,
    detect_institutional_pa,
)
from history_manager import (
    load_history,
    save_history,
    evaluate_history,
    evaluate_forecast_accuracy,
    compute_learning_stats,
)
from ai_trader import run_gemini_analysis, GEMINI_MODEL

HTML_FILE = "index.html"
PRAGUE_TZ = ZoneInfo("Europe/Prague")


def format_prague_time(iso_str: str, with_seconds: bool = False) -> str:
    """Převede ISO UTC čas na lokální čas Europe/Prague (CET/CEST)."""
    if not iso_str:
        return "-"
    try:
        dt = datetime.fromisoformat(iso_str)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        local_dt = dt.astimezone(PRAGUE_TZ)
        fmt = "%d.%m.%Y %H:%M:%S %Z" if with_seconds else "%d.%m. %H:%M"
        return local_dt.strftime(fmt)
    except Exception:
        return iso_str[:16].replace("T", " ")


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
    """Připraví předpočítané S/R úrovně a Volume Profile POC pro 1h, 30m a 15m."""
    levels = {}
    for tf in ("1h", "30m", "15m"):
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
    """Vygeneruje HTML stránku s hlavním grafem (1H/30m/15m) a grafem Predikce AI vs. Skutečnost."""
    latest = history[-1]
    evaluated = [h for h in history if h.get("status") in ("WIN", "LOSS")]
    wins = sum(1 for h in evaluated if h["status"] == "WIN")
    win_rate = (wins / len(evaluated) * 100) if evaluated else 0.0
    learning_stats = compute_learning_stats(history)
    fc_acc = learning_stats.get("forecast_accuracy", {})

    action = latest.get("action", "WAIT")
    badge_color = {"LONG": "#16a34a", "SHORT": "#dc2626", "WAIT": "#ca8a04"}.get(
        action, "#64748b"
    )

    patterns_html = "".join(
        f"<li>{html.escape(str(p))}</li>"
        for p in latest.get("patterns_detected", [])
    )

    setup_stats_html = ""
    for setup_name, st_data in learning_stats.get("by_setup", {}).items():
        setup_stats_html += (
            f"<li><strong>{html.escape(setup_name)}:</strong> "
            f"{st_data['win_rate_pct']}% ({st_data['wins']}W / {st_data['losses']}L)</li>"
        )
    if not setup_stats_html:
        setup_stats_html = "<li>Zatím nejsou vyhodnocené obchody – statistika se začne plnit automaticky.</li>"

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
        ts_local = format_prague_time(item.get("timestamp_utc", ""), with_seconds=False)
        setup_label = item.get("setup_type", "-")
        fe = item.get("forecast_eval") or {}
        mae_str = f"{fe['mae']:.4f}" if isinstance(fe.get("mae"), (int, float)) else "-"
        rows_html += f"""
        <tr class="history-row" data-idx="{idx}" onclick="selectPrediction({idx})">
            <td>{html.escape(ts_local)}</td>
            <td><strong>{html.escape(str(item.get('action')))}</strong></td>
            <td>{html.escape(str(setup_label))}</td>
            <td>{item.get('entry_price', '-')}</td>
            <td>{item.get('stop_loss', '-')}</td>
            <td>{item.get('take_profit', '-')}</td>
            <td>{mae_str}</td>
            <td style="color:{st_color}; font-weight:bold;">{html.escape(st)}</td>
            <td>{html.escape(str(item.get('outcome_note', '')))}</td>
        </tr>
        """

    candles_payload = {
        "1h": df_to_chart_candles(data["1h"]),
        "30m": df_to_chart_candles(data["30m"]),
        "15m": df_to_chart_candles(data["15m"]),
    }
    levels_payload = build_levels_payload(data)
    patterns_payload = {
        "1h": detect_candlestick_patterns(data["1h"]),
        "30m": detect_candlestick_patterns(data["30m"]),
        "15m": detect_candlestick_patterns(data["15m"]),
    }
    pa_payload = {
        "1h": detect_institutional_pa(data["1h"]),
        "30m": detect_institutional_pa(data["30m"]),
        "15m": detect_institutional_pa(data["15m"]),
    }

    bias_val = fc_acc.get("avg_bias", 0.0)
    bias_label = f"{bias_val:+.4f}" if fc_acc.get("evaluated_forecasts", 0) > 0 else "-"

    template = """<!DOCTYPE html>
<html lang="cs">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>NGAS Institutional AI Trader</title>
    <script src="https://unpkg.com/lightweight-charts@4.2.0/dist/lightweight-charts.standalone.production.js"></script>
    <style>
        body { font-family: system-ui, -apple-system, sans-serif; background: #0f172a; color: #e2e8f0; margin: 0; padding: 24px; }
        .container { max-width: 1200px; margin: 0 auto; }
        .header { display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 12px; border-bottom: 1px solid #1e293b; padding-bottom: 16px; }
        .badge { background: __BADGE_COLOR__; color: #fff; padding: 8px 18px; border-radius: 8px; font-size: 1.2rem; font-weight: 700; }
        .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 16px; margin: 20px 0; }
        .card { background: #1e293b; padding: 18px; border-radius: 12px; border: 1px solid #334155; }
        .label { font-size: 0.85rem; color: #94a3b8; margin-bottom: 6px; }
        .value { font-size: 1.35rem; font-weight: 700; }
        .section { background: #1e293b; padding: 20px; border-radius: 12px; border: 1px solid #334155; margin-bottom: 20px; }
        h2 { margin-top: 0; font-size: 1.15rem; color: #38bdf8; }
        table { width: 100%; border-collapse: collapse; font-size: 0.88rem; }
        th, td { text-align: left; padding: 10px 8px; border-bottom: 1px solid #334155; }
        th { color: #94a3b8; }
        .history-row { cursor: pointer; transition: background 0.15s; }
        .history-row:hover { background: #26354d; }
        .history-row.active-row { background: #1d4ed833; outline: 1px solid #38bdf8; }
        .meta { font-size: 0.85rem; color: #94a3b8; }
        .chart-toolbar { display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 10px; margin-bottom: 12px; }
        .btn-group { display: flex; gap: 8px; align-items: center; flex-wrap: wrap; }
        .btn { background: #0f172a; color: #cbd5e1; border: 1px solid #334155; padding: 6px 12px; border-radius: 6px; cursor: pointer; font-size: 0.84rem; }
        .btn.active { background: #0284c7; color: #fff; border-color: #0284c7; }
        #tv-chart { width: 100%; height: 480px; border-radius: 8px; overflow: hidden; }
        #compare-chart { width: 100%; height: 340px; border-radius: 8px; overflow: hidden; }
        .selected-detail { margin-top: 12px; padding: 12px 14px; background: #0f172a; border: 1px solid #334155; border-radius: 8px; font-size: 0.9rem; }
        .legend { display: flex; gap: 12px; flex-wrap: wrap; font-size: 0.8rem; color: #94a3b8; }
        .dot { display: inline-block; width: 10px; height: 10px; border-radius: 50%; margin-right: 4px; }
        .pill-row { display: flex; gap: 12px; flex-wrap: wrap; margin-bottom: 12px; font-size: 0.85rem; }
        .pill { background: #0f172a; border: 1px solid #334155; padding: 6px 12px; border-radius: 8px; }
    </style>
</head>
<body>
<div class="container">
    <div class="header">
        <div>
            <h1 style="margin:0;">NGAS Institutional AI Trader (1H / 30m / 15m)</h1>
            <div class="meta">Aktualizováno: __UPDATED_AT__ | Zdroj: __SOURCE__ | Model: __MODEL__ | Setup: <strong>__SETUP_TYPE__</strong></div>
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

    <!-- GRAF 1: HLAVNÍ SVÍČKOVÝ GRAF -->
    <div class="section">
        <div class="chart-toolbar">
            <div>
                <h2 style="margin-bottom:4px;">1. Graf NGAS: Institutional Price Action &amp; Signály</h2>
                <div class="legend">
                    <span><span class="dot" style="background:#38bdf8;"></span>Predikce AI (6h)</span>
                    <span><span class="dot" style="background:#22c55e;"></span>LONG / Bull OB</span>
                    <span><span class="dot" style="background:#ef4444;"></span>SHORT / Bear OB</span>
                    <span><span class="dot" style="background:#60a5fa;"></span>FVG / Imbalance</span>
                    <span><span class="dot" style="background:#facc15;"></span>EQH/EQL / PDH/PDL</span>
                    <span><span class="dot" style="background:#a855f7;"></span>POC / QML</span>
                </div>
            </div>
            <div class="btn-group">
                <button class="btn active" id="btn-1h" onclick="setTimeframe('1h')">1H</button>
                <button class="btn" id="btn-30m" onclick="setTimeframe('30m')">30m</button>
                <button class="btn" id="btn-15m" onclick="setTimeframe('15m')">15m</button>
                <button class="btn active" id="btn-forecast" onclick="toggleForecast()">Predikce AI</button>
                <button class="btn active" id="btn-smc" onclick="toggleSmc()">SMC / PA</button>
                <button class="btn active" id="btn-levels" onclick="toggleLevels()">S/R + POC</button>
                <button class="btn" id="btn-patterns" onclick="togglePatterns()">Formace</button>
                <label class="btn" style="display:flex; align-items:center; gap:6px;">
                    <input type="checkbox" id="toggle-wait" checked onchange="renderMarkers()"> WAIT
                </label>
            </div>
        </div>
        <div id="tv-chart"></div>
        <div id="selected-detail" class="selected-detail"></div>
    </div>

    <!-- GRAF 2: ČISTÉ POROVNÁNÍ PREDIKCE AI VS. SKUTEČNÁ CENA -->
    <div class="section">
        <div class="chart-toolbar">
            <div>
                <h2 style="margin-bottom:4px;">2. Predikce AI vs. Skutečný vývoj (Sebereflexe &amp; Učení)</h2>
                <div class="legend">
                    <span><span class="dot" style="background:#22c55e;"></span>Skutečná cena (Realita)</span>
                    <span><span class="dot" style="background:#38bdf8;"></span>Predikce AI (Přerušovaná)</span>
                </div>
            </div>
            <div class="btn-group">
                <button class="btn active" id="cmp-history-1h" onclick="setCompareMode('history', 1)">Historie (+1h)</button>
                <button class="btn" id="cmp-history-3h" onclick="setCompareMode('history', 3)">Historie (+3h)</button>
                <button class="btn" id="cmp-history-6h" onclick="setCompareMode('history', 6)">Historie (+6h)</button>
                <button class="btn" id="cmp-detail" onclick="setCompareMode('detail', 0)">Detail vybrané (6h)</button>
            </div>
        </div>
        <div class="pill-row">
            <div class="pill">Vyhodnocené křivky: <strong>__FC_COUNT__</strong></div>
            <div class="pill">Přesnost směru: <strong>__FC_DIR_ACC__%</strong></div>
            <div class="pill">Průměrná chyba (MAE): <strong>__FC_MAE__</strong></div>
            <div class="pill">Systematický posun (Bias): <strong>__FC_BIAS__</strong></div>
        </div>
        <div id="compare-chart"></div>
        <div id="compare-detail" class="selected-detail"></div>
    </div>

    <div class="section">
        <h2>Aktuální obchodní plán &amp; 1H Struktura</h2>
        <p><strong>Setup:</strong> __SETUP_TYPE__ | <strong>1H Bias:</strong> __TREND_1H__</p>
        <p><strong>Rozhodnutí tradera:</strong> __REASONING__</p>
    </div>

    <div class="grid" style="grid-template-columns: repeat(auto-fit, minmax(300px, 1fr));">
        <div class="section" style="margin-bottom:0;">
            <h2>Svíčkové &amp; SMC formace + S/R zóny</h2>
            <ul>__PATTERNS__</ul>
            <p><strong>Supporty:</strong> __SUPPORTS__</p>
            <p><strong>Rezistence:</strong> __RESISTANCES__</p>
            <p><strong>Objemy &amp; Likvidita:</strong> __VOLUME_ANALYSIS__</p>
        </div>
        <div class="section" style="margin-bottom:0;">
            <h2>Sebereflexe &amp; Učení podle setupů</h2>
            <p><strong>Poučení z deníku:</strong> __LEARNING_REFLECTION__</p>
            <div class="label" style="margin-top:12px;">Úspěšnost podle typu Price Action setupu:</div>
            <ul>__SETUP_STATS__</ul>
        </div>
    </div>

    <div class="section" style="margin-top:20px; overflow-x:auto;">
        <h2>Historie predikcí (čas ČR – klikni na řádek pro porovnání v obou grafech)</h2>
        <table>
            <thead>
                <tr><th>Čas (ČR)</th><th>Akce</th><th>Setup</th><th>Entry</th><th>SL</th><th>TP</th><th>MAE</th><th>Výsledek</th><th>Poznámka</th></tr>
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
const PA_DATA = __PA_JSON__;

const TZ = "Europe/Prague";
const fmtFull = new Intl.DateTimeFormat("cs-CZ", {
    timeZone: TZ,
    day: "2-digit",
    month: "2-digit",
    hour: "2-digit",
    minute: "2-digit",
    hour12: false,
});
const fmtDateOnly = new Intl.DateTimeFormat("cs-CZ", {
    timeZone: TZ,
    day: "2-digit",
    month: "2-digit",
});
const fmtTimeOnly = new Intl.DateTimeFormat("cs-CZ", {
    timeZone: TZ,
    hour: "2-digit",
    minute: "2-digit",
    hour12: false,
});

function formatPragueUnix(unixSec) {
    return fmtFull.format(new Date(unixSec * 1000));
}

function formatPragueIso(isoStr) {
    const d = new Date(isoStr);
    return Number.isNaN(d.getTime()) ? String(isoStr || "-") : fmtFull.format(d);
}

function formatPragueTick(unixSec, tickMarkType) {
    const d = new Date(unixSec * 1000);
    return tickMarkType <= 2 ? fmtDateOnly.format(d) : fmtTimeOnly.format(d);
}

const commonChartOptions = {
    layout: { background: { color: "#0f172a" }, textColor: "#cbd5e1" },
    grid: { vertLines: { color: "#1e293b" }, horzLines: { color: "#1e293b" } },
    crosshair: { mode: LightweightCharts.CrosshairMode.Normal },
    rightPriceScale: { borderColor: "#334155" },
    localization: {
        locale: "cs-CZ",
        timeFormatter: formatPragueUnix,
    },
    timeScale: {
        borderColor: "#334155",
        timeVisible: true,
        secondsVisible: false,
        tickMarkFormatter: formatPragueTick,
    },
};

let currentTf = "1h";
let selectedIdx = HISTORY.length - 1;
let showForecast = true;
let showSmc = true;
let showLevels = true;
let showPatterns = false;

let compareMode = "history";
let compareHorizon = 1;

let tradePriceLines = [];
let levelPriceLines = [];
let smcPriceLines = [];

// --- GRAF 1: HLAVNÍ SVÍČKOVÝ GRAF ---
const chartContainer = document.getElementById("tv-chart");
const chart = LightweightCharts.createChart(chartContainer, commonChartOptions);

const candleSeries = chart.addCandlestickSeries({
    upColor: "#22c55e",
    downColor: "#ef4444",
    borderVisible: false,
    wickUpColor: "#22c55e",
    wickDownColor: "#ef4444",
});

const forecastSeries = chart.addLineSeries({
    color: "#38bdf8",
    lineWidth: 3,
    lineStyle: LightweightCharts.LineStyle.Dashed,
    pointMarkersVisible: true,
    pointMarkersRadius: 4,
    crosshairMarkerVisible: true,
    title: "AI 6h predikce",
});

// --- GRAF 2: POROVNÁNÍ PREDIKCE VS. REALITA ---
const compareContainer = document.getElementById("compare-chart");
const compareChart = LightweightCharts.createChart(compareContainer, commonChartOptions);

const cmpActualSeries = compareChart.addLineSeries({
    color: "#22c55e",
    lineWidth: 2,
    pointMarkersVisible: true,
    pointMarkersRadius: 3,
    title: "Skutečnost",
});

const cmpPredSeries = compareChart.addLineSeries({
    color: "#38bdf8",
    lineWidth: 2,
    lineStyle: LightweightCharts.LineStyle.Dashed,
    pointMarkersVisible: true,
    pointMarkersRadius: 4,
    title: "Predikce AI",
});

function floorToHourSec(isoTimestamp) {
    const ms = new Date(isoTimestamp).getTime();
    if (Number.isNaN(ms)) return null;
    return Math.floor(ms / 3600000) * 3600;
}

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

function findActualPriceNear(targetSec) {
    const candles1h = CANDLES["1h"] || [];
    let bestVal = null;
    let bestDiff = 1801;
    for (let i = 0; i < candles1h.length; i++) {
        const diff = Math.abs(candles1h[i].time - targetSec);
        if (diff < bestDiff) {
            bestDiff = diff;
            bestVal = candles1h[i].close;
        }
    }
    return bestVal;
}

function renderCompareChart() {
    const detailBox = document.getElementById("compare-detail");

    if (compareMode === "detail") {
        const item = HISTORY[selectedIdx];
        if (!item || !Array.isArray(item.predicted_path_6h) || !item.predicted_path_6h.length) {
            cmpActualSeries.setData([]);
            cmpPredSeries.setData([]);
            detailBox.innerHTML = "Vybraný záznam nemá uloženou 6h predikovanou křivku.";
            return;
        }

        const baseSec = floorToHourSec(item.timestamp_utc);
        const startPrice = Number(item.current_price);
        const predPts = [];
        const actPts = [];

        if (baseSec !== null && Number.isFinite(startPrice) && startPrice > 0) {
            predPts.push({ time: baseSec, value: startPrice });
            actPts.push({ time: baseSec, value: startPrice });
        }

        const savedActual = Array.isArray(item.actual_path_6h) ? item.actual_path_6h : [];
        item.predicted_path_6h.forEach((pVal, i) => {
            const t = baseSec + (i + 1) * 3600;
            const pNum = Number(pVal);
            if (Number.isFinite(pNum) && pNum > 0) {
                predPts.push({ time: t, value: pNum });
            }
            const aSaved = savedActual[i];
            const aNum = typeof aSaved === "number" ? aSaved : findActualPriceNear(t);
            if (typeof aNum === "number" && Number.isFinite(aNum) && aNum > 0) {
                actPts.push({ time: t, value: aNum });
            }
        });

        cmpActualSeries.setData(actPts);
        cmpPredSeries.setData(predPts);
        compareChart.timeScale().fitContent();

        const fe = item.forecast_eval;
        const tsLocal = formatPragueIso(item.timestamp_utc);
        if (fe && fe.points_evaluated > 0) {
            const dirText = fe.direction_hit === true ? "TREFEN" : (fe.direction_hit === false ? "MIMO" : "-");
            const biasHint = fe.bias > 0 ? "(AI přestřelila nahoru)" : (fe.bias < 0 ? "(AI podstřelila dolů)" : "(přesně)");
            detailBox.innerHTML = `
                <strong>Detail predikce z ${escapeHtml(tsLocal)}:</strong>
                Vyhodnoceno ${fe.points_evaluated}/${fe.total_points} h |
                MAE: <strong>${fe.mae}</strong> |
                Bias: <strong>${fe.bias > 0 ? "+" : ""}${fe.bias}</strong> ${biasHint} |
                Směr: <strong>${dirText}</strong>
            `;
        } else {
            detailBox.innerHTML = `<strong>Detail predikce z ${escapeHtml(tsLocal)}:</strong> Zatím čeká na uzavření budoucích 1H svíček pro srovnání s realitou.`;
        }
        return;
    }

    const actualMap = new Map();
    (CANDLES["1h"] || []).forEach(c => {
        actualMap.set(c.time, c.close);
    });

    const predMap = new Map();
    const hIdx = compareHorizon - 1;
    HISTORY.forEach(item => {
        const baseSec = floorToHourSec(item.timestamp_utc);
        if (baseSec === null) return;

        if (typeof item.current_price === "number" && item.current_price > 0 && !actualMap.has(baseSec)) {
            actualMap.set(baseSec, item.current_price);
        }
        const savedAct = Array.isArray(item.actual_path_6h) ? item.actual_path_6h : [];
        savedAct.forEach((v, i) => {
            if (typeof v === "number" && v > 0) {
                const t = baseSec + (i + 1) * 3600;
                if (!actualMap.has(t)) actualMap.set(t, v);
            }
        });

        const path = Array.isArray(item.predicted_path_6h) ? item.predicted_path_6h : [];
        if (path.length > hIdx) {
            const val = Number(path[hIdx]);
            if (Number.isFinite(val) && val > 0) {
                predMap.set(baseSec + compareHorizon * 3600, val);
            }
        }
    });

    const predData = Array.from(predMap.entries())
        .sort((a, b) => a[0] - b[0])
        .map(([time, value]) => ({ time, value }));

    const minPredTime = predData.length ? predData[0].time - 6 * 3600 : 0;
    const actualData = Array.from(actualMap.entries())
        .filter(([time]) => time >= minPredTime)
        .sort((a, b) => a[0] - b[0])
        .map(([time, value]) => ({ time, value }));

    cmpActualSeries.setData(actualData);
    cmpPredSeries.setData(predData);
    compareChart.timeScale().fitContent();

    detailBox.innerHTML = `
        <strong>Historický pohled (předstih +${compareHorizon}h):</strong>
        Každý bod na modré křivce ukazuje cenu, kterou AI předpověděla <strong>${compareHorizon} h předem</strong> pro daný čas,
        přímo proti zelené křivce skutečného vývoje. Kliknutím na řádek v tabulce nebo na tlačítko <em>Detail vybrané (6h)</em> uvidíš celou 6h projekci jedné analýzy.
    `;
}

function setCompareMode(mode, horizon) {
    compareMode = mode;
    if (horizon > 0) compareHorizon = horizon;

    document.getElementById("cmp-history-1h").classList.toggle("active", mode === "history" && compareHorizon === 1);
    document.getElementById("cmp-history-3h").classList.toggle("active", mode === "history" && compareHorizon === 3);
    document.getElementById("cmp-history-6h").classList.toggle("active", mode === "history" && compareHorizon === 6);
    document.getElementById("cmp-detail").classList.toggle("active", mode === "detail");

    renderCompareChart();
}

function renderMarkers() {
    const candles = CANDLES[currentTf] || [];
    const showWait = document.getElementById("toggle-wait").checked;
    const markers = [];

    if (showSmc) {
        const pa = PA_DATA[currentTf] || {};
        (pa.structure_events || []).forEach(ev => {
            markers.push({
                time: ev.time,
                position: ev.bias === "bullish" ? "aboveBar" : "belowBar",
                color: ev.type.startsWith("CHoCH") ? "#f472b6" : "#60a5fa",
                shape: ev.bias === "bullish" ? "arrowUp" : "arrowDown",
                text: ev.type,
            });
        });
    }

    if (showPatterns) {
        (PATTERNS[currentTf] || []).forEach(p => {
            markers.push({
                time: p.time,
                position: p.bias === "bullish" ? "belowBar" : "aboveBar",
                color: p.bias === "bullish" ? "#4ade80" : (p.bias === "bearish" ? "#fb7185" : "#94a3b8"),
                shape: p.bias === "neutral" ? "circle" : "square",
                text: p.name,
            });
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

function drawForecastPath(item) {
    if (!showForecast || !item) {
        forecastSeries.setData([]);
        return;
    }
    const path = Array.isArray(item.predicted_path_6h) ? item.predicted_path_6h : [];
    const candles = CANDLES[currentTf] || [];
    if (!path.length || !candles.length) {
        forecastSeries.setData([]);
        return;
    }

    const startCandleTime = snapToCandleTime(item.timestamp_utc, candles);
    if (startCandleTime === null) {
        forecastSeries.setData([]);
        return;
    }

    const startPrice = Number(item.current_price);
    const points = [];
    if (Number.isFinite(startPrice) && startPrice > 0) {
        points.push({ time: startCandleTime, value: startPrice });
    }

    path.forEach((val, idx) => {
        const num = Number(val);
        if (Number.isFinite(num) && num > 0) {
            points.push({
                time: startCandleTime + (idx + 1) * 3600,
                value: num,
            });
        }
    });

    forecastSeries.setData(points);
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

function drawSmcLines() {
    clearLines(smcPriceLines);
    if (!showSmc) return;

    const pa = PA_DATA[currentTf] || {};
    const add = (price, title, color, style, width = 1) => {
        const num = Number(price);
        if (Number.isFinite(num) && num > 0) {
            smcPriceLines.push(candleSeries.createPriceLine({
                price: num,
                color,
                lineWidth: width,
                lineStyle: style,
                axisLabelVisible: true,
                title,
            }));
        }
    };

    (pa.order_blocks || []).slice(-2).forEach(ob => {
        const col = ob.bias === "bullish" ? "#22c55e" : "#ef4444";
        const tag = ob.bias === "bullish" ? "Bull OB" : "Bear OB";
        add(ob.mid, tag, col, LightweightCharts.LineStyle.Solid, 2);
    });

    (pa.fvgs || []).slice(-2).forEach(fvg => {
        const tag = fvg.bias === "bullish" ? "Bull FVG" : "Bear FVG";
        add(fvg.mid, tag, "#60a5fa", LightweightCharts.LineStyle.Dashed, 1);
    });

    (pa.eqh || []).forEach(p => add(p, "EQH (Liq)", "#facc15", LightweightCharts.LineStyle.Dotted, 1));
    (pa.eql || []).forEach(p => add(p, "EQL (Liq)", "#facc15", LightweightCharts.LineStyle.Dotted, 1));
    (pa.qml || []).forEach(q => add(q.price, q.label, "#c084fc", LightweightCharts.LineStyle.Dashed, 2));

    add(pa.pdh, "PDH", "#eab308", LightweightCharts.LineStyle.SparseDotted, 1);
    add(pa.pdl, "PDL", "#eab308", LightweightCharts.LineStyle.SparseDotted, 1);
    add(pa.equilibrium, "EQ 50%", "#64748b", LightweightCharts.LineStyle.Dotted, 1);
}

function toggleForecast() {
    showForecast = !showForecast;
    document.getElementById("btn-forecast").classList.toggle("active", showForecast);
    drawForecastPath(HISTORY[selectedIdx]);
}

function toggleSmc() {
    showSmc = !showSmc;
    document.getElementById("btn-smc").classList.toggle("active", showSmc);
    drawSmcLines();
    renderMarkers();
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
    drawForecastPath(item);
    drawLevelLines();
    renderMarkers();
    renderCompareChart();

    const tsLocal = formatPragueIso(item.timestamp_utc);
    const box = document.getElementById("selected-detail");
    box.innerHTML = `
        <strong>Vybraná analýza (${escapeHtml(tsLocal)}):</strong>
        ${escapeHtml(item.action)} | Setup: <strong>${escapeHtml(item.setup_type || "-")}</strong> | Stav: <strong>${escapeHtml(item.status)}</strong>
        | Entry: ${escapeHtml(item.entry_price)} | SL: ${escapeHtml(item.stop_loss)} | TP: ${escapeHtml(item.take_profit)}
        <div style="margin-top:6px; color:#cbd5e1;"><strong>Zdůvodnění:</strong> ${escapeHtml(item.reasoning_short)}</div>
        <div style="margin-top:4px; color:#94a3b8;"><strong>Sebereflexe:</strong> ${escapeHtml(item.learning_reflection)}</div>
    `;
}

function setTimeframe(tf) {
    currentTf = tf;
    document.getElementById("btn-1h").classList.toggle("active", tf === "1h");
    document.getElementById("btn-30m").classList.toggle("active", tf === "30m");
    document.getElementById("btn-15m").classList.toggle("active", tf === "15m");
    candleSeries.setData(CANDLES[tf] || []);
    drawSmcLines();
    drawLevelLines();
    drawPredictionLines(HISTORY[selectedIdx]);
    drawForecastPath(HISTORY[selectedIdx]);
    renderMarkers();
    chart.timeScale().fitContent();
}

window.addEventListener("resize", () => {
    chart.applyOptions({ width: chartContainer.clientWidth });
    compareChart.applyOptions({ width: compareContainer.clientWidth });
});

setTimeframe("1h");
selectPrediction(selectedIdx);
setCompareMode("history", 1);
</script>
</body>
</html>
"""

    replacements = {
        "__BADGE_COLOR__": badge_color,
        "__UPDATED_AT__": html.escape(format_prague_time(latest["timestamp_utc"], with_seconds=True)),
        "__SOURCE__": html.escape(source),
        "__MODEL__": html.escape(str(latest.get("model_used", GEMINI_MODEL))),
        "__SETUP_TYPE__": html.escape(str(latest.get("setup_type", "Neuvedený"))),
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
        "__FC_COUNT__": str(fc_acc.get("evaluated_forecasts", 0)),
        "__FC_DIR_ACC__": f"{fc_acc.get('direction_accuracy_pct', 0.0):.1f}",
        "__FC_MAE__": f"{fc_acc.get('avg_mae', 0.0):.4f}" if fc_acc.get("evaluated_forecasts", 0) > 0 else "-",
        "__FC_BIAS__": bias_label,
        "__TREND_1H__": html.escape(str(latest.get("trend_1h", ""))),
        "__REASONING__": html.escape(str(latest.get("reasoning_short", ""))),
        "__PATTERNS__": patterns_html,
        "__SUPPORTS__": html.escape(str(latest.get("key_supports", []))),
        "__RESISTANCES__": html.escape(str(latest.get("key_resistances", []))),
        "__VOLUME_ANALYSIS__": html.escape(str(latest.get("volume_analysis", ""))),
        "__LEARNING_REFLECTION__": html.escape(str(latest.get("learning_reflection", ""))),
        "__SETUP_STATS__": setup_stats_html,
        "__ROWS__": rows_html,
        "__CANDLES_JSON__": safe_json_for_script(candles_payload),
        "__HISTORY_JSON__": safe_json_for_script(history),
        "__LEVELS_JSON__": safe_json_for_script(levels_payload),
        "__PATTERNS_JSON__": safe_json_for_script(patterns_payload),
        "__PA_JSON__": safe_json_for_script(pa_payload),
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
    history = evaluate_forecast_accuracy(history, data["1h"])
    analysis = run_gemini_analysis(data, history)
    history.append(analysis)
    save_history(history)
    generate_html(history, data, source)
    print(
        f"Hotovo: {analysis['action']} ({analysis.get('setup_type')}) "
        f"@ {analysis['current_price']} (zdroj: {source})"
    )


if __name__ == "__main__":
    main()
