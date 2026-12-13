import html
from market_data import get_market_data
from history_manager import load_history, save_history, evaluate_history
from ai_trader import run_gemini_analysis, GEMINI_MODEL

HTML_FILE = "index.html"


def generate_html(history: list[dict], source: str) -> None:
    """Vygeneruje čistou statickou HTML stránku pro GitHub Pages."""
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

    rows_html = ""
    for item in reversed(history[-30:]):
        st = item.get("status", "PENDING")
        st_color = {
            "WIN": "#22c55e",
            "LOSS": "#ef4444",
            "PENDING": "#38bdf8",
        }.get(st, "#94a3b8")
        ts_short = item.get("timestamp_utc", "")[:16].replace("T", " ")
        rows_html += f"""
        <tr>
            <td>{html.escape(ts_short)} UTC</td>
            <td><strong>{html.escape(str(item.get('action')))}</strong></td>
            <td>{item.get('entry_price', '-')}</td>
            <td>{item.get('stop_loss', '-')}</td>
            <td>{item.get('take_profit', '-')}</td>
            <td style="color:{st_color}; font-weight:bold;">{html.escape(st)}</td>
            <td>{html.escape(str(item.get('outcome_note', '')))}</td>
        </tr>
        """

    page = f"""<!DOCTYPE html>
<html lang="cs">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>NGAS AI Trader Dashboard</title>
    <style>
        body {{ font-family: system-ui, -apple-system, sans-serif; background: #0f172a; color: #e2e8f0; margin: 0; padding: 24px; }}
        .container {{ max-width: 1100px; margin: 0 auto; }}
        .header {{ display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 12px; border-bottom: 1px solid #1e293b; padding-bottom: 16px; }}
        .badge {{ background: {badge_color}; color: #fff; padding: 8px 18px; border-radius: 8px; font-size: 1.25rem; font-weight: 700; }}
        .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 16px; margin: 20px 0; }}
        .card {{ background: #1e293b; padding: 18px; border-radius: 12px; border: 1px solid #334155; }}
        .label {{ font-size: 0.85rem; color: #94a3b8; margin-bottom: 6px; }}
        .value {{ font-size: 1.4rem; font-weight: 700; }}
        .section {{ background: #1e293b; padding: 20px; border-radius: 12px; border: 1px solid #334155; margin-bottom: 20px; }}
        h2 {{ margin-top: 0; font-size: 1.15rem; color: #38bdf8; }}
        table {{ width: 100%; border-collapse: collapse; font-size: 0.9rem; }}
        th, td {{ text-align: left; padding: 10px; border-bottom: 1px solid #334155; }}
        th {{ color: #94a3b8; }}
        .meta {{ font-size: 0.85rem; color: #94a3b8; }}
    </style>
</head>
<body>
<div class="container">
    <div class="header">
        <div>
            <h1 style="margin:0;">NGAS Intraday AI Trader (1H / 30m / 15m)</h1>
            <div class="meta">Aktualizováno: {html.escape(latest['timestamp_utc'][:19].replace('T', ' '))} UTC | Zdroj: {html.escape(source)} | Model: {html.escape(GEMINI_MODEL)}</div>
        </div>
        <div class="badge">{html.escape(action)} ({latest.get('confidence_pct', 0)}%)</div>
    </div>

    <div class="grid">
        <div class="card"><div class="label">Aktuální cena</div><div class="value">{latest.get('current_price')}</div></div>
        <div class="card"><div class="label">Vstup (Entry)</div><div class="value">{latest.get('entry_price')}</div></div>
        <div class="card"><div class="label">Stop Loss</div><div class="value" style="color:#f87171;">{latest.get('stop_loss')}</div></div>
        <div class="card"><div class="label">Take Profit (RRR {latest.get('rrr')})</div><div class="value" style="color:#4ade80;">{latest.get('take_profit')}</div></div>
        <div class="card"><div class="label">Historický Win Rate</div><div class="value">{win_rate:.1f}% ({wins}/{len(evaluated)})</div></div>
    </div>

    <div class="section">
        <h2>Obchodní plán &amp; 1H Kontext</h2>
        <p><strong>1H Bias:</strong> {html.escape(str(latest.get('trend_1h', '')))}</p>
        <p><strong>Rozhodnutí tradera:</strong> {html.escape(str(latest.get('reasoning_short', '')))}</p>
    </div>

    <div class="grid" style="grid-template-columns: repeat(auto-fit, minmax(300px, 1fr));">
        <div class="section" style="margin-bottom:0;">
            <h2>Svíčkové formace &amp; S/R zóny</h2>
            <ul>{patterns_html}</ul>
            <p><strong>Supporty:</strong> {latest.get('key_supports')}</p>
            <p><strong>Rezistence:</strong> {latest.get('key_resistances')}</p>
        </div>
        <div class="section" style="margin-bottom:0;">
            <h2>Objemy (Volume Profile) &amp; Sebereflexe AI</h2>
            <p><strong>Objemy:</strong> {html.escape(str(latest.get('volume_analysis', '')))}</p>
            <p><strong>Poučení z deníku:</strong> {html.escape(str(latest.get('learning_reflection', '')))}</p>
        </div>
    </div>

    <div class="section" style="margin-top:20px; overflow-x:auto;">
        <h2>Historie predikcí (posledních 30)</h2>
        <table>
            <thead>
                <tr><th>Čas</th><th>Akce</th><th>Entry</th><th>SL</th><th>TP</th><th>Výsledek</th><th>Poznámka</th></tr>
            </thead>
            <tbody>{rows_html}</tbody>
        </table>
    </div>
</div>
</body>
</html>
"""
    with open(HTML_FILE, "w", encoding="utf-8") as f:
        f.write(page)


def main() -> None:
    data, source = get_market_data()
    history = load_history()
    history = evaluate_history(history, data["15m"])
    analysis = run_gemini_analysis(data, history)
    history.append(analysis)
    save_history(history)
    generate_html(history, source)
    print(f"Hotovo: {analysis['action']} @ {analysis['current_price']} (zdroj: {source})")


if __name__ == "__main__":
    main()
