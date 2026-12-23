"""Visual report generator (self-contained HTML dashboard, vector PDF, and PNGs) for ``towerbench eval``."""
from __future__ import annotations

import html as _html
import json
import math
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any

import numpy as np


def _load_game_telemetry(summary: dict[str, Any], out: Path) -> list[dict[str, Any]]:
    """Return normalized per-game telemetry rows from ``summary['outcomes']`` or ``games.jsonl``."""
    outcomes = list(summary.get("outcomes") or [])
    has_rich = any("cand_crowns" in o or "duration_s" in o for o in outcomes)
    if has_rich:
        return outcomes

    gpath = out / "games.jsonl"
    if not gpath.exists():
        return outcomes
    by_game: dict[str, dict[str, Any]] = {}
    for ln in gpath.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        try:
            rec = json.loads(ln)
        except json.JSONDecodeError:
            continue
        if rec.get("fault") is not None or rec.get("truncated"):
            continue
        seats = rec.get("seats") or []
        if "__cand__" not in seats:
            continue
        seat = 0 if seats[0] == "__cand__" else 1
        opp_id = seats[1 - seat]
        score0 = rec.get("score_seat0")
        if score0 is None:
            continue
        y = float(score0) if seat == 0 else 1.0 - float(score0)
        crowns = rec.get("crowns") or [0, 0]
        lm = (rec.get("latency_ms") or [{}, {}])[seat]
        nw = (rec.get("non_wait_latency_ms") or [{}, {}])[seat]
        decks_rec = rec.get("decks") or ["", ""]
        fpt = (rec.get("first_play_tick") or [None, None])[seat]
        cwd = (rec.get("capped_wait_decisions") or [None, None])[seat]
        decs = (rec.get("decisions") or [None, None])[seat]
        rref = (rec.get("run_refusals") or [None, None])[seat]
        stl = (rec.get("stalled") or [None, None])[seat]
        row: dict[str, Any] = {
            "game": rec.get("game"),
            "seat": seat,
            "opp_id": opp_id,
            "cand_deck": decks_rec[seat] if len(decks_rec) == 2 else "",
            "opp_deck": decks_rec[1 - seat] if len(decks_rec) == 2 else "",
            "y": y,
            "cand_crowns": int(crowns[seat]),
            "opp_crowns": int(crowns[1 - seat]),
            "duration_s": round(float(rec.get("end_tick", 0)) / 20.0, 2),
            "card_plays": int((rec.get("card_plays") or [0, 0])[seat]),
            "ability_windows": int((rec.get("ability_windows") or [0, 0])[seat]),
            "ability_plays": int((rec.get("ability_plays") or [0, 0])[seat]),
        }
        if fpt is not None:
            row["first_play_s"] = round(float(fpt) / 20.0, 2)
        if cwd is not None:
            row["capped_wait_decisions"] = int(cwd)
        if decs is not None:
            row["decisions"] = int(decs)
        if rref is not None:
            row["run_refusals"] = int(rref)
        if stl is not None:
            row["stalled"] = bool(stl)
        for k in ("p50", "p95", "max"):
            if lm.get(k) is not None:
                row[f"latency_{k}_ms"] = float(lm[k])
            if nw.get(k) is not None:
                row[f"non_wait_{k}_ms"] = float(nw[k])
        by_game[str(rec.get("game"))] = row

    if not by_game:
        return outcomes
    if not outcomes:
        return list(by_game.values())
    merged: list[dict[str, Any]] = []
    for o in outcomes:
        extra = by_game.get(str(o.get("game")))
        merged.append({**o, **extra} if extra else o)
    return merged


def _fmt_mmss(sec: float) -> str:
    s = int(round(max(0.0, sec)))
    return f"{s // 60}:{s % 60:02d}"


def _fmt_wl(wins: float, games: int) -> str:
    """Format win/loss record cleanly as ``6W–14L`` (or ``6W–13L–1D`` with draws)."""
    if abs(wins - round(wins)) > 1e-6:
        w_i = int(wins)
        dr = int(round((wins - w_i) * 2))
        l_i = max(0, games - w_i - dr)
        return f"{w_i}W–{l_i}L–{dr}D"
    w_i = int(round(wins))
    l_i = max(0, games - w_i)
    return f"{w_i}W–{l_i}L"


def _fmt_ms(val: float | None) -> str:
    if val is None:
        return "—"
    v = float(val)
    return f"{v:.2f} ms" if v < 1.0 else f"{v:.1f} ms"


def _short_lbl(text: str, limit: int = 30) -> str:
    return text if len(text) <= limit else (text[: limit - 1] + "…")


def _hardware_label(summary: dict[str, Any], out: Path) -> str | None:
    hw = (summary.get("runtime") or {}).get("hardware")
    if not isinstance(hw, dict):
        gpath = out / "games.jsonl"
        if gpath.exists():
            for ln in gpath.read_text(encoding="utf-8").splitlines():
                if not ln.strip():
                    continue
                try:
                    rec = json.loads(ln)
                    if isinstance(rec.get("hardware"), dict):
                        hw = rec["hardware"]
                        break
                except json.JSONDecodeError:
                    continue
    if not isinstance(hw, dict):
        return None
    gpu = hw.get("gpu")
    cpu = hw.get("cpu")
    cores = hw.get("cores")
    n_cores = len(cores) if isinstance(cores, list) else (int(cores) if isinstance(cores, int) else None)
    if gpu:
        return f"GPU: {gpu}"
    if cpu:
        short_cpu = str(cpu).split("(")[0].strip()
        return f"CPU: {short_cpu} ({n_cores}c)" if n_cores else f"CPU: {short_cpu}"
    return None


def _esc(val: Any) -> str:
    return _html.escape(str(val), quote=True)


def _heat_style(wr_pct: float) -> tuple[str, str]:
    """Return subtle, high-contrast (background_hex, text_hex) for a 0..100 win-rate cell."""
    t = max(0.0, min(1.0, wr_pct / 100.0))
    # Smooth soft coral (#f8c8d0) -> warm paper (#fbf6e2) -> soft emerald (#bcebd9)
    if t < 0.5:
        u = t / 0.5
        r = int(round(248 + (251 - 248) * u))
        g = int(round(200 + (246 - 200) * u))
        b = int(round(208 + (226 - 208) * u))
    else:
        u = (t - 0.5) / 0.5
        r = int(round(251 + (188 - 251) * u))
        g = int(round(246 + (235 - 246) * u))
        b = int(round(226 + (217 - 226) * u))
    bg = f"#{r:02x}{g:02x}{b:02x}"
    fg = "#7f1d2d" if wr_pct < 20.0 else ("#0b543c" if wr_pct >= 70.0 else "#121a33")
    return bg, fg


def _find_browser() -> str | None:
    """Locate a local Chromium/Chrome/Edge binary for crisp HTML -> PDF/PNG rendering."""
    env_bin = os.environ.get("TOWERBENCH_CHROME") or os.environ.get("CHROME_BIN")
    if env_bin and Path(env_bin).is_file():
        return env_bin
    for name in ("google-chrome", "chromium", "chromium-browser", "chrome", "msedge"):
        p = shutil.which(name)
        if p:
            return p
    candidates = [
        Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"),
        Path("/Applications/Chromium.app/Contents/MacOS/Chromium"),
        Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
        Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
    ]
    for c in candidates:
        if c.is_file():
            return str(c)
    pup_root = Path.home() / ".cache" / "puppeteer" / "chrome"
    if pup_root.exists():
        for exe in sorted(pup_root.glob("**/chrome"), reverse=True):
            if exe.is_file() and os.access(exe, os.X_OK):
                return str(exe)
    return None


def _render_elo_ladder_svg(
    bot_name: str,
    elo_val: float,
    elo_ci: list[float] | None,
    ref_elos: dict[str, Any],
) -> str:
    items: list[tuple[str, float, float, bool]] = [
        (k, float(v["elo"]), float(v.get("elo_se", 0.0)) * 1.96, False)
        for k, v in ref_elos.items()
        if v.get("elo") is not None
    ]
    cand_err = 0.5 * (float(elo_ci[1]) - float(elo_ci[0])) if elo_ci else 0.0
    items.append((f"{bot_name} (Candidate)", float(elo_val), cand_err, True))
    items.sort(key=lambda t: t[1], reverse=True)

    lo_raw = min(v - e for _, v, e, _ in items)
    hi_raw = max(v + e for _, v, e, _ in items)
    xmin = max(400.0, math.floor((lo_raw - 60.0) / 100.0) * 100.0)
    xmax = math.ceil((hi_raw + 80.0) / 100.0) * 100.0
    span = max(200.0, xmax - xmin)

    w = 920
    row_h = 40
    top_pad = 16
    bot_pad = 34
    h = top_pad + len(items) * row_h + bot_pad
    x_left = 258.0
    x_right = 742.0
    plot_w = x_right - x_left

    def sx(val: float) -> float:
        return x_left + (val - xmin) / span * plot_w

    step = 200.0 if span > 650.0 else 100.0
    ticks = []
    t = math.ceil(xmin / step) * step
    while t <= xmax + 1e-6:
        ticks.append(t)
        t += step

    parts = [f'<svg viewBox="0 0 {w} {h}" class="chart-svg" role="img" aria-label="Elo placement ladder">']
    # Gridlines & axis ticks
    y_bot = top_pad + len(items) * row_h
    for tv in ticks:
        tx = sx(tv)
        parts.append(f'<line x1="{tx:.1f}" y1="{top_pad}" x2="{tx:.1f}" y2="{y_bot}" stroke="#e3e3dc" stroke-dasharray="3,3" stroke-width="1"/>')
        parts.append(f'<text x="{tx:.1f}" y="{y_bot + 18}" text-anchor="middle" fill="#5b6278" font-size="11" font-family="var(--font-mono)">{int(tv)}</text>')
    parts.append(f'<line x1="{x_left:.1f}" y1="{y_bot}" x2="{x_right:.1f}" y2="{y_bot}" stroke="#c9c9bf" stroke-width="1"/>')

    for i, (lbl, val, err, is_cand) in enumerate(items):
        yc = top_pad + i * row_h + row_h / 2.0
        if is_cand:
            parts.append(
                f'<rect x="6" y="{yc - 17:.1f}" width="{w - 12}" height="34" rx="8" fill="#eef3ff" stroke="#c7d7fe" stroke-width="1"/>'
            )
        bar_x = x_left
        bar_w = max(4.0, sx(val) - x_left)
        bar_fill = "#1f4fd6" if is_cand else "#64748b"
        bar_op = "0.92" if is_cand else "0.75"
        parts.append(
            f'<rect x="{bar_x:.1f}" y="{yc - 9:.1f}" width="{bar_w:.1f}" height="18" rx="4" fill="{bar_fill}" fill-opacity="{bar_op}"/>'
        )
        # Error whisker
        if err > 0:
            x1 = max(x_left, sx(val - err))
            x2 = min(x_right, sx(val + err))
            wh_col = "#121a33" if is_cand else "#334155"
            parts.append(f'<line x1="{x1:.1f}" y1="{yc:.1f}" x2="{x2:.1f}" y2="{yc:.1f}" stroke="{wh_col}" stroke-width="2"/>')
            parts.append(f'<line x1="{x1:.1f}" y1="{yc - 5:.1f}" x2="{x1:.1f}" y2="{yc + 5:.1f}" stroke="{wh_col}" stroke-width="1.8"/>')
            parts.append(f'<line x1="{x2:.1f}" y1="{yc - 5:.1f}" x2="{x2:.1f}" y2="{yc + 5:.1f}" stroke="{wh_col}" stroke-width="1.8"/>')
        # Point dot
        dot_fill = "#f2b01e" if is_cand else "#ffffff"
        dot_stroke = "#121a33" if is_cand else "#334155"
        parts.append(f'<circle cx="{sx(val):.1f}" cy="{yc:.1f}" r="{4.5 if is_cand else 3.2}" fill="{dot_fill}" stroke="{dot_stroke}" stroke-width="1.6"/>')

        # Left label
        lbl_col = "#121a33" if is_cand else "#3b4669"
        lbl_wt = "700" if is_cand else "500"
        parts.append(
            f'<text x="{x_left - 12:.1f}" y="{yc + 4:.1f}" text-anchor="end" fill="{lbl_col}" font-size="11.5" font-weight="{lbl_wt}" font-family="var(--font-mono)">{_esc(_short_lbl(lbl))}</text>'
        )
        # Right numeric readout
        if is_cand and elo_ci is not None:
            val_txt = f"~{val:.0f} ({float(elo_ci[0]):.0f}–{float(elo_ci[1]):.0f})"
        elif err > 0:
            val_txt = f"{val:.0f} ± {err:.0f}"
        else:
            val_txt = f"{val:.0f}"
        parts.append(
            f'<text x="{x_right + 14:.1f}" y="{yc + 4:.1f}" text-anchor="start" fill="{lbl_col}" font-size="12" font-weight="{lbl_wt}" font-family="var(--font-mono)">{val_txt}</text>'
        )

    parts.append("</svg>")
    return "\n".join(parts)


def _render_crown_svg(cdiffs: list[int]) -> str:
    bins = [-3, -2, -1, 0, 1, 2, 3]
    counts = [sum(1 for d in cdiffs if d == b) for b in bins]
    ymax = max(counts) if counts and max(counts) > 0 else 1

    w, h = 420, 195
    pad_l, pad_r, pad_t, pad_b = 34, 14, 22, 34
    pw = w - pad_l - pad_r
    ph = h - pad_t - pad_b

    parts = [f'<svg viewBox="0 0 {w} {h}" class="chart-svg" role="img" aria-label="Crown margin distribution">']
    for frac in (0.0, 0.5, 1.0):
        y = pad_t + ph * (1.0 - frac)
        parts.append(f'<line x1="{pad_l}" y1="{y:.1f}" x2="{w - pad_r}" y2="{y:.1f}" stroke="#ecece6" stroke-width="1"/>')
        gv = int(round(ymax * frac))
        parts.append(f'<text x="{pad_l - 8}" y="{y + 3.5:.1f}" text-anchor="end" fill="#5b6278" font-size="10" font-family="var(--font-mono)">{gv}</text>')

    slot = pw / len(bins)
    bar_w = slot * 0.62
    for i, (b, c) in enumerate(zip(bins, counts)):
        xc = pad_l + (i + 0.5) * slot
        bh = (c / ymax) * ph if c > 0 else 0.0
        y = pad_t + ph - bh
        col = "#9f1239" if b == -3 else ("#c9304a" if b < 0 else ("#94a3b8" if b == 0 else ("#12805c" if b < 3 else "#065f46")))
        if bh > 0:
            parts.append(f'<rect x="{xc - bar_w / 2:.1f}" y="{y:.1f}" width="{bar_w:.1f}" height="{bh:.1f}" rx="4" fill="{col}" fill-opacity="0.88"/>')
            parts.append(f'<text x="{xc:.1f}" y="{y - 5:.1f}" text-anchor="middle" fill="#121a33" font-size="10.5" font-weight="700" font-family="var(--font-mono)">{c}</text>')
        lbl = f"{b:+d}" if b != 0 else "0"
        parts.append(f'<text x="{xc:.1f}" y="{h - 14}" text-anchor="middle" fill="#3b4669" font-size="10.5" font-family="var(--font-mono)">{lbl}</text>')
    parts.append(f'<line x1="{pad_l}" y1="{pad_t + ph}" x2="{w - pad_r}" y2="{pad_t + ph}" stroke="#c9c9bf" stroke-width="1"/>')
    parts.append("</svg>")
    return "\n".join(parts)


def _render_duration_svg(d_win: list[float], d_loss: list[float]) -> str:
    all_d = d_win + d_loss
    hi_t = max(315.0, (max(all_d) + 15.0) if all_d else 315.0)
    n_bins = 12
    edges = np.linspace(0.0, hi_t, n_bins + 1)
    hw, _ = np.histogram(d_win, bins=edges) if d_win else (np.zeros(n_bins, int), edges)
    hl, _ = np.histogram(d_loss, bins=edges) if d_loss else (np.zeros(n_bins, int), edges)
    totals = hw + hl
    ymax = int(max(totals)) if len(totals) and max(totals) > 0 else 1

    w, h = 420, 195
    pad_l, pad_r, pad_t, pad_b = 34, 14, 24, 34
    pw = w - pad_l - pad_r
    ph = h - pad_t - pad_b

    def sx(t: float) -> float:
        return pad_l + (t / hi_t) * pw

    parts = [f'<svg viewBox="0 0 {w} {h}" class="chart-svg" role="img" aria-label="Game duration distribution">']
    for frac in (0.0, 0.5, 1.0):
        y = pad_t + ph * (1.0 - frac)
        parts.append(f'<line x1="{pad_l}" y1="{y:.1f}" x2="{w - pad_r}" y2="{y:.1f}" stroke="#ecece6" stroke-width="1"/>')
        gv = int(round(ymax * frac))
        parts.append(f'<text x="{pad_l - 8}" y="{y + 3.5:.1f}" text-anchor="end" fill="#5b6278" font-size="10" font-family="var(--font-mono)">{gv}</text>')

    for i in range(n_bins):
        x0 = sx(float(edges[i])) + 1.5
        x1 = sx(float(edges[i + 1])) - 1.5
        bw = max(2.0, x1 - x0)
        h_l = (int(hl[i]) / ymax) * ph
        h_w = (int(hw[i]) / ymax) * ph
        y_base = pad_t + ph
        if h_l > 0:
            parts.append(f'<rect x="{x0:.1f}" y="{y_base - h_l:.1f}" width="{bw:.1f}" height="{h_l:.1f}" rx="2" fill="#c9304a" fill-opacity="0.80"/>')
        if h_w > 0:
            parts.append(f'<rect x="{x0:.1f}" y="{y_base - h_l - h_w:.1f}" width="{bw:.1f}" height="{h_w:.1f}" rx="2" fill="#12805c" fill-opacity="0.88"/>')

    # Phase markers: 2x (120s), OT (180s), TB (300s)
    for t_mark, lbl in [(120.0, "2×"), (180.0, "OT"), (300.0, "TB")]:
        if t_mark <= hi_t:
            xm = sx(t_mark)
            parts.append(f'<line x1="{xm:.1f}" y1="{pad_t}" x2="{xm:.1f}" y2="{pad_t + ph}" stroke="#16245c" stroke-dasharray="3,3" stroke-width="1.1" stroke-opacity="0.55"/>')
            parts.append(f'<text x="{xm:.1f}" y="{pad_t - 6}" text-anchor="middle" fill="#16245c" font-size="9.5" font-weight="700" font-family="var(--font-mono)">{lbl}</text>')

    for t_tick in (0, 60, 120, 180, 240, 300):
        if t_tick <= hi_t:
            xt = sx(float(t_tick))
            parts.append(f'<text x="{xt:.1f}" y="{h - 14}" text-anchor="middle" fill="#3b4669" font-size="10" font-family="var(--font-mono)">{t_tick // 60}:00</text>')
    parts.append(f'<line x1="{pad_l}" y1="{pad_t + ph}" x2="{w - pad_r}" y2="{pad_t + ph}" stroke="#c9c9bf" stroke-width="1"/>')
    parts.append("</svg>")
    return "\n".join(parts)


def build_report_html(summary: dict[str, Any], out_dir: str | Path) -> str:
    """Build a self-contained, single-file HTML/CSS/SVG analytics report."""
    out = Path(out_dir)
    games = _load_game_telemetry(summary, out)

    bot_name = str(summary.get("bot", "candidate"))
    snap_id = str(summary.get("snapshot_id", ""))
    game_data = str(summary.get("game_data", ""))
    card_level = int(summary.get("card_level") or 11)
    mode = str(summary.get("mode", "generalist")).capitalize()
    mode_detail = str(summary.get("mode_detail", ""))
    total_games = int(summary.get("total_clean_games") or len(games) or 0)
    seed = summary.get("seed")
    elo_val = summary.get("elo")
    elo_ci = summary.get("elo_ci95")
    meta_wr = summary.get("meta_win_rate")
    meta_wr_ci = summary.get("meta_win_rate_ci95")
    per_opp = summary.get("per_opponent") or {}
    ref_elos = summary.get("reference_elos") or {}
    matrix = summary.get("deck_opponent_matrix") or {}
    runtime = dict(summary.get("runtime") or {})

    # Aggregate latency fallbacks from games when re-rendering older summaries
    p50_all = runtime.get("latency_p50_ms")
    p95_all = runtime.get("latency_p95_ms")
    max_all = runtime.get("latency_max_ms")
    p50_nw = runtime.get("non_wait_p50_ms")
    p95_nw = runtime.get("non_wait_p95_ms")
    max_nw = runtime.get("non_wait_max_ms")
    if p95_all is None and any("latency_p95_ms" in g for g in games):
        p95_all = round(float(np.median([g["latency_p95_ms"] for g in games if "latency_p95_ms" in g])), 2)
    if max_all is None and any("latency_max_ms" in g for g in games):
        max_all = round(float(max(g["latency_max_ms"] for g in games if "latency_max_ms" in g)), 2)
    if p95_nw is None and any("non_wait_p95_ms" in g for g in games):
        p95_nw = round(float(np.median([g["non_wait_p95_ms"] for g in games if "non_wait_p95_ms" in g])), 2)
    if max_nw is None and any("non_wait_max_ms" in g for g in games):
        max_nw = round(float(max(g["non_wait_max_ms"] for g in games if "non_wait_max_ms" in g)), 2)

    # KPI values (clean headline metrics — no redundant subtitles)
    if elo_val is not None:
        kpi_elo_main = f"~{float(elo_val):.0f}"
    else:
        kpi_elo_main = "N/A"

    total_wins = sum(float(st.get("wins", 0.0)) for st in per_opp.values()) if per_opp else sum(float(g.get("y", 0.0)) for g in games)
    if meta_wr is not None:
        kpi_wr_main = f"{100.0 * float(meta_wr):.1f}%"
    else:
        raw_wr = (100.0 * total_wins / total_games) if total_games > 0 else 0.0
        kpi_wr_main = f"{raw_wr:.1f}%"

    kpi_lat_main = (
        f"{float(p50_all):.2f} <span class='kpi-unit'>ms</span>" if (p50_all is not None and float(p50_all) < 1.0)
        else (f"{float(p50_all):.1f} <span class='kpi-unit'>ms</span>" if p50_all is not None else "—")
    )
    hw_lbl = _hardware_label(summary, out)

    hangs = int(runtime.get("hangs", 0))
    illegal = int(runtime.get("illegal_actions", 0))
    errors = int(runtime.get("bot_errors", 0))
    faults = int(runtime.get("faults", 0))
    clean_ok = (hangs == 0 and illegal == 0 and errors == 0 and faults == 0)
    if clean_ok:
        kpi_health_main = '<span class="pill-ok">CLEAN</span>'
    elif hangs > 0 and illegal == 0 and errors == 0 and faults == 0:
        kpi_health_main = f'<span class="pill-warn">{hangs} HANG{"S" if hangs != 1 else ""}</span>'
    else:
        kpi_health_main = '<span class="pill-warn">ISSUES</span>'

    # Elo Ladder SVG
    elo_svg = _render_elo_ladder_svg(bot_name, float(elo_val), elo_ci, ref_elos) if elo_val is not None else ""

    # Per-Opponent Scoreboard rows
    opp_cdiff: dict[str, list[int]] = {}
    opp_dur: dict[str, list[float]] = {}
    for g in games:
        oid = str(g.get("opp_id", ""))
        if "cand_crowns" in g and "opp_crowns" in g:
            opp_cdiff.setdefault(oid, []).append(int(g["cand_crowns"]) - int(g["opp_crowns"]))
        if "duration_s" in g:
            opp_dur.setdefault(oid, []).append(float(g["duration_s"]))

    ordered_opps = sorted(
        per_opp.keys(),
        key=lambda o: float((ref_elos.get(o) or {}).get("elo") or 0.0),
        reverse=True,
    )
    opp_rows_html = []
    for oid in ordered_opps:
        st = per_opp[oid]
        relo = (ref_elos.get(oid) or {}).get("elo")
        relo_s = f"{float(relo):.0f}" if relo is not None else "—"
        w_n = float(st.get("wins", 0.0))
        g_n = int(st.get("games", 0))
        wr = 100.0 * float(st.get("win_rate") or 0.0)
        ci = st.get("ci95") or [0.0, 1.0]
        cd = opp_cdiff.get(oid)
        if cd:
            cd_m = float(np.mean(cd))
            cd_cls = "delta-pos" if cd_m > 0.05 else ("delta-neg" if cd_m < -0.05 else "delta-neu")
            cd_html = f'<span class="{cd_cls}">{cd_m:+.2f}</span>'
        else:
            cd_html = "—"
        du = opp_dur.get(oid)
        du_s = _fmt_mmss(float(np.mean(du))) if du else "—"
        wl_str = _fmt_wl(w_n, g_n)
        bar_col = "#12805c" if wr >= 55.0 else ("#1f4fd6" if wr >= 35.0 else "#c9304a")
        opp_rows_html.append(f"""
        <tr>
          <td class="mono opp-name" title="{_esc(oid)}">{_esc(oid).replace("-", "-<wbr>").replace("_", "_<wbr>")}</td>
          <td class="mono num">{relo_s}</td>
          <td class="mono num"><strong>{wl_str}</strong></td>
          <td>
            <div class="wr-cell">
              <div class="wr-bar-track"><div class="wr-bar-fill" style="width:{min(100.0, max(0.0, wr)):.1f}%;background:{bar_col}"></div></div>
              <span class="mono wr-txt"><strong>{wr:.1f}%</strong></span>
            </div>
          </td>
          <td class="mono num">{cd_html}</td>
          <td class="mono num">{du_s}</td>
        </tr>""")

    # Diagnostics Panel 1: Crown Margin
    cdiffs = [int(g["cand_crowns"]) - int(g["opp_crowns"]) for g in games if "cand_crowns" in g and "opp_crowns" in g]
    crown_badge = f"Mean Δ {np.mean(cdiffs):+.2f}" if cdiffs else "No data"
    crown_svg = (
        _render_crown_svg(cdiffs)
        + '<div class="crown-legend"><span class="loss-dir">◀ Lost</span><span class="win-dir">Won ▶</span></div>'
        if cdiffs else '<div class="empty-note">Crown telemetry unavailable</div>'
    )

    # Diagnostics Panel 2: Duration
    d_win = [float(g["duration_s"]) for g in games if "duration_s" in g and float(g.get("y", 0.0)) > 0.5]
    d_loss = [float(g["duration_s"]) for g in games if "duration_s" in g and float(g.get("y", 0.0)) <= 0.5]
    dur_legend = []
    if d_win:
        dur_legend.append(f'<span class="leg-item"><i class="dot" style="background:#12805c"></i>Win med {_fmt_mmss(float(np.median(d_win)))}</span>')
    if d_loss:
        dur_legend.append(f'<span class="leg-item"><i class="dot" style="background:#c9304a"></i>Loss med {_fmt_mmss(float(np.median(d_loss)))}</span>')
    dur_svg = _render_duration_svg(d_win, d_loss) if (d_win or d_loss) else '<div class="empty-note">Duration telemetry unavailable</div>'

    # Diagnostics Panel 3: Latency rows
    lat_rows = [
        ("Median (p50)", p50_all, p50_nw),
        ("95th (p95)", p95_all, p95_nw),
        ("Max", max_all, max_nw),
    ]
    lat_max_val = max([float(v) for _, a, b in lat_rows for v in (a, b) if v is not None] or [1.0])
    lat_html_rows = []
    for lbl, va, vn in lat_rows:
        wa = (100.0 * float(va) / lat_max_val) if va is not None else 0.0
        wn = (100.0 * float(vn) / lat_max_val) if vn is not None else 0.0
        sa = _fmt_ms(va)
        sn = _fmt_ms(vn)
        lat_html_rows.append(f"""
        <div class="lat-group">
          <div class="lat-label">{lbl}</div>
          <div class="lat-bars">
            <div class="lat-row"><div class="lat-track"><div class="lat-fill lat-all" style="width:{wa:.1f}%"></div></div><span class="mono lat-val">{sa}</span></div>
            <div class="lat-row"><div class="lat-track"><div class="lat-fill lat-nw" style="width:{wn:.1f}%"></div></div><span class="mono lat-val">{sn}</span></div>
          </div>
        </div>""")

    # Diagnostics Panel 4: Seat Symmetry & Activity
    s0_g = [g for g in games if g.get("seat") == 0]
    s1_g = [g for g in games if g.get("seat") == 1]
    s0_wr = 100.0 * float(np.mean([g["y"] for g in s0_g])) if s0_g else None
    s1_wr = 100.0 * float(np.mean([g["y"] for g in s1_g])) if s1_g else None
    s0_cp = float(np.mean([g["card_plays"] for g in s0_g if "card_plays" in g])) if any("card_plays" in g for g in s0_g) else None
    s1_cp = float(np.mean([g["card_plays"] for g in s1_g if "card_plays" in g])) if any("card_plays" in g for g in s1_g) else None

    total_plays = runtime.get("card_plays")
    avg_plays = (float(total_plays) / total_games) if (total_plays is not None and total_games > 0) else None
    aw = int(runtime.get("ability_windows", 0))
    ap = int(runtime.get("ability_plays", 0))
    decisions_tot = int(runtime.get("decisions", 0))

    # Deck x Opponent Heatmap Table (sorted strongest -> weakest)
    hm_html = ""
    if matrix:
        hm_opps = sorted(
            {o for row in matrix.values() for o in row},
            key=lambda o: float((ref_elos.get(o) or {}).get("elo") or 0.0),
            reverse=True,
        )
        deck_stats: list[tuple[str, float, float, int]] = []
        for d, row in matrix.items():
            ws = sum(float(cell.get("wins", 0.0)) for cell in row.values())
            gs = sum(int(cell.get("games", 0)) for cell in row.values())
            deck_stats.append((d, (ws / gs) if gs > 0 else -1.0, ws, gs))
        deck_stats.sort(key=lambda t: (-t[1], -t[3], t[0]))

        is_gen = summary.get("mode", "generalist") == "generalist"
        hm_title = "Your Deck vs. Opponent Bot" if is_gen else "Opponent Deck vs. Opponent Bot"
        row_hdr_lbl = "Your Deck ↓" if is_gen else "Opponent Deck ↓"
        deck_pct = 21.0
        ov_pct_w = 15.0
        opp_pct_w = (100.0 - deck_pct - ov_pct_w) / max(len(hm_opps), 1)
        colgroup = (
            f'<colgroup><col style="width:{deck_pct:.1f}%">'
            + "".join(f'<col style="width:{opp_pct_w:.2f}%">' for _ in hm_opps)
            + f'<col style="width:{ov_pct_w:.1f}%"></colgroup>'
        )
        ths = "".join(
            f'<th class="mono hm-opp-th" title="{_esc(o)}">{_esc(o).replace("-", "-<wbr>")}</th>'
            for o in hm_opps
        )
        hm_rows = []
        for d, wr, ws, gs in deck_stats:
            tds = []
            for o in hm_opps:
                cell = matrix.get(d, {}).get(o)
                if cell and cell.get("games", 0) > 0:
                    cw = float(cell["wins"])
                    cg = int(cell["games"])
                    pct = 100.0 * cw / cg
                    bg, fg = _heat_style(pct)
                    tds.append(f'<td class="hm-cell mono" style="background:{bg};color:{fg}"><strong>{pct:.0f}%</strong><span class="hm-n">{_fmt_wl(cw, cg)}</span></td>')
                else:
                    tds.append('<td class="hm-cell hm-empty mono">—</td>')
            if gs > 0:
                ov_pct = 100.0 * wr
                bg, fg = _heat_style(ov_pct)
                ov_td = f'<td class="hm-cell hm-overall mono" style="background:{bg};color:{fg}"><strong>{ov_pct:.0f}%</strong><span class="hm-n">{_fmt_wl(ws, gs)}</span></td>'
            else:
                ov_td = '<td class="hm-cell hm-overall hm-empty mono">—</td>'
            hm_rows.append(f'<tr><td class="hm-deck mono">{_esc(d)}</td>{"".join(tds)}{ov_td}</tr>')

        # Bottom Overall marginal row (per-opponent overall win rate + grand total)
        foot_tds = []
        grand_w = 0.0
        grand_g = 0
        for o in hm_opps:
            ow = sum(float(matrix.get(d, {}).get(o, {}).get("wins", 0.0)) for d in matrix)
            og = sum(int(matrix.get(d, {}).get(o, {}).get("games", 0)) for d in matrix)
            grand_w += ow
            grand_g += og
            if og > 0:
                opct = 100.0 * ow / og
                bg, fg = _heat_style(opct)
                foot_tds.append(f'<td class="hm-cell hm-foot-cell mono" style="background:{bg};color:{fg}"><strong>{opct:.0f}%</strong><span class="hm-n">{_fmt_wl(ow, og)}</span></td>')
            else:
                foot_tds.append('<td class="hm-cell hm-foot-cell hm-empty mono">—</td>')
        if grand_g > 0:
            gpct = 100.0 * grand_w / grand_g
            bg, fg = _heat_style(gpct)
            grand_td = f'<td class="hm-cell hm-overall hm-foot-cell mono" style="background:{bg};color:{fg}"><strong>{gpct:.0f}%</strong><span class="hm-n">{_fmt_wl(grand_w, grand_g)}</span></td>'
        else:
            grand_td = '<td class="hm-cell hm-overall hm-foot-cell hm-empty mono">—</td>'
        hm_foot = f'<tfoot><tr><td class="hm-deck hm-foot-label">All Decks (Total)</td>{"".join(foot_tds)}{grand_td}</tr></tfoot>'

        hm_html = f"""
        <section class="card page-break-before">
          <div class="card-head">
            <div>
              <h2>{_esc(hm_title)}</h2>
            </div>
            <div class="hm-scale">
              <span>0%</span>
              <span class="hm-grad"></span>
              <span>100%</span>
            </div>
          </div>
          <div class="table-wrap">
            <table class="hm-table">
              {colgroup}
              <thead>
                <tr>
                  <th rowspan="2" class="hm-row-lbl">{_esc(row_hdr_lbl)}</th>
                  <th colspan="{len(hm_opps)}" class="hm-super">Opponent Bot →</th>
                  <th rowspan="2" class="hm-overall-th">Overall (W–L)</th>
                </tr>
                <tr>{ths}</tr>
              </thead>
              <tbody>{"".join(hm_rows)}</tbody>
              {hm_foot}
            </table>
          </div>
        </section>"""

    # Page 2 secondary analytics: Opponent Deck Matchups + Game Phase & Telemetry
    p2_extra_html = ""
    if games:
        opp_deck_agg: dict[str, dict[str, float]] = {}
        phase_agg: dict[str, dict[str, float]] = {
            "Regulation (≤3:00)": {"w": 0.0, "g": 0},
            "Overtime (3:00–5:00)": {"w": 0.0, "g": 0},
            "Tiebreaker (5:00)": {"w": 0.0, "g": 0},
        }
        fp_vals: list[float] = []
        tot_dur_s = 0.0
        tot_cp = 0
        has_cp = False
        tot_cw = 0
        tot_dec_g = 0
        tot_rref = 0
        has_rref = False
        stalled_cnt = 0
        has_stalled = False
        for g in games:
            odk = str(g.get("opp_deck") or "")
            if odk:
                st_o = opp_deck_agg.setdefault(odk, {"w": 0.0, "g": 0})
                st_o["g"] += 1
                st_o["w"] += float(g.get("y", 0.0))
            if "duration_s" in g:
                ds = float(g["duration_s"])
                tot_dur_s += ds
                ph = "Regulation (≤3:00)" if ds <= 180.0 else ("Overtime (3:00–5:00)" if ds < 299.0 else "Tiebreaker (5:00)")
                phase_agg[ph]["g"] += 1
                phase_agg[ph]["w"] += float(g.get("y", 0.0))
            if "first_play_s" in g and g["first_play_s"] is not None:
                fp_vals.append(float(g["first_play_s"]))
            if "card_plays" in g:
                tot_cp += int(g["card_plays"])
                has_cp = True
            if "capped_wait_decisions" in g:
                tot_cw += int(g["capped_wait_decisions"])
                tot_dec_g += int(g.get("decisions") or 0)
            if "run_refusals" in g:
                tot_rref += int(g["run_refusals"])
                has_rref = True
            if "stalled" in g:
                stalled_cnt += 1 if g["stalled"] else 0
                has_stalled = True

        # Fallback to diagnostics dict if per-game fields were omitted
        diag = summary.get("diagnostics") or {}
        if not has_rref and diag.get("run_refusals") is not None:
            tot_rref = int(diag["run_refusals"])
            has_rref = True
        if not has_stalled and diag.get("stalled_games") is not None:
            stalled_cnt = int(diag["stalled_games"])
            has_stalled = True
        elif not has_stalled and runtime.get("stalled_games") is not None:
            stalled_cnt = int(runtime["stalled_games"])
            has_stalled = True

        # Left card: Win Rate vs Opponent's Deck (only when >=2 distinct opponent decks exist)
        min_mu_g = 2 if sum(1 for v in opp_deck_agg.values() if v["g"] >= 2) >= 4 else 1
        mu_items = [
            (v["w"] / v["g"], int(v["g"]), v["w"], dk)
            for dk, v in opp_deck_agg.items() if v["g"] >= min_mu_g
        ]
        mu_card_html = ""
        if len(mu_items) >= 2:
            mu_items.sort(key=lambda t: (-t[0], -t[1], t[3]))
            k_show = min(5, max(1, len(mu_items) // 2))
            best_mu = mu_items[:k_show]
            worst_mu = list(reversed(mu_items[-k_show:]))
            easy_rows = "".join(
                f'<div class="mu-row"><span class="mu-deck mono">{_esc(dk)}</span>'
                f'<span class="mu-stat mono"><strong>{100.0*wr:.0f}%</strong> · {_fmt_wl(w_v, g_v)}</span></div>'
                for wr, g_v, w_v, dk in best_mu
            )
            hard_rows = "".join(
                f'<div class="mu-row"><span class="mu-deck mono">{_esc(dk)}</span>'
                f'<span class="mu-stat mono"><strong>{100.0*wr:.0f}%</strong> · {_fmt_wl(w_v, g_v)}</span></div>'
                for wr, g_v, w_v, dk in worst_mu
            )
            mu_card_html = f"""
            <div class="card">
              <div class="card-head"><div><h2>Win Rate vs. Opponent's Deck</h2></div></div>
              <div class="mu-split">
                <div class="mu-col good"><h3>Best Matchups</h3>{easy_rows}</div>
                <div class="mu-col bad"><h3>Hardest Matchups</h3>{hard_rows}</div>
              </div>
            </div>"""

        # Right card: Game Phase & Telemetry
        phase_rows_html = []
        for lbl, st_p in phase_agg.items():
            if st_p["g"] > 0:
                pct = 100.0 * st_p["w"] / st_p["g"]
                col = "#12805c" if pct >= 55.0 else ("#c9304a" if pct <= 45.0 else "#1f4fd6")
                phase_rows_html.append(
                    f'<div class="phase-row">'
                    f'<span class="phase-lbl">{lbl}</span>'
                    f'<div class="phase-track"><div class="phase-fill" style="width:{pct:.1f}%;background:{col}"></div></div>'
                    f'<span class="phase-val mono"><strong>{pct:.0f}%</strong> ({_fmt_wl(st_p["w"], int(st_p["g"]))})</span>'
                    f'</div>'
                )
        beh_boxes: list[str] = []
        if fp_vals:
            beh_boxes.append(f'<div class="beh-box"><div class="beh-k">First Play Avg</div><div class="beh-v mono">{float(np.mean(fp_vals)):.1f}s</div></div>')
        if has_cp and tot_dur_s > 0:
            beh_boxes.append(f'<div class="beh-box"><div class="beh-k">Card Tempo</div><div class="beh-v mono">{tot_cp / (tot_dur_s / 60.0):.1f}/m</div></div>')
        if aw > 0:
            beh_boxes.append(f'<div class="beh-box"><div class="beh-k">Ability Usage</div><div class="beh-v mono">{100.0 * ap / aw:.1f}%</div></div>')
        if tot_dec_g > 0:
            beh_boxes.append(f'<div class="beh-box"><div class="beh-k">10-Elixir Leak</div><div class="beh-v mono">{100.0 * tot_cw / tot_dec_g:.1f}%</div></div>')
        if has_rref:
            beh_boxes.append(f'<div class="beh-box"><div class="beh-k">Run Refusals</div><div class="beh-v mono">{tot_rref}</div></div>')
        if has_stalled:
            beh_boxes.append(f'<div class="beh-box"><div class="beh-k">Stalled Games</div><div class="beh-v mono">{stalled_cnt} / {total_games or len(games)}</div></div>')

        phase_card_html = ""
        if phase_rows_html or beh_boxes:
            beh_strip = f'<div class="beh-grid">{"".join(beh_boxes)}</div>' if beh_boxes else ""
            phase_card_html = f"""
            <div class="card">
              <div class="card-head"><div><h2>Game Phase &amp; Telemetry</h2></div></div>
              <div class="phase-list">{"".join(phase_rows_html)}</div>
              {beh_strip}
            </div>"""

        if mu_card_html and phase_card_html:
            p2_extra_html = f'<section class="p2-grid">{mu_card_html}{phase_card_html}</section>'
        elif mu_card_html or phase_card_html:
            p2_extra_html = f'<section>{mu_card_html}{phase_card_html}</section>'

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>TowerBench Eval — {_esc(bot_name)}</title>
<style>
  :root {{
    --font-body: "Inter", "Lato", system-ui, -apple-system, "Segoe UI", sans-serif;
    --font-mono: "JetBrains Mono", "DejaVu Sans Mono", ui-monospace, Consolas, monospace;
    --bg: #f7f8fa;
    --navy: #16245c;
    --brand: #1f4fd6;
    --brand-soft: #eef3ff;
    --gold: #f2b01e;
    --gold-soft: #fff3d1;
    --gold-ink: #7a5300;
    --green: #12805c;
    --green-soft: #ddf5ec;
    --red: #c9304a;
    --red-soft: #fde6ea;
    --surface: #ffffff;
    --surface-2: #f8fafc;
    --line: #e3e3dc;
    --text: #121a33;
    --text-2: #3b4669;
    --muted: #5b6278;
  }}
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    font-family: var(--font-body);
    background: var(--bg);
    color: var(--text);
    line-height: 1.45;
    -webkit-font-smoothing: antialiased;
    print-color-adjust: exact;
    -webkit-print-color-adjust: exact;
  }}
  .mono {{ font-family: var(--font-mono); font-variant-numeric: tabular-nums; }}
  .muted {{ color: var(--muted); font-size: 0.9em; }}

  /* Header Band */
  .hero {{
    background: linear-gradient(135deg, #16245c 0%, #1f4fd6 78%, #2e67f8 100%);
    color: #ffffff;
    padding: 20px 28px;
    border-bottom: 3px solid var(--gold);
  }}
  .hero-inner {{
    max-width: 1080px;
    margin: 0 auto;
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 16px;
    flex-wrap: wrap;
  }}
  .brand-row {{ display: flex; align-items: center; gap: 10px; margin-bottom: 4px; }}
  .brand-title {{ font-size: 13px; font-weight: 700; letter-spacing: 0.08em; text-transform: uppercase; color: #c9d6ff; }}
  .badge-unofficial {{
    background: var(--gold);
    color: #16245c;
    font-size: 10.5px;
    font-weight: 800;
    letter-spacing: 0.05em;
    padding: 2px 8px;
    border-radius: 999px;
    text-transform: uppercase;
  }}
  .hero h1 {{ font-size: 22px; font-weight: 800; letter-spacing: -0.02em; overflow-wrap: anywhere; word-break: break-word; }}
  .hero-meta {{ font-size: 12px; color: #dbe5ff; display: flex; gap: 14px; flex-wrap: wrap; margin-top: 4px; }}

  /* Container */
  .wrap {{ max-width: 1080px; margin: 18px auto 28px; padding: 0 20px; display: flex; flex-direction: column; gap: 14px; }}

  /* KPI Strip */
  .kpi-grid {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; }}
  .kpi {{
    background: var(--surface);
    border: 1px solid var(--line);
    border-radius: 12px;
    padding: 13px 16px;
    box-shadow: 0 1px 2px rgba(18, 26, 51, 0.04);
  }}
  .kpi-label {{ font-size: 11px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.06em; color: var(--muted); margin-bottom: 5px; }}
  .kpi-val {{ font-size: 24px; font-weight: 800; color: var(--text); letter-spacing: -0.02em; line-height: 1.15; }}
  .kpi-pm {{ font-size: 14px; font-weight: 600; color: var(--muted); }}
  .kpi-unit {{ font-size: 13px; font-weight: 600; color: var(--muted); }}
  .kpi-sub {{ font-size: 10.5px; color: var(--muted); margin-top: 4px; white-space: nowrap; }}
  .pill-ok {{ display: inline-block; background: var(--green-soft); color: var(--green); font-size: 14px; font-weight: 800; padding: 2px 10px; border-radius: 999px; letter-spacing: 0.04em; }}
  .pill-warn {{ display: inline-block; background: var(--red-soft); color: var(--red); font-size: 14px; font-weight: 800; padding: 2px 10px; border-radius: 999px; letter-spacing: 0.04em; }}

  /* Cards */
  .card {{
    background: var(--surface);
    border: 1px solid var(--line);
    border-radius: 12px;
    padding: 16px 18px;
    box-shadow: 0 1px 2px rgba(18, 26, 51, 0.04);
  }}
  .card-head {{ display: flex; justify-content: space-between; align-items: flex-start; gap: 12px; margin-bottom: 10px; flex-wrap: wrap; }}
  .card h2 {{ font-size: 14.5px; font-weight: 700; color: var(--text); letter-spacing: -0.01em; }}
  .card-sub {{ font-size: 11.5px; color: var(--muted); margin-top: 2px; }}
  .chart-svg {{ width: 100%; height: auto; display: block; }}
  .chip {{
    display: inline-flex; align-items: center; gap: 5px;
    background: var(--surface-2); border: 1px solid var(--line);
    border-radius: 999px; padding: 3px 9px; font-size: 11px; font-weight: 600; color: var(--text-2);
  }}

  /* Scoreboard Table */
  .table-wrap {{ overflow-x: auto; }}
  table.score-table {{ width: 100%; table-layout: fixed; border-collapse: collapse; font-size: 12.5px; margin-top: 10px; }}
  table.score-table th {{
    text-align: left; font-size: 11px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.04em;
    color: var(--muted); background: var(--surface-2); padding: 9px 10px; border-top: 1px solid var(--line); border-bottom: 1px solid var(--line);
    white-space: normal; overflow-wrap: break-word; line-height: 1.25;
  }}
  table.score-table th.num, table.score-table td.num {{ text-align: right; }}
  table.score-table td {{ padding: 9px 10px; border-bottom: 1px solid #efefe9; white-space: nowrap; color: var(--text); vertical-align: middle; }}
  table.score-table tr:last-child td {{ border-bottom: none; }}
  .opp-name {{ font-weight: 600; color: var(--navy); white-space: normal; overflow-wrap: anywhere; word-break: break-word; line-height: 1.3; }}
  .wr-cell {{ display: flex; align-items: center; gap: 8px; min-width: 0; }}
  .wr-bar-track {{ flex: 1 1 48px; max-width: 72px; min-width: 24px; height: 7px; background: #e8ebf2; border-radius: 999px; overflow: hidden; }}
  .wr-bar-fill {{ height: 100%; border-radius: 999px; }}
  .wr-txt {{ font-size: 12px; flex-shrink: 0; }}
  .delta-pos {{ background: var(--green-soft); color: var(--green); padding: 2px 7px; border-radius: 6px; font-weight: 700; font-size: 11.5px; }}
  .delta-neg {{ background: var(--red-soft); color: var(--red); padding: 2px 7px; border-radius: 6px; font-weight: 700; font-size: 11.5px; }}
  .delta-neu {{ background: #eef1f6; color: var(--text-2); padding: 2px 7px; border-radius: 6px; font-weight: 700; font-size: 11.5px; }}

  /* 2x2 Diagnostics Grid */
  .diag-grid {{ display: grid; grid-template-columns: repeat(2, 1fr); gap: 14px; }}
  .leg-row {{ display: flex; gap: 10px; align-items: center; font-size: 11px; color: var(--text-2); flex-wrap: wrap; }}
  .leg-item {{ display: inline-flex; align-items: center; gap: 5px; font-weight: 600; }}
  .dot {{ display: inline-block; width: 8px; height: 8px; border-radius: 999px; }}

  /* Latency bars */
  .lat-list {{ display: flex; flex-direction: column; gap: 11px; margin-top: 6px; }}
  .lat-group {{ display: grid; grid-template-columns: 88px 1fr; align-items: center; gap: 10px; }}
  .lat-label {{ font-size: 11.5px; font-weight: 600; color: var(--text-2); }}
  .lat-bars {{ display: flex; flex-direction: column; gap: 4px; }}
  .lat-row {{ display: flex; align-items: center; gap: 8px; }}
  .lat-track {{ flex: 1; height: 8px; background: #eef1f6; border-radius: 999px; overflow: hidden; }}
  .lat-fill {{ height: 100%; border-radius: 999px; }}
  .lat-all {{ background: var(--brand); }}
  .lat-nw {{ background: #0f766e; }}
  .lat-val {{ width: 64px; text-align: right; font-size: 11px; color: var(--text); font-weight: 600; }}
  .health-strip {{ display: flex; gap: 6px; flex-wrap: wrap; margin-top: 12px; padding-top: 10px; border-top: 1px solid #efefe9; }}

  /* Seat symmetry */
  .seat-grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 10px; margin-top: 4px; }}
  .seat-box {{ background: var(--surface-2); border: 1px solid var(--line); border-radius: 10px; padding: 12px 14px; }}
  .seat-tag {{ font-size: 11px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.05em; color: var(--muted); }}
  .seat-wr {{ font-size: 22px; font-weight: 800; color: var(--text); margin: 4px 0 2px; }}
  .seat-sub {{ font-size: 11.5px; color: var(--text-2); }}
  .seat-bar {{ height: 6px; background: #e2e8f0; border-radius: 999px; overflow: hidden; margin-top: 8px; }}
  .seat-bar > div {{ height: 100%; border-radius: 999px; }}

  /* Heatmap Table */
  table.hm-table {{ width: 100%; table-layout: fixed; border-collapse: separate; border-spacing: 3px; font-size: 11.5px; }}
  table.hm-table th {{ font-size: 10.5px; font-weight: 700; color: var(--text-2); padding: 6px 6px; text-align: center; vertical-align: bottom; line-height: 1.25; }}
  table.hm-table th.hm-opp-th {{ white-space: normal; overflow-wrap: anywhere; }}
  table.hm-table th.left {{ text-align: left; white-space: nowrap; }}
  table.hm-table th.hm-overall-th {{ border-left: 2px solid var(--navy); color: var(--navy); white-space: nowrap; }}
  td.hm-deck {{ font-weight: 600; color: var(--text); padding: 5px 10px 5px 4px; white-space: normal; overflow-wrap: anywhere; line-height: 1.25; }}
  td.hm-cell {{ text-align: center; padding: 5px 6px; border-radius: 6px; white-space: normal; overflow-wrap: break-word; line-height: 1.25; }}
  td.hm-overall {{ border-left: 2px solid var(--navy); border-top-left-radius: 2px; border-bottom-left-radius: 2px; }}
  td.hm-foot-label {{ font-weight: 800; color: var(--navy); border-top: 2px solid var(--navy); padding-top: 8px; }}
  td.hm-foot-cell {{ border-top: 2px solid var(--navy); border-top-left-radius: 2px; border-top-right-radius: 2px; }}
  td.hm-empty {{ background: #f8fafc; color: #94a3b8; }}
  .hm-n {{ font-size: 10px; opacity: 0.78; margin-left: 4px; }}
  .hm-scale {{ display: flex; align-items: center; gap: 6px; font-size: 10.5px; color: var(--muted); font-family: var(--font-mono); }}
  .hm-grad {{ display: inline-block; width: 64px; height: 8px; border-radius: 999px; background: linear-gradient(90deg, #f8c8d0, #fbf6e2, #bcebd9); border: 1px solid var(--line); }}
  .empty-note {{ padding: 36px 12px; text-align: center; color: var(--muted); font-size: 12px; }}

  .kpi-primary {{
    border-color: #b7c8f8;
    background: linear-gradient(180deg, #f6f9ff 0%, #ffffff 100%);
  }}
  .kpi-ref .kpi-val {{ color: #3b4669; font-weight: 700; }}
  .tag-ref {{
    display: inline-block; background: #eef1f6; color: #475569;
    font-size: 9.5px; font-weight: 700; letter-spacing: 0.05em;
    padding: 1px 6px; border-radius: 999px; margin-left: 5px; vertical-align: 1px;
  }}
  .section-divider {{
    margin: 14px 0 8px;
    padding-top: 12px;
    border-top: 1px dashed #e2e8f0;
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    gap: 8px;
    flex-wrap: wrap;
  }}
  .section-divider h3 {{ font-size: 12.5px; font-weight: 700; color: #3b4669; }}
  .crown-legend {{ display: flex; justify-content: space-between; font-size: 10.5px; font-weight: 600; margin-top: 4px; padding: 0 28px; }}
  .crown-legend .loss-dir {{ color: var(--red); }}
  .crown-legend .win-dir {{ color: var(--green); }}
  table.hm-table th.hm-super {{
    font-size: 10px; font-weight: 800; letter-spacing: 0.06em; text-transform: uppercase;
    color: var(--navy); background: #eef3ff; border-radius: 6px; padding: 5px 8px;
  }}
  table.hm-table th.hm-row-lbl {{
    text-align: left; font-size: 10px; font-weight: 800; letter-spacing: 0.06em;
    text-transform: uppercase; color: var(--navy); background: #f3f5fa;
    border-radius: 6px; padding: 6px 8px; vertical-align: middle;
  }}
  .p2-grid {{ display: grid; grid-template-columns: 1.15fr 1fr; gap: 14px; }}
  .mu-split {{ display: grid; grid-template-columns: 1fr 1fr; gap: 12px; margin-top: 4px; }}
  .mu-col h3 {{ font-size: 11px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.05em; margin-bottom: 6px; }}
  .mu-col.good h3 {{ color: var(--green); }}
  .mu-col.bad h3 {{ color: var(--red); }}
  .mu-row {{ display: flex; justify-content: space-between; align-items: center; gap: 8px; padding: 5px 8px; border-radius: 6px; background: var(--surface-2); margin-bottom: 4px; font-size: 11.5px; }}
  .mu-deck {{ font-weight: 600; color: var(--text); min-width: 0; overflow-wrap: anywhere; }}
  .mu-stat {{ font-size: 11px; color: var(--text-2); flex-shrink: 0; white-space: nowrap; }}
  .phase-list {{ display: flex; flex-direction: column; gap: 8px; margin-top: 4px; }}
  .phase-row {{ display: grid; grid-template-columns: 145px 1fr 108px; align-items: center; gap: 8px; font-size: 11.5px; }}
  .phase-lbl {{ font-weight: 600; color: var(--text); }}
  .phase-track {{ height: 8px; background: #eef1f6; border-radius: 999px; overflow: hidden; }}
  .phase-fill {{ height: 100%; border-radius: 999px; background: var(--brand); }}
  .phase-val {{ text-align: right; color: var(--text-2); font-size: 11px; }}
  .beh-grid {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px; margin-top: 12px; padding-top: 10px; border-top: 1px solid #efefe9; }}
  .beh-box {{ background: var(--surface-2); border: 1px solid var(--line); border-radius: 8px; padding: 8px 10px; }}
  .beh-k {{ font-size: 10px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.04em; color: var(--muted); }}
  .beh-v {{ font-size: 15px; font-weight: 800; color: var(--text); margin-top: 2px; }}

  footer {{ max-width: 1080px; margin: 0 auto 24px; padding: 0 20px; font-size: 11px; color: var(--muted); display: flex; justify-content: space-between; flex-wrap: wrap; gap: 8px; }}

  @media print {{
    @page {{ size: letter; margin: 6mm; }}
    body {{ background: #ffffff; zoom: 0.85; }}
    .table-wrap {{ overflow: visible; }}
    .hero {{ border-radius: 10px; padding: 12px 16px; }}
    .wrap {{ margin: 8px auto 0; padding: 0; gap: 8px; }}
    .card {{ box-shadow: none; break-inside: avoid; page-break-inside: avoid; padding: 10px 12px; }}
    .card-head {{ margin-bottom: 6px; }}
    .kpi {{ box-shadow: none; padding: 9px 12px; }}
    table.score-table td, table.score-table th {{ padding: 6px 10px; }}
    .section-divider {{ margin: 8px 0 4px; padding-top: 8px; }}
    table.hm-table {{ border-spacing: 2px; font-size: 10.5px; }}
    td.hm-deck, td.hm-cell {{ padding: 3px 6px; }}
    .p2-grid {{ gap: 10px; }}
    .mu-row {{ padding: 4px 7px; margin-bottom: 3px; }}
    .beh-grid {{ margin-top: 8px; padding-top: 8px; gap: 6px; }}
    .beh-box {{ padding: 6px 8px; }}
    .page-break-before {{ break-before: page; page-break-before: always; }}
    footer {{ padding: 8px 0 0; margin-bottom: 0; }}
  }}
</style>
</head>
<body>
  <header class="hero">
    <div class="hero-inner">
      <div>
        <div class="brand-row">
          <span class="brand-title">TowerBench Eval</span>
          <span class="badge-unofficial">Local Eval</span>
        </div>
        <h1 class="mono">{_esc(bot_name)}</h1>
        <div class="hero-meta">
          <span>Mode: <strong>{_esc(mode)}</strong> ({_esc(mode_detail)})</span>
          <span>Level: <strong>{card_level}</strong> (cards &amp; towers)</span>
          <span>Games: <strong>{total_games}</strong> paired</span>
          <span>Snapshot: <strong class="mono">{_esc(snap_id)}</strong></span>
          {f'<span>Seed: <strong class="mono">{_esc(seed)}</strong></span>' if seed is not None else ''}
        </div>
      </div>
    </div>
  </header>

  <main class="wrap">
    <section class="kpi-grid">
      <div class="kpi kpi-primary">
        <div class="kpi-label">Meta Win Rate</div>
        <div class="kpi-val mono">{kpi_wr_main}</div>
      </div>
      <div class="kpi kpi-ref">
        <div class="kpi-label">Estimated Elo <span class="tag-ref">FOR REFERENCE</span></div>
        <div class="kpi-val mono">{kpi_elo_main}</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">Decision Latency (p50)</div>
        <div class="kpi-val mono">{kpi_lat_main}</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">Runtime Health</div>
        <div class="kpi-val">{kpi_health_main}</div>
      </div>
    </section>

    <section class="card">
      <div class="card-head">
        <div>
          <h2>Head-to-Head vs. Reference Bots</h2>
        </div>
        <span class="chip mono">Snapshot {_esc(snap_id)}</span>
      </div>
      <div class="table-wrap">
        <table class="score-table">
          <colgroup>
            <col style="width:34%">
            <col style="width:9%">
            <col style="width:14%">
            <col style="width:19%">
            <col style="width:12%">
            <col style="width:12%">
          </colgroup>
          <thead>
            <tr>
              <th>Opponent Bot</th>
              <th class="num">Ref Elo</th>
              <th class="num">Record</th>
              <th>Win Rate</th>
              <th class="num">Avg ΔCrowns</th>
              <th class="num">Avg Duration</th>
            </tr>
          </thead>
          <tbody>{"".join(opp_rows_html)}</tbody>
        </table>
      </div>
      {f'<div class="section-divider"><h3>Estimated Elo <span class="tag-ref">FOR REFERENCE ONLY</span></h3></div>{elo_svg}' if elo_svg else ''}
    </section>

    <section class="diag-grid">
      <div class="card">
        <div class="card-head">
          <div>
            <h2>Crown Margin</h2>
          </div>
          <span class="chip mono">{crown_badge}</span>
        </div>
        {crown_svg}
      </div>

      <div class="card">
        <div class="card-head">
          <div>
            <h2>Game Duration</h2>
          </div>
          <div class="leg-row">{"".join(dur_legend)}</div>
        </div>
        {dur_svg}
      </div>

      <div class="card">
        <div class="card-head">
          <div>
            <h2>Per-Decision Wall Time</h2>
          </div>
          <div class="leg-row">
            <span class="leg-item"><i class="dot" style="background:var(--brand)"></i>All</span>
            <span class="leg-item"><i class="dot" style="background:#0f766e"></i>Non-WAIT</span>
          </div>
        </div>
        <div class="lat-list">{"".join(lat_html_rows)}</div>
        <div class="health-strip mono">
          <span class="chip">Hangs (&gt;3s): {hangs}</span>
          <span class="chip">Illegal: {illegal}</span>
          <span class="chip">Errors: {errors}</span>
          <span class="chip">Faults: {faults}</span>
          {f'<span class="chip">{_esc(hw_lbl)}</span>' if hw_lbl else ''}
        </div>
      </div>

      <div class="card">
        <div class="card-head">
          <div>
            <h2>Seat Symmetry</h2>
          </div>
        </div>
        <div class="seat-grid">
          <div class="seat-box">
            <div class="seat-tag">Seat 0 · Bottom</div>
            <div class="seat-wr mono">{f'{s0_wr:.1f}%' if s0_wr is not None else '—'}</div>
            <div class="seat-sub mono">n = {len(s0_g)}{f' · {s0_cp:.1f} plays/g' if s0_cp is not None else ''}</div>
            <div class="seat-bar"><div style="width:{min(100.0, s0_wr or 0.0):.1f}%;background:#1f4fd6"></div></div>
          </div>
          <div class="seat-box">
            <div class="seat-tag">Seat 1 · Top</div>
            <div class="seat-wr mono">{f'{s1_wr:.1f}%' if s1_wr is not None else '—'}</div>
            <div class="seat-sub mono">n = {len(s1_g)}{f' · {s1_cp:.1f} plays/g' if s1_cp is not None else ''}</div>
            <div class="seat-bar"><div style="width:{min(100.0, s1_wr or 0.0):.1f}%;background:#0f766e"></div></div>
          </div>
        </div>
        <div class="health-strip mono">
          {f'<span class="chip">Plays/game: {avg_plays:.1f}</span>' if avg_plays is not None else ''}
          {f'<span class="chip">Hero/Champ abilities: {ap}/{aw} ({100.0*ap/aw:.2f}%)</span>' if aw > 0 else ''}
          {f'<span class="chip">Decisions: {decisions_tot:,}</span>' if decisions_tot > 0 else ''}
        </div>
      </div>
    </section>

    {hm_html}
    {p2_extra_html}
  </main>

  <footer class="mono">
    <span>TowerBench Local Evaluation SDK · Estimated Elo &amp; CI for reference only</span>
    <span>crforge data {_esc(game_data or snap_id)}</span>
  </footer>
</body>
</html>"""


def _render_html_with_browser(html_path: Path, pdf_path: Path, png_path: Path, *, deck_rows: int = 0) -> bool:
    """Render ``report.html`` to crisp vector ``report.pdf`` and retina ``dashboard.png`` via headless Chrome."""
    browser = _find_browser()
    if not browser:
        return False
    url = html_path.resolve().as_uri()
    est_h = 1320 + (420 + deck_rows * 34 if deck_rows > 0 else 280)
    for mode_flag in ("--headless=new", "--headless"):
        base = [browser, mode_flag, "--disable-gpu", "--no-sandbox", "--hide-scrollbars"]
        try:
            subprocess.run(
                [*base, f"--print-to-pdf={pdf_path.resolve()}", "--no-pdf-header-footer", url],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=45,
            )
            subprocess.run(
                [*base, f"--window-size=1140,{est_h}", "--force-device-scale-factor=2", f"--screenshot={png_path.resolve()}", url],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=45,
            )
            if pdf_path.exists() and pdf_path.stat().st_size > 1000:
                return True
        except Exception:
            continue
    return False


def _save_matplotlib_fallback(summary: dict[str, Any], out: Path, *, write_pdf: bool) -> list[Path]:
    """Generate clean standalone PNG charts (and fallback ``report.pdf`` if no browser was available)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Lato", "DejaVu Sans", "Liberation Sans"],
        "axes.edgecolor": "#cbd5e1",
        "axes.labelcolor": "#334155",
        "xtick.color": "#334155",
        "ytick.color": "#334155",
    })

    written: list[Path] = []
    figs: list[Any] = []
    bot_name = str(summary.get("bot", "candidate"))
    snap_id = str(summary.get("snapshot_id", ""))
    mode = str(summary.get("mode", "generalist")).capitalize()
    elo_val = summary.get("elo")
    elo_ci = summary.get("elo_ci95")
    ref_elos = summary.get("reference_elos") or {}
    matrix = summary.get("deck_opponent_matrix") or {}
    runtime = dict(summary.get("runtime") or {})
    games = _load_game_telemetry(summary, out)

    def _clean(ax: Any) -> None:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    # 1. Elo Ladder
    if elo_val is not None:
        fig, ax = plt.subplots(figsize=(8.6, 4.0))
        items = [(k, float(v["elo"]), float(v.get("elo_se", 0.0)) * 1.96, False)
                 for k, v in ref_elos.items() if v.get("elo") is not None]
        cand_err = 0.5 * (float(elo_ci[1]) - float(elo_ci[0])) if elo_ci else 0.0
        items.append((f"{bot_name} (Candidate)", float(elo_val), cand_err, True))
        items.sort(key=lambda t: t[1])
        y = np.arange(len(items))
        vals = [t[1] for t in items]
        errs = [t[2] for t in items]
        colors = ["#1f4fd6" if t[3] else "#64748b" for t in items]
        ax.barh(y, vals, color=colors, alpha=0.9, height=0.52)
        ax.errorbar(vals, y, xerr=errs, fmt="none", ecolor="#121a33", elinewidth=1.5, capsize=4)
        for yi, v, e, is_c in zip(y, vals, errs, [t[3] for t in items]):
            ax.text(v + e + 12, yi, f"{v:.0f} ± {e:.0f}" if e > 0 else f"{v:.0f}",
                    va="center", fontsize=9.5, fontweight="bold" if is_c else "normal", color="#121a33")
        ax.set_yticks(y)
        ax.set_yticklabels([t[0] for t in items], fontsize=9.5)
        ax.set_xlabel("Estimated Elo (for reference only)")
        ax.set_title(f"{bot_name} — {mode} Estimated Elo [for reference only]\nSnapshot: {snap_id}", fontsize=10.5, fontweight="bold")
        ax.set_xlim(max(400.0, min(v - e for v, e in zip(vals, errs)) - 90.0), max(v + e for v, e in zip(vals, errs)) + 170.0)
        ax.grid(axis="x", linestyle="--", alpha=0.3)
        _clean(ax)
        fig.tight_layout()
        p1 = out / "elo_ladder.png"
        fig.savefig(p1, dpi=150, bbox_inches="tight")
        written.append(p1)
        figs.append(fig)

    # 2. Diagnostics 2x2
    if games or runtime:
        fig, axes = plt.subplots(2, 2, figsize=(10.0, 6.4))
        fig.suptitle(f"{bot_name} — Gameplay & Runtime Diagnostics", fontsize=11, fontweight="bold")
        cdiffs = [int(g["cand_crowns"]) - int(g["opp_crowns"]) for g in games if "cand_crowns" in g and "opp_crowns" in g]
        ax = axes[0, 0]
        if cdiffs:
            bins = [-3, -2, -1, 0, 1, 2, 3]
            cnts = [sum(1 for d in cdiffs if d == b) for b in bins]
            cols = ["#9f1239" if b == -3 else "#c9304a" if b < 0 else "#94a3b8" if b == 0 else "#12805c" for b in bins]
            ax.bar(bins, cnts, color=cols, alpha=0.88, width=0.65)
            ax.set_xticks(bins)
            ax.set_xticklabels([f"{b:+d}" if b != 0 else "0" for b in bins])
            ax.set_title(f"Crown Margin (mean {np.mean(cdiffs):+.2f})", fontsize=9.5, fontweight="bold")
            ax.grid(axis="y", linestyle="--", alpha=0.3)
            _clean(ax)
        else:
            ax.axis("off")

        ax = axes[0, 1]
        d_win = [float(g["duration_s"]) for g in games if "duration_s" in g and float(g.get("y", 0.0)) > 0.5]
        d_loss = [float(g["duration_s"]) for g in games if "duration_s" in g and float(g.get("y", 0.0)) <= 0.5]
        if d_win or d_loss:
            series, lbls, cols = [], [], []
            if d_win:
                series.append(d_win); lbls.append(f"Wins ({len(d_win)})"); cols.append("#12805c")
            if d_loss:
                series.append(d_loss); lbls.append(f"Losses ({len(d_loss)})"); cols.append("#c9304a")
            ax.hist(series, bins=12, stacked=True, color=cols, alpha=0.84, label=lbls, edgecolor="#ffffff")
            ax.legend(fontsize=8)
            ax.set_title("Game Duration (s)", fontsize=9.5, fontweight="bold")
            ax.grid(axis="y", linestyle="--", alpha=0.3)
            _clean(ax)
        else:
            ax.axis("off")

        ax = axes[1, 0]
        p50_a, p50_n = runtime.get("latency_p50_ms"), runtime.get("non_wait_p50_ms")
        if p50_a is not None or p50_n is not None:
            ax.bar([0, 1], [float(p50_a or 0.0), float(p50_n or 0.0)], color=["#1f4fd6", "#0f766e"], width=0.45)
            ax.set_xticks([0, 1])
            ax.set_xticklabels(["All p50", "Non-WAIT p50"])
            ax.set_ylabel("ms")
            ax.set_title("Decision Latency (p50)", fontsize=9.5, fontweight="bold")
            ax.grid(axis="y", linestyle="--", alpha=0.3)
            _clean(ax)
        else:
            ax.axis("off")

        ax = axes[1, 1]
        s0 = [g for g in games if g.get("seat") == 0]
        s1 = [g for g in games if g.get("seat") == 1]
        if s0 or s1:
            ax.bar([0, 1], [100.0 * np.mean([g["y"] for g in s0]) if s0 else 0.0,
                            100.0 * np.mean([g["y"] for g in s1]) if s1 else 0.0],
                   color=["#1f4fd6", "#0f766e"], width=0.45)
            ax.set_xticks([0, 1])
            ax.set_xticklabels(["Seat 0", "Seat 1"])
            ax.set_ylim(0, 105)
            ax.set_ylabel("Win Rate (%)")
            ax.set_title("Seat Symmetry", fontsize=9.5, fontweight="bold")
            ax.grid(axis="y", linestyle="--", alpha=0.3)
            _clean(ax)
        else:
            ax.axis("off")

        fig.tight_layout(rect=[0, 0, 1, 0.94])
        p2 = out / "diagnostics.png"
        fig.savefig(p2, dpi=150, bbox_inches="tight")
        written.append(p2)
        figs.append(fig)

    # 3. Deck Heatmap
    if matrix:
        opps = sorted({o for row in matrix.values() for o in row},
                      key=lambda o: float((ref_elos.get(o) or {}).get("elo") or 0.0), reverse=True)
        dstats = sorted(
            [(d, sum(float(c.get("wins", 0.0)) for c in row.values()) / max(sum(int(c.get("games", 0)) for c in row.values()), 1),
              sum(int(c.get("games", 0)) for c in row.values()))
             for d, row in matrix.items()],
            key=lambda t: (-t[1], -t[2], t[0]),
        )
        decks = [t[0] for t in dstats]
        if decks and opps:
            n_rows = len(decks) + 1
            n_cols = len(opps) + 1
            grid = np.full((n_rows, n_cols), np.nan)
            cnts = np.zeros((n_rows, n_cols), dtype=int)
            for ri, (d, wr, gs) in enumerate(dstats):
                for ci, o in enumerate(opps):
                    cell = matrix.get(d, {}).get(o)
                    if cell and cell.get("games", 0) > 0:
                        grid[ri, ci] = 100.0 * float(cell["wins"]) / int(cell["games"])
                        cnts[ri, ci] = int(cell["games"])
                if gs > 0:
                    grid[ri, len(opps)] = 100.0 * wr
                    cnts[ri, len(opps)] = gs
            # Bottom Overall marginal row
            gw, gg = 0.0, 0
            for ci, o in enumerate(opps):
                ow = sum(float(matrix.get(d, {}).get(o, {}).get("wins", 0.0)) for d in matrix)
                og = sum(int(matrix.get(d, {}).get(o, {}).get("games", 0)) for d in matrix)
                gw += ow
                gg += og
                if og > 0:
                    grid[len(decks), ci] = 100.0 * ow / og
                    cnts[len(decks), ci] = og
            if gg > 0:
                grid[len(decks), len(opps)] = 100.0 * gw / gg
                cnts[len(decks), len(opps)] = gg
            fig, ax = plt.subplots(figsize=(max(7.2, 1.9 * n_cols + 2.4), max(4.6, 0.36 * n_rows + 1.8)))
            cmap = plt.cm.RdYlGn.with_extremes(bad="#f1f5f9")
            im = ax.imshow(grid, cmap=cmap, vmin=0.0, vmax=100.0, aspect="auto")
            ax.set_xticks(np.arange(n_cols))
            ax.set_xticklabels(list(opps) + ["Overall"], rotation=18, ha="right", fontsize=8.8)
            ax.set_yticks(np.arange(n_rows))
            ax.set_yticklabels(list(decks) + ["Overall"], fontsize=8.8)
            ax.axvline(len(opps) - 0.5, color="#16245c", linewidth=2.0)
            ax.axhline(len(decks) - 0.5, color="#16245c", linewidth=2.0)
            for ri in range(n_rows):
                for ci in range(n_cols):
                    if cnts[ri, ci] > 0:
                        v = grid[ri, ci]
                        is_marg = (ci == len(opps) or ri == len(decks))
                        ax.text(ci, ri, f"{v:.0f}% ({cnts[ri, ci]})", ha="center", va="center",
                                fontsize=7.8, color="#121a33" if 25 <= v <= 78 else "#ffffff",
                                fontweight="bold" if is_marg else "normal")
            fig.colorbar(im, ax=ax, fraction=0.04, pad=0.03).set_label("Win Rate (%)")
            ax.set_title(f"{bot_name} — Your Deck vs. Opponent Bot", fontsize=10.5, fontweight="bold")
            fig.tight_layout()
            p3 = out / "deck_heatmap.png"
            fig.savefig(p3, dpi=150, bbox_inches="tight")
            written.append(p3)
            figs.append(fig)

    if write_pdf and figs:
        pdf_path = out / "report.pdf"
        with PdfPages(pdf_path) as pdf:
            for f in figs:
                pdf.savefig(f, bbox_inches="tight")
        written.append(pdf_path)
    for f in figs:
        plt.close(f)
    return written


def save_eval_plots(summary: dict[str, Any], out_dir: str | Path) -> list[Path]:
    """Write ``report.html`` (zero-dependency HTML/SVG dashboard), ``report.pdf``, and PNGs."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    # 1. Always write self-contained report.html (zero external dependencies)
    html_path = out / "report.html"
    html_path.write_text(build_report_html(summary, out), encoding="utf-8")
    written.append(html_path)

    # 2. Prefer headless browser for crisp vector report.pdf + retina dashboard.png
    pdf_path = out / "report.pdf"
    dash_png = out / "dashboard.png"
    browser_ok = _render_html_with_browser(
        html_path, pdf_path, dash_png,
        deck_rows=len(summary.get("deck_opponent_matrix") or {}),
    )
    if browser_ok:
        written.append(pdf_path)
        if dash_png.exists():
            written.append(dash_png)

    # 3. Also write standalone matplotlib PNG charts (and fallback report.pdf if no browser)
    try:
        written.extend(_save_matplotlib_fallback(summary, out, write_pdf=not browser_ok))
    except ImportError:
        pass

    return written
