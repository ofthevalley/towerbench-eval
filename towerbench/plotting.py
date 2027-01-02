"""Visual report generator (self-contained HTML dashboard, vector PDF, and PNGs) for ``towerbench eval``."""
from __future__ import annotations

from datetime import datetime, timezone
import html as _html
import json
import math
import os
import re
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


def _short_lbl(text: str, limit: int = 34) -> str:
    return text if len(text) <= limit else (text[: limit - 1] + "…")


def _clean_opp_display(oid: str, meta: dict[str, Any] | None = None) -> tuple[str, bool]:
    """Return ``(clean_name, is_local)`` stripping legacy ``(measured here)`` suffixes."""
    s = str(oid).strip()
    is_local = bool((meta or {}).get("local"))
    if s.lower().endswith("(measured here)"):
        s = s[: -len("(measured here)")].strip()
        is_local = True
    return s, is_local


def _slugify_short(text: str, limit: int = 22) -> str:
    s = str(text or "bot").strip()
    s = re.sub(r":(make|build|create|factory|bot)$", "", s, flags=re.I)
    s = re.sub(r"[^a-zA-Z0-9]+", "-", s.lower()).strip("-")
    if len(s) > limit:
        s = s[:limit].rstrip("-")
    return s or "bot"


def _snap_meta_date_label(snap_id: str) -> str:
    """Parse ``YYYYMMDD`` tail from snapshot_id into ``YYYY/MM/DD`` (e.g. ``2026/12/24``)."""
    m = re.search(r"(20\d{2})(\d{2})(\d{2})$", str(snap_id or ""))
    if not m:
        return ""
    return f"{m.group(1)}/{m.group(2)}/{m.group(3)}"


def _render_snapshot_hero_meta(summary: dict[str, Any], snap_id: str) -> str:
    """Render Snapshot hero item with optional staleness/pinned badge and Meta pool day."""
    sf = summary.get("snapshot_freshness") or {}
    badge = ""
    if sf.get("stale"):
        if sf.get("source") == "bundled":
            lbl = "offline fallback"
        elif sf.get("age_days") is not None:
            lbl = f"{int(sf['age_days'])}d old"
        else:
            lbl = "cached"
        badge = f' <span class="snap-pill snap-pill-stale">{_esc(lbl)}</span>'
    elif sf.get("pinned") or summary.get("snapshot_pinned"):
        age = sf.get("age_days")
        lbl = f"pinned · {int(age)}d old" if (age is not None and int(age) >= 14) else "pinned"
        badge = f' <span class="snap-pill snap-pill-pinned">{_esc(lbl)}</span>'

    parts = [f'<span>Snapshot: <strong class="mono">{_esc(snap_id)}</strong>{badge}</span>']
    mp_day = str(sf.get("meta_pool_day") or "").strip()
    pub_day = str(sf.get("published_date") or "").strip()
    if mp_day and mp_day != pub_day:
        parts.append(f'<span>Meta pool: <strong class="mono">{_esc(mp_day)}</strong></span>')
    return "\n          ".join(parts)


def pdf_filename_for(summary: dict[str, Any]) -> str:
    """Short, self-identifying PDF filename (e.g. ``tb_cryptonite-r480_1200g_1225.pdf``)."""
    snap_id = str(summary.get("snapshot_id") or "")
    m_dt = re.search(r"20\d{2}(\d{4})$", snap_id)
    mmdd = m_dt.group(1) if m_dt else datetime.now(timezone.utc).strftime("%m%d")
    total_g = int(summary.get("total_clean_games", summary.get("games_scheduled")) or 0)
    g_part = f"_{total_g}g" if total_g > 0 else ""
    if summary.get("kind") == "multi_bot":
        n_bots = len(summary.get("local_bots") or summary.get("bots") or [])
        return f"tb_arena_{n_bots}bots{g_part}_{mmdd}.pdf"
    slug = _slugify_short(str(summary.get("bot") or "bot"))
    return f"tb_{slug}{g_part}_{mmdd}.pdf"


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


_TOWERBENCH_LOGO_SVG = (
    '<svg class="brand-logo" xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 32" aria-hidden="true">'
    '<rect width="32" height="32" rx="8" fill="#f2b01e"/>'
    '<path d="M8 24V8h3v3h3.5V8h3v3H21V8h3v16Z" fill="#16245c"/>'
    '<path d="M14 24v-4.2a2 2 0 0 1 4 0V24Z" fill="#f2b01e"/>'
    '</svg>'
)


def _heat_style(wr_pct: float, games: int | None = None) -> tuple[str, str]:
    """Return calm, lighthearted (background, text_hex) with pure white at 50%.

    Uses soft periwinkle blue (>50%, stronger/more) and soft coral-rose (<50%, weaker/less)
    across all heatmaps, while bot-identity highlights use soft lavender-violet.
    """
    diff = (wr_pct - 50.0) / 50.0  # -1..+1
    # Mild sample-size damping on background tint only (keep text crisp & readable for all n)
    conf = (games / (games + 3.0)) if (games is not None and games >= 0) else 1.0
    strength = abs(diff) * (0.45 + 0.55 * conf)
    alpha = min(0.24, strength * 0.26)
    if alpha < 0.02:
        bg = "#ffffff"
    elif diff > 0:
        bg = f"rgba(79, 131, 204, {alpha:.3f})"
    else:
        bg = f"rgba(212, 106, 118, {alpha:.3f})"
    if diff > 0.15:
        fg = "#16245c"
    elif diff < -0.15:
        fg = "#7f1d2a"
    else:
        fg = "#1e293b"
    return bg, fg


def _render_bot_h2h_matrix_card(
    bots_ordered: list[tuple[str, str, float | None, bool, bool]],
    local_h2h: dict[str, dict[str, dict[str, Any]]],
    ref_h2h_pct: dict[str, dict[str, float]],
    *,
    section_cls: str = "card",
    title: str = "Head-to-Head Win Rate",
) -> str:
    """Render a full square N x N Bot x Bot H2H win-rate heatmap matrix.

    ``bots_ordered`` entries: ``(bot_id, display_name, elo, is_local, is_highlight)``.
    Every cell (both locally played and official snapshot) uses the same diverging blue (>50%) /
    coral-red (<50%) color scale so multi-model and single-bot runs form a continuous heatmap.
    Locally played pairs display ``W–L`` + ``%`` with a subtle violet outline; snapshot pairs
    display ``%`` without the outline.
    """
    if len(bots_ordered) < 2:
        return ""
    n_bots = len(bots_ordered)
    rotate_cols = n_bots >= 7
    col_ths = []
    has_snap_cells = False
    single_hi = sum(1 for t in bots_ordered if t[4]) == 1
    for bid, disp, _elo, is_loc, is_hi in bots_ordered:
        is_any_loc = is_loc or is_hi
        if is_hi and single_hi:
            loc_b = '<br><span class="tag-local">YOU</span>' if not rotate_cols else ' <span class="tag-local">YOU</span>'
        elif is_any_loc:
            loc_b = '<br><span class="tag-local">LOCAL</span>' if not rotate_cols else ' <span class="tag-local">LOCAL</span>'
        else:
            loc_b = ""
        th_cls = "mono hm-opp-th hm-opp-local hm-col-hi" if is_any_loc else "mono hm-opp-th"
        if rotate_cols:
            th_cls += " hm-th-rot"
            inner = f'<div class="hm-rot-lbl">{_esc(_short_lbl(disp, 20))}{loc_b}</div>'
        else:
            inner = f'{_esc(_short_lbl(disp, 18)).replace("-", "-<wbr>")}{loc_b}'
        col_ths.append(f'<th class="{th_cls}" title="{_esc(disp)}">{inner}</th>')

    deck_pct = 24.0 if n_bots <= 6 else 20.0
    opp_pct_w = (100.0 - deck_pct) / max(n_bots, 1)
    colgroup = (
        f'<colgroup><col style="width:{deck_pct:.1f}%">'
        + "".join(f'<col style="width:{opp_pct_w:.2f}%">' for _ in bots_ordered)
        + "</colgroup>"
    )

    rows_html: list[str] = []
    for r_id, r_disp, r_elo, r_loc, r_hi in bots_ordered:
        r_any_loc = r_loc or r_hi
        tds: list[str] = []
        for c_id, c_disp, _c_elo, _c_loc, _c_hi in bots_ordered:
            if r_id == c_id:
                tds.append('<td class="hm-cell hm-self"></td>')
                continue
            lcell = (local_h2h.get(r_id) or {}).get(c_id)
            if lcell and int(lcell.get("games") or 0) > 0:
                cw = float(lcell.get("wins") or 0.0)
                cg = int(lcell.get("games") or 0)
                pct = 100.0 * cw / cg
                bg, fg = _heat_style(pct, cg)
                wl_s = f"{int(round(cw))}–{max(0, cg - int(round(cw)))}"
                tip = f"{r_disp} vs {c_disp}: {pct:.1f}% ({_fmt_wl(cw, cg)}) — played this run"
                tds.append(
                    f'<td class="hm-cell hm-local-cell mono" style="background:{bg};color:{fg}" '
                    f'title="{_esc(tip)}">{pct:.0f}%<span class="hm-n">({wl_s})</span></td>'
                )
            elif (ref_h2h_pct.get(r_id) or {}).get(c_id) is not None:
                has_snap_cells = True
                raw_v = float(ref_h2h_pct[r_id][c_id])
                est_p = round(raw_v * 100.0) if 0 < raw_v < 1.0 else round(raw_v)
                bg, fg = _heat_style(float(est_p))
                tip = f"{r_disp} vs {c_disp}: {est_p:.0f}% (official TowerBench snapshot)"
                tds.append(
                    f'<td class="hm-cell hm-snap-colored mono" style="background:{bg};color:{fg}" '
                    f'title="{_esc(tip)}">{est_p:.0f}%</td>'
                )
            else:
                tds.append('<td class="hm-cell hm-empty mono">—</td>')

        elo_s = f'<span class="hm-share">~{float(r_elo):.0f}</span>' if (r_elo is not None and r_any_loc) else (
            f'<span class="hm-share">{float(r_elo):.0f}</span>' if r_elo is not None else ""
        )
        if r_hi and single_hi:
            loc_b = ' <span class="tag-local">YOU</span>'
        elif r_any_loc:
            loc_b = ' <span class="tag-local">LOCAL</span>'
        else:
            loc_b = ""
        row_cls = "hm-row-loc" if r_any_loc else ""
        rows_html.append(
            f'<tr class="{row_cls}"><td class="hm-deck mono">'
            f'<span class="hm-deck-in"><span>{_esc(_short_lbl(r_disp, 24))}{loc_b}</span>{elo_s}</span></td>'
            f'{"".join(tds)}</tr>'
        )

    snap_leg = (
        '<span class="hm-leg-item"><span class="hm-sw hm-sw-new"></span>Played this run</span>'
        '<span class="hm-leg-item"><span class="hm-sw hm-sw-snap"></span>Official snapshot</span>'
        if has_snap_cells
        else '<span class="hm-leg-item"><span class="hm-sw hm-sw-new"></span>Played this run</span>'
    )

    return f"""
    <section class="{section_cls}">
      <div class="card-head">
        <div>
          <h2>{_esc(title)}</h2>
        </div>
        <div class="hm-scale">
          {snap_leg}
          <span class="hm-leg-sep"></span>
          <span>0%</span><span class="hm-grad"></span><span>100%</span>
        </div>
      </div>
      <div class="table-wrap">
        <table class="hm-table">
          {colgroup}
          <thead>
            <tr>
              <th rowspan="2" class="hm-row-lbl">Bot (Est. Elo) ↓</th>
              <th colspan="{n_bots}" class="hm-super">Opponent Bot →</th>
            </tr>
            <tr>
              {"".join(col_ths)}
            </tr>
          </thead>
          <tbody>{"".join(rows_html)}</tbody>
        </table>
      </div>
    </section>"""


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
    *,
    extra_highlights: list[tuple[str, float, list[float] | None, bool]] | None = None,
) -> str:
    # Tuples: (label, elo, half_ci, ci_pair_or_none, is_highlight, is_local_opp)
    items: list[tuple[str, float, float, list[float] | None, bool, bool]] = []
    for k, v in ref_elos.items():
        if v.get("elo") is not None:
            clean_k, is_loc = _clean_opp_display(k, v)
            se = float(v.get("elo_se", 0.0))
            items.append((clean_k, float(v["elo"]), se * 1.96, v.get("elo_ci95"), False, is_loc))
    if extra_highlights is not None:
        for h_name, h_elo, h_ci, h_loc in extra_highlights:
            h_err = 0.5 * (float(h_ci[1]) - float(h_ci[0])) if h_ci else 0.0
            items.append((h_name, float(h_elo), h_err, h_ci, True, h_loc))
    else:
        cand_err = 0.5 * (float(elo_ci[1]) - float(elo_ci[0])) if elo_ci else 0.0
        items.append((bot_name, float(elo_val), cand_err, elo_ci, True, False))
    items.sort(key=lambda t: t[1], reverse=True)

    lo_raw = min(v - e for _, v, e, _, _, _ in items)
    hi_raw = max(v + e for _, v, e, _, _, _ in items)
    xmin = max(400.0, math.floor((lo_raw - 60.0) / 100.0) * 100.0)
    xmax = math.ceil((hi_raw + 80.0) / 100.0) * 100.0
    span = max(200.0, xmax - xmin)

    w = 920
    row_h = 31 if len(items) >= 6 else 36
    top_pad = 12
    bot_pad = 28
    h = top_pad + len(items) * row_h + bot_pad
    x_left = 290.0
    x_right = 740.0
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
    y_bot = top_pad + len(items) * row_h
    for tv in ticks:
        tx = sx(tv)
        parts.append(f'<line x1="{tx:.1f}" y1="{top_pad}" x2="{tx:.1f}" y2="{y_bot}" stroke="#e3e3dc" stroke-dasharray="3,3" stroke-width="1"/>')
        parts.append(f'<text x="{tx:.1f}" y="{y_bot + 16}" text-anchor="middle" fill="#5b6278" font-size="10.5" font-family="var(--font-mono)">{int(tv)}</text>')
    parts.append(f'<line x1="{x_left:.1f}" y1="{y_bot}" x2="{x_right:.1f}" y2="{y_bot}" stroke="#c9c9bf" stroke-width="1"/>')

    for i, (lbl, val, err, ci_pair, is_cand, is_loc) in enumerate(items):
        yc = top_pad + i * row_h + row_h / 2.0
        half_r = (row_h - 4) / 2.0
        if is_cand or is_loc:
            parts.append(
                f'<rect x="6" y="{yc - half_r:.1f}" width="{w - 12}" height="{row_h - 4:.1f}" rx="7" fill="#f0f4fb" stroke="#c8d6ee" stroke-width="1"/>'
            )
        bar_x = x_left
        bar_w = max(4.0, sx(val) - x_left)
        bar_fill = "#243b7a" if (is_cand or is_loc) else "#9aa4b4"
        bar_op = "0.88" if (is_cand or is_loc) else "0.65"
        bar_h = 14 if row_h <= 32 else 16
        parts.append(
            f'<rect x="{bar_x:.1f}" y="{yc - bar_h / 2:.1f}" width="{bar_w:.1f}" height="{bar_h}" rx="4" fill="{bar_fill}" fill-opacity="{bar_op}"/>'
        )
        if err > 0:
            x1 = max(x_left, sx(val - err))
            x2 = min(x_right, sx(val + err))
            wh_col = "#16245c" if (is_cand or is_loc) else "#475569"
            parts.append(f'<line x1="{x1:.1f}" y1="{yc:.1f}" x2="{x2:.1f}" y2="{yc:.1f}" stroke="{wh_col}" stroke-width="1.8"/>')
            parts.append(f'<line x1="{x1:.1f}" y1="{yc - 4.5:.1f}" x2="{x1:.1f}" y2="{yc + 4.5:.1f}" stroke="{wh_col}" stroke-width="1.6"/>')
            parts.append(f'<line x1="{x2:.1f}" y1="{yc - 4.5:.1f}" x2="{x2:.1f}" y2="{yc + 4.5:.1f}" stroke="{wh_col}" stroke-width="1.6"/>')
        dot_fill = "#ffffff"
        dot_stroke = "#16245c" if (is_cand or is_loc) else "#475569"
        parts.append(f'<circle cx="{sx(val):.1f}" cy="{yc:.1f}" r="{4.0 if is_cand else 3.2}" fill="{dot_fill}" stroke="{dot_stroke}" stroke-width="1.8"/>')

        lbl_col = "#16245c" if (is_cand or is_loc) else "#3b4669"
        lbl_wt = "700" if (is_cand or is_loc) else "500"
        single_cand = sum(1 for t in items if t[4]) == 1
        if is_cand and single_cand:
            tag_x = x_left - 40.0
            parts.append(f'<rect x="{tag_x:.1f}" y="{yc - 7.5:.1f}" width="30" height="15" rx="7.5" fill="#e2ebfa" stroke="#b9ccef" stroke-width="0.7"/>')
            parts.append(f'<text x="{tag_x + 15:.1f}" y="{yc + 3:.1f}" text-anchor="middle" fill="#16245c" font-size="8.5" font-weight="700" font-family="var(--font-body)">YOU</text>')
            lbl_x = tag_x - 7.0
            lbl_txt = _short_lbl(lbl, 30)
        elif is_loc or is_cand:
            tag_x = x_left - 48.0
            parts.append(f'<rect x="{tag_x:.1f}" y="{yc - 7.5:.1f}" width="38" height="15" rx="7.5" fill="#e2ebfa" stroke="#b9ccef" stroke-width="0.7"/>')
            parts.append(f'<text x="{tag_x + 19:.1f}" y="{yc + 3:.1f}" text-anchor="middle" fill="#16245c" font-size="8.5" font-weight="700" font-family="var(--font-body)">LOCAL</text>')
            lbl_x = tag_x - 7.0
            lbl_txt = _short_lbl(lbl, 29)
        else:
            lbl_x = x_left - 12.0
            lbl_txt = _short_lbl(lbl, 35)
        parts.append(
            f'<text x="{lbl_x:.1f}" y="{yc + 3.8:.1f}" text-anchor="end" fill="{lbl_col}" font-size="11.5" font-weight="{lbl_wt}" font-family="var(--font-mono)">{_esc(lbl_txt)}</text>'
        )
        prefix = "~" if (is_cand or is_loc) else ""
        if err > 0:
            val_txt = f"{prefix}{val:.0f} ± {err:.0f}"
        else:
            val_txt = f"{prefix}{val:.0f}"
        parts.append(
            f'<text x="{x_right + 12:.1f}" y="{yc + 3.8:.1f}" text-anchor="start" fill="{lbl_col}" font-size="11.5" font-weight="{lbl_wt}" font-family="var(--font-mono)">{val_txt}</text>'
        )

    parts.append("</svg>")
    return "\n".join(parts)


def _render_crown_svg(cdiffs: list[int]) -> str:
    bins = [-3, -2, -1, 0, 1, 2, 3]
    counts = [sum(1 for d in cdiffs if d == b) for b in bins]
    ymax = max(counts) if counts and max(counts) > 0 else 1

    w, h = 420, 168
    pad_l, pad_r, pad_t, pad_b = 34, 14, 20, 30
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
        col = "#b84b58" if b == -3 else ("#d46a76" if b < 0 else ("#94a3b8" if b == 0 else ("#4f83cc" if b < 3 else "#3668b0")))
        if bh > 0:
            parts.append(f'<rect x="{xc - bar_w / 2:.1f}" y="{y:.1f}" width="{bar_w:.1f}" height="{bh:.1f}" rx="4" fill="{col}" fill-opacity="0.88"/>')
            parts.append(f'<text x="{xc:.1f}" y="{y - 5:.1f}" text-anchor="middle" fill="#121a33" font-size="10.5" font-weight="700" font-family="var(--font-mono)">{c}</text>')
        lbl = f"{b:+d}" if b != 0 else "0"
        parts.append(f'<text x="{xc:.1f}" y="{h - 14}" text-anchor="middle" fill="#3b4669" font-size="10.5" font-family="var(--font-mono)">{lbl}</text>')
    parts.append(f'<line x1="{pad_l}" y1="{pad_t + ph}" x2="{w - pad_r}" y2="{pad_t + ph}" stroke="#c9c9bf" stroke-width="1"/>')
    parts.append("</svg>")
    return "\n".join(parts)


def _render_duration_svg(d_win: list[float], d_loss: list[float]) -> str:
    """Two side-by-side upright duration histograms: 'When you WIN' (blue) and 'When you LOSE' (coral-red)."""
    # Align 20s bins cleanly to 1:00 / 2:00 (2x) / 3:00 (OT) / 4:00 / 5:00 (TB).
    # crforge adds an 80-tick (4.0s) pre-battle countdown, so regulation buzzer games end at
    # 184.05s (tick 3681); map 180..185s into the closing regulation bin so the chart matches
    # the Regulation (<=3:00) phase count.
    def _bin_val(t: float) -> float:
        return 179.9 if (180.0 < t <= 185.0) else t

    bw_s = 20.0
    bw_win = [_bin_val(t) for t in d_win]
    bw_loss = [_bin_val(t) for t in d_loss]
    all_d = bw_win + bw_loss
    hi_t = max(320.0, math.ceil(((max(all_d) + 1.0) if all_d else 320.0) / bw_s) * bw_s)
    n_bins = max(1, int(round(hi_t / bw_s)))
    edges = np.linspace(0.0, hi_t, n_bins + 1)
    hw, _ = np.histogram(bw_win, bins=edges) if bw_win else (np.zeros(n_bins, int), edges)
    hl, _ = np.histogram(bw_loss, bins=edges) if bw_loss else (np.zeros(n_bins, int), edges)
    pw_pct = (100.0 * hw / len(bw_win)) if bw_win else np.zeros(n_bins, float)
    pl_pct = (100.0 * hl / len(bw_loss)) if bw_loss else np.zeros(n_bins, float)
    raw_max = max(float(np.max(pw_pct)) if len(pw_pct) else 0.0, float(np.max(pl_pct)) if len(pl_pct) else 0.0, 10.0)
    ymax = float(math.ceil(raw_max / 10.0) * 10.0)

    w, h = 920, 186
    pad_t, pad_b = 42, 28
    plot_h = h - pad_t - pad_b
    gap = 46
    pad_l = 44
    pad_r = 16
    panel_w = (w - pad_l - pad_r - gap) / 2.0

    parts = [f'<svg viewBox="0 0 {w} {h}" class="chart-svg" role="img" aria-label="Game duration when winning vs losing">']

    def _draw_panel(x_left: float, pcts: np.ndarray, vals: list[float], title_lbl: str, fill_hex: str, med_hex: str, med_bg: str) -> None:
        def sx(t: float) -> float:
            return x_left + (t / hi_t) * panel_w

        y_base = pad_t + plot_h
        parts.append(
            f'<text x="{x_left:.1f}" y="15" text-anchor="start" fill="{med_hex}" '
            f'font-size="11.5" font-weight="700" font-family="var(--font-body)">{_esc(title_lbl)} ({len(vals)} games)</text>'
        )
        for frac in (0.0, 0.5, 1.0):
            y = y_base - plot_h * frac
            parts.append(f'<line x1="{x_left:.1f}" y1="{y:.1f}" x2="{x_left + panel_w:.1f}" y2="{y:.1f}" stroke="#ecece6" stroke-width="1"/>')
            gv = int(round(ymax * frac))
            parts.append(f'<text x="{x_left - 7:.1f}" y="{y + 3.5:.1f}" text-anchor="end" fill="#5b6278" font-size="9.5" font-family="var(--font-mono)">{gv}%</text>')

        for t_mark, lbl in [(120.0, "2×"), (180.0, "OT"), (300.0, "TB")]:
            if t_mark <= hi_t:
                xm = sx(t_mark)
                parts.append(f'<line x1="{xm:.1f}" y1="{pad_t:.1f}" x2="{xm:.1f}" y2="{y_base:.1f}" stroke="#64748b" stroke-dasharray="3,3" stroke-width="1.0" stroke-opacity="0.45"/>')
                parts.append(f'<text x="{xm:.1f}" y="{pad_t - 6:.1f}" text-anchor="middle" fill="#64748b" font-size="9" font-weight="600" font-family="var(--font-mono)">{lbl}</text>')

        for i in range(n_bins):
            x0 = sx(float(edges[i])) + 2.0
            x1 = sx(float(edges[i + 1])) - 2.0
            bw = max(3.0, x1 - x0)
            bh = (float(pcts[i]) / ymax) * plot_h
            if bh > 0.5:
                parts.append(f'<rect x="{x0:.1f}" y="{y_base - bh:.1f}" width="{bw:.1f}" height="{bh:.1f}" rx="3" fill="{fill_hex}" fill-opacity="0.86"/>')

        if vals:
            med_v = float(np.median(vals))
            mx = sx(med_v)
            med_lbl = f"med {_fmt_mmss(med_v)}"
            parts.append(f'<line x1="{mx:.1f}" y1="{pad_t:.1f}" x2="{mx:.1f}" y2="{y_base:.1f}" stroke="{med_hex}" stroke-width="1.8" stroke-dasharray="3,2.5"/>')
            # Clamp pill horizontally inside panel bounds and place cleanly above phase labels
            pill_w = 58.0
            px = min(max(mx - pill_w / 2.0, x_left), x_left + panel_w - pill_w)
            parts.append(f'<rect x="{px:.1f}" y="{pad_t - 23:.1f}" width="{pill_w:.1f}" height="15" rx="7.5" fill="{med_bg}" stroke="{med_hex}" stroke-width="0.9" stroke-opacity="0.5"/>')
            parts.append(f'<text x="{px + pill_w / 2.0:.1f}" y="{pad_t - 12.2:.1f}" text-anchor="middle" fill="{med_hex}" font-size="9" font-weight="700" font-family="var(--font-mono)">{med_lbl}</text>')

        parts.append(f'<line x1="{x_left:.1f}" y1="{y_base:.1f}" x2="{x_left + panel_w:.1f}" y2="{y_base:.1f}" stroke="#cbd5e1" stroke-width="1.1"/>')
        for t_tick in (0, 60, 120, 180, 240, 300):
            if t_tick <= hi_t:
                xt = sx(float(t_tick))
                parts.append(f'<text x="{xt:.1f}" y="{h - 8}" text-anchor="middle" fill="#3b4669" font-size="10" font-family="var(--font-mono)">{t_tick // 60}:00</text>')

    _draw_panel(pad_l, pw_pct, bw_win, "When you WIN", "#4f83cc", "#2c5694", "#e8f1fb")
    _draw_panel(pad_l + panel_w + gap, pl_pct, bw_loss, "When you LOSE", "#d46a76", "#9e3542", "#fbecee")

    parts.append("</svg>")
    return "\n".join(parts)


def build_report_html(summary: dict[str, Any], out_dir: str | Path) -> str:
    """Build a self-contained, single-file HTML/CSS/SVG analytics report."""
    out = Path(out_dir)
    games = _load_game_telemetry(summary, out)

    bot_name = str(summary.get("bot", "candidate"))
    uses_lookahead = bool(
        summary.get("needs_oracle")
        or (summary.get("runtime") or {}).get("needs_oracle")
        or ((summary.get("diagnostics") or {}).get("bot_meta") or {}).get("needs_oracle")
    )
    snap_id = str(summary.get("snapshot_id", ""))
    game_data = str(summary.get("game_data", ""))
    card_level = int(summary.get("card_level") or 11)
    mode = str(summary.get("mode", "generalist")).capitalize()
    mode_detail = str(summary.get("mode_detail", ""))
    if mode == "Generalist" and "tested_decks" in summary and summary.get("deck_weights"):
        coverage = f"{summary['tested_decks']}/{len(summary['deck_weights'])} ({summary['meta_coverage']:.1%})"
        mode_detail = f"{mode_detail} {coverage}".strip()
    total_games = int(summary.get("total_clean_games", len(games)) or 0)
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

    # KPI values (empirical Win Rate first; projected Elo + est. field WR cleanly paired)
    total_wins = sum(float(st.get("wins", 0.0)) for st in per_opp.values()) if per_opp else sum(float(g.get("y", 0.0)) for g in games)
    raw_wr = (100.0 * total_wins / total_games) if total_games > 0 else 0.0
    kpi_wr_main = f"{raw_wr:.1f}%"
    n_opps = len(per_opp)
    kpi_wr_sub = f"{_fmt_wl(total_wins, total_games)} · {n_opps} bot{'s' if n_opps != 1 else ''}" if total_games > 0 else ""

    if elo_val is not None:
        kpi_elo_main = f"~{float(elo_val):.0f}"
        sub_parts: list[str] = []
        if elo_ci is not None:
            sub_parts.append(f"{float(elo_ci[0]):.0f}–{float(elo_ci[1]):.0f}")
        if meta_wr is not None:
            sub_parts.append(f"{100.0 * float(meta_wr):.1f}% field WR")
        kpi_elo_sub = " · ".join(sub_parts)
    else:
        kpi_elo_main = "N/A"
        kpi_elo_sub = "Uncalibrated"

    kpi_lat_main = (
        f"{float(p50_all):.2f} <span class='kpi-unit'>ms</span>" if (p50_all is not None and float(p50_all) < 1.0)
        else (f"{float(p50_all):.1f} <span class='kpi-unit'>ms</span>" if p50_all is not None else "—")
    )
    hw_lbl = _hardware_label(summary, out)
    lat_sub_parts: list[str] = []
    if p95_all is not None:
        lat_sub_parts.append(f"p95 {_fmt_ms(p95_all)}")
    if hw_lbl:
        lat_sub_parts.append(hw_lbl.replace("GPU: ", "").replace("CPU: ", ""))
    kpi_lat_sub = " · ".join(lat_sub_parts)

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
    kpi_health_sub = f"{hangs} hang · {illegal} ill · {errors} err · {faults} flt"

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
        rmeta = ref_elos.get(oid) or {}
        clean_oid, is_loc_opp = _clean_opp_display(oid, rmeta)
        relo = rmeta.get("elo")
        relo_s = f"{'~' if is_loc_opp else ''}{float(relo):.0f}" if relo is not None else "—"
        loc_badge = ' <span class="tag-local">LOCAL</span>' if is_loc_opp else ""
        locked_d = rmeta.get("locked_deck")
        spec_badge = f' <span class="tag-spec">{_esc(locked_d)}</span>' if locked_d else ""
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
        bar_col = "#4f83cc" if wr >= 52.0 else ("#8492a6" if wr >= 48.0 else "#d46a76")
        tr_cls = ' class="row-local"' if is_loc_opp else ""
        opp_rows_html.append(f"""
        <tr{tr_cls}>
          <td class="mono opp-name" title="{_esc(clean_oid)}">{_esc(clean_oid).replace("-", "-<wbr>").replace("_", "_<wbr>")}{loc_badge}{spec_badge}</td>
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

    # Diagnostics Panel 2: Duration (gated on >= 15 wins AND >= 15 losses so small runs avoid 2-4 game/bin noise)
    d_win = [float(g["duration_s"]) for g in games if "duration_s" in g and float(g.get("y", 0.0)) > 0.5]
    d_loss = [float(g["duration_s"]) for g in games if "duration_s" in g and float(g.get("y", 0.0)) <= 0.5]
    dur_svg = _render_duration_svg(d_win, d_loss) if ((total_games or len(games)) >= 100 and len(d_win) >= 15 and len(d_loss) >= 15) else ""
    dur_card_html = (
        f"""<section class="card">
        <div class="card-head">
          <div>
            <h2>Game Duration — Wins vs. Losses</h2>
          </div>
        </div>
        {dur_svg}
      </section>"""
        if dur_svg
        else ""
    )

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

    # Deck x Opponent Heatmap Table (sorted by Meta Share desc when weights exist, else by games/WR)
    deck_weights_raw = summary.get("deck_weights") or {}
    deck_weights: dict[str, float] = {str(k): float(v) for k, v in deck_weights_raw.items() if v is not None}
    dw_tot = sum(deck_weights.values())
    if dw_tot > 0:
        deck_weights = {k: v / dw_tot for k, v in deck_weights.items()}

    per_deck_fit = summary.get("per_deck") or {}
    hm_html = ""
    if matrix:
        hm_opps = sorted(
            {o for row in matrix.values() for o in row},
            key=lambda o: float((ref_elos.get(o) or {}).get("elo") or 0.0),
            reverse=True,
        )
        deck_stats: list[tuple[str, float, float, int, float]] = []
        for d, row in matrix.items():
            ws = sum(float(cell.get("wins", 0.0)) for cell in row.values())
            gs = sum(int(cell.get("games", 0)) for cell in row.values())
            mw = deck_weights.get(d, -1.0)
            deck_stats.append((d, (ws / gs) if gs > 0 else -1.0, ws, gs, mw))
        if deck_weights:
            deck_stats.sort(key=lambda t: (-t[4], -t[3], -t[1], t[0]))
        else:
            deck_stats.sort(key=lambda t: (-t[3], -t[1], t[0]))

        # Gate deck heatmap on >= 2 decks having >= 10 games (skips noisy 2g/cell quick runs)
        if sum(1 for _, _, _, gs, _ in deck_stats if gs >= 10) >= 2:
            is_gen = summary.get("mode", "generalist") == "generalist"
            hm_title = "Your Deck vs. Opponent Bot" if is_gen else "Opponent Deck vs. Opponent Bot"
            meta_dt_lbl = _snap_meta_date_label(snap_id)
            has_meta_col = bool(deck_weights)
            # Only show per-deck Est. Elo column when at least one deck reaches >= 25 games (matches site cutoff)
            has_deck_elo_col = is_gen and any(
                gs >= 25 and (per_deck_fit.get(d) or {}).get("elo") is not None
                for d, _, _, gs, _ in deck_stats
            )
            row_hdr_lbl = "Your Deck" if is_gen else "Opponent Deck"
            meta_hdr_html = f"{_esc(meta_dt_lbl)}<br>Meta % ↓" if meta_dt_lbl else "Meta % ↓"
            elo_pct_w = 13.0 if has_deck_elo_col else 0.0
            if has_meta_col:
                deck_pct = 16.0
                meta_pct_w = 8.0
                ov_pct_w = 12.0
                opp_pct_w = (100.0 - deck_pct - meta_pct_w - ov_pct_w - elo_pct_w) / max(len(hm_opps), 1)
                colgroup = (
                    f'<colgroup><col style="width:{deck_pct:.1f}%"><col style="width:{meta_pct_w:.1f}%">'
                    + "".join(f'<col style="width:{opp_pct_w:.2f}%">' for _ in hm_opps)
                    + f'<col style="width:{ov_pct_w:.1f}%">'
                    + (f'<col style="width:{elo_pct_w:.1f}%">' if has_deck_elo_col else "")
                    + "</colgroup>"
                )
            else:
                deck_pct = 23.0
                ov_pct_w = 12.0
                opp_pct_w = (100.0 - deck_pct - ov_pct_w - elo_pct_w) / max(len(hm_opps), 1)
                colgroup = (
                    f'<colgroup><col style="width:{deck_pct:.1f}%">'
                    + "".join(f'<col style="width:{opp_pct_w:.2f}%">' for _ in hm_opps)
                    + f'<col style="width:{ov_pct_w:.1f}%">'
                    + (f'<col style="width:{elo_pct_w:.1f}%">' if has_deck_elo_col else "")
                    + "</colgroup>"
                )
            th_parts = []
            for o in hm_opps:
                clean_o, is_loc_o = _clean_opp_display(o, ref_elos.get(o))
                loc_b = '<br><span class="tag-local">LOCAL</span>' if is_loc_o else ""
                th_cls = "mono hm-opp-th hm-opp-local" if is_loc_o else "mono hm-opp-th"
                th_parts.append(
                    f'<th class="{th_cls}" title="{_esc(clean_o)}">'
                    f'{_esc(_short_lbl(clean_o, 20)).replace("-", "-<wbr>")}{loc_b}</th>'
                )
            ths = "".join(th_parts)
            hm_rows = []
            for d, wr, ws, gs, mw in deck_stats:
                tds = []
                for o in hm_opps:
                    cell = matrix.get(d, {}).get(o)
                    if cell and cell.get("games", 0) > 0:
                        cw = float(cell["wins"])
                        cg = int(cell["games"])
                        pct = 100.0 * cw / cg
                        bg, fg = _heat_style(pct, cg)
                        wt = "600"
                        c_wl = f"{int(round(cw))}–{max(0, cg - int(round(cw)))}"
                        tip = f"{d} vs {o}: {pct:.1f}% ({_fmt_wl(cw, cg)})"
                        tds.append(
                            f'<td class="hm-cell mono" style="background:{bg};color:{fg};font-weight:{wt}" '
                            f'title="{_esc(tip)}">{pct:.0f}%<span class="hm-n">{c_wl}</span></td>'
                        )
                    else:
                        tds.append('<td class="hm-cell hm-empty mono">—</td>')
                if gs > 0:
                    ov_pct = 100.0 * wr
                    bg, fg = _heat_style(ov_pct, gs)
                    ov_wl = f"{int(round(ws))}–{max(0, gs - int(round(ws)))}"
                    ov_td = f'<td class="hm-cell hm-overall mono" style="background:{bg};color:{fg}"><strong>{ov_pct:.0f}%</strong><span class="hm-n">{ov_wl}</span></td>'
                else:
                    ov_td = '<td class="hm-cell hm-overall hm-empty mono">—</td>'
                elo_td = ""
                if has_deck_elo_col:
                    pdi = per_deck_fit.get(d) or {}
                    if gs >= 25 and pdi.get("elo") is not None:
                        de = float(pdi["elo"])
                        dse = float(pdi["elo_se"]) * 1.96 if pdi.get("elo_se") is not None else None
                        dci_s = f'<span class="hm-n">±{dse:.0f}</span>' if dse is not None else ""
                        elo_td = f'<td class="hm-cell hm-overall mono"><strong>~{de:.0f}</strong>{dci_s}</td>'
                    else:
                        elo_td = '<td class="hm-cell hm-overall hm-empty mono">—</td>'
                meta_td = (
                    f'<td class="hm-meta mono">{100.0 * mw:.1f}%</td>' if (has_meta_col and mw >= 0.0)
                    else ('<td class="hm-meta mono">—</td>' if has_meta_col else "")
                )
                hm_rows.append(f'<tr><td class="hm-deck mono">{_esc(d)}</td>{meta_td}{"".join(tds)}{ov_td}{elo_td}</tr>')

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
                    bg, fg = _heat_style(opct, og)
                    owl = f"{int(round(ow))}–{max(0, og - int(round(ow)))}"
                    foot_tds.append(f'<td class="hm-cell hm-foot-cell mono" style="background:{bg};color:{fg}"><strong>{opct:.0f}%</strong><span class="hm-n hm-n-blk">{owl}</span></td>')
                else:
                    foot_tds.append('<td class="hm-cell hm-foot-cell hm-empty mono">—</td>')
            if grand_g > 0:
                gpct = 100.0 * grand_w / grand_g
                bg, fg = _heat_style(gpct, grand_g)
                gwl = f"{int(round(grand_w))}–{max(0, grand_g - int(round(grand_w)))}"
                grand_td = f'<td class="hm-cell hm-overall hm-foot-cell mono" style="background:{bg};color:{fg}"><strong>{gpct:.0f}%</strong><span class="hm-n hm-n-blk">{gwl}</span></td>'
            else:
                grand_td = '<td class="hm-cell hm-overall hm-foot-cell hm-empty mono">—</td>'
            foot_elo_td = ""
            if has_deck_elo_col:
                foot_elo_td = (
                    f'<td class="hm-cell hm-overall hm-foot-cell mono"><strong>~{float(elo_val):.0f}</strong></td>'
                    if elo_val is not None
                    else '<td class="hm-cell hm-overall hm-foot-cell hm-empty mono">—</td>'
                )
            foot_colspan = ' colspan="2"' if has_meta_col else ""
            hm_foot = f'<tfoot><tr><td{foot_colspan} class="hm-deck hm-foot-label">All Decks (Total)</td>{"".join(foot_tds)}{grand_td}{foot_elo_td}</tr></tfoot>'

            meta_th = f'<th rowspan="2" class="hm-meta-th">{meta_hdr_html}</th>' if has_meta_col else ""
            elo_th = '<th rowspan="2" class="hm-overall-th">Est. Elo<br><span style="font-weight:500;font-size:9px">n ≥ 25</span></th>' if has_deck_elo_col else ""
            hm_html = f"""
            <section class="card card-hm">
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
                      {meta_th}
                      <th colspan="{len(hm_opps)}" class="hm-super">Opponent Bot →</th>
                      <th rowspan="2" class="hm-overall-th">Overall (W–L)</th>
                      {elo_th}
                    </tr>
                    <tr>{ths}</tr>
                  </thead>
                  <tbody>{"".join(hm_rows)}</tbody>
                  {hm_foot}
                </table>
              </div>
            </section>"""

    # Bot x Bot Head-to-Head Win Rate % Matrix (local candidate rows + snapshot posterior ref estimates)
    ref_h2h_pct = summary.get("ref_h2h_pct") or {}
    single_h2h_html = ""
    if per_opp and ref_h2h_pct:
        local_h2h_s: dict[str, dict[str, dict[str, Any]]] = {}
        for oid, st in per_opp.items():
            g_n = int(st.get("games") or 0)
            w_n = float(st.get("wins") or 0.0)
            if g_n > 0:
                local_h2h_s.setdefault("__cand__", {})[oid] = {"wins": w_n, "games": g_n}
                local_h2h_s.setdefault(oid, {})["__cand__"] = {"wins": max(0.0, g_n - w_n), "games": g_n}
        h2h_bots: list[tuple[str, str, float | None, bool, bool]] = [
            ("__cand__", bot_name, float(elo_val) if elo_val is not None else None, False, True),
        ]
        for oid in ordered_opps:
            rmeta = ref_elos.get(oid) or {}
            clean_o, is_loc_o = _clean_opp_display(oid, rmeta)
            relo_v = float(rmeta["elo"]) if rmeta.get("elo") is not None else None
            h2h_bots.append((oid, clean_o, relo_v, is_loc_o, False))
        h2h_bots.sort(key=lambda t: (t[2] is not None, float(t[2] or 0.0)), reverse=True)
        single_h2h_html = _render_bot_h2h_matrix_card(
            h2h_bots,
            local_h2h_s,
            ref_h2h_pct,
            section_cls="card",
            title="Head-to-Head Win Rate",
        )

    # Page 1 Game Duration + inline Game Phase breakdown (Reg / OT / TB) + Page 2 Telemetry + Page 3 Opponent Deck Matchups
    phase_inline_html = ""
    beh_card_html = ""
    mu_card_html = ""
    play_style_html = ""
    if games:
        # Objective, model-invariant Elo-based expected win rate against each opponent:
        #   p_exp(opp) = 1 / (1 + 10 ** ((elo_opp - elo_you) / 400))
        # Every game counts with zero manual exclusions — works identically for 1-deck specialists
        # and 20-deck generalists. Falls back to per-opponent empirical WR only if Elos are absent.
        opp_base_stats: dict[str, dict[str, float]] = {}
        for g in games:
            oid_g = str(g.get("opp_id") or "")
            if not oid_g:
                continue
            bs = opp_base_stats.setdefault(oid_g, {"w": 0.0, "g": 0.0})
            bs["g"] += 1.0
            bs["w"] += float(g.get("y", 0.0))

        opp_expected_wr: dict[str, float] = {}
        used_elo_expected = False
        for oid_g, st in opp_base_stats.items():
            o_elo = (ref_elos.get(oid_g) or {}).get("elo")
            if elo_val is not None and o_elo is not None:
                opp_expected_wr[oid_g] = 1.0 / (1.0 + 10.0 ** ((float(o_elo) - float(elo_val)) / 400.0))
                used_elo_expected = True
            elif st["g"] > 0:
                opp_expected_wr[oid_g] = st["w"] / st["g"]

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
            oid_g = str(g.get("opp_id") or "")
            y_val = float(g.get("y", 0.0))
            if odk:
                st_o = opp_deck_agg.setdefault(odk, {"w": 0.0, "g": 0, "exp": 0.0, "diff": 0.0})
                st_o["g"] += 1
                st_o["w"] += y_val
                exp_y = opp_expected_wr.get(oid_g, (total_wins / total_games) if total_games > 0 else 0.5)
                st_o["exp"] += exp_y
                st_o["diff"] += (y_val - exp_y)
            if "duration_s" in g:
                ds = float(g["duration_s"])
                tot_dur_s += ds
                # crforge includes an 80-tick (4.0s) pre-battle countdown, so regulation ends at 184.05s (tick 3681)
                ph = "Regulation (≤3:00)" if ds <= 185.0 else ("Overtime (3:00–5:00)" if ds < 300.0 else "Tiebreaker (5:00)")
                phase_agg[ph]["g"] += 1
                phase_agg[ph]["w"] += y_val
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

        # Page 1 inline Game Phase table inside Game Duration card:
        # cleanly separates Share of Games (bar sums to 100%) from Win Rate in that phase.
        tot_phase_g = sum(int(st_p["g"]) for st_p in phase_agg.values())
        phase_rows_html = []
        for lbl, st_p in phase_agg.items():
            pg = int(st_p["g"])
            if pg > 0:
                share_pct = 100.0 * pg / max(tot_phase_g, 1)
                wr_pct = 100.0 * st_p["w"] / pg
                wr_cls = "phase-wr-pos" if wr_pct >= 52.0 else ("phase-wr-neg" if wr_pct <= 48.0 else "phase-wr-neu")
                phase_rows_html.append(
                    f'<div class="phase-row">'
                    f'<span class="phase-lbl">{lbl}</span>'
                    f'<div class="phase-share-cell">'
                    f'<div class="phase-track"><div class="phase-fill" style="width:{share_pct:.1f}%"></div></div>'
                    f'<span class="phase-share-txt mono"><strong>{share_pct:.0f}%</strong> <span class="phase-n">({pg})</span></span>'
                    f'</div>'
                    f'<span class="phase-wr mono"><span class="phase-wr-pill {wr_cls}">{wr_pct:.0f}%</span> <span class="phase-n">{_fmt_wl(st_p["w"], pg)}</span></span>'
                    f'</div>'
                )
        if phase_rows_html:
            phase_hdr = (
                '<div class="phase-row phase-hdr">'
                '<span>Phase</span><span>% of Games</span><span style="text-align:right">Win Rate</span>'
                '</div>'
            )
            phase_inline_html = f'<div class="phase-inline">{phase_hdr}{"".join(phase_rows_html)}</div>'

        # Unified Page 2 Runtime & Gameplay Diagnostics — dynamic plain-English sentences adapting to actual results
        diag_sentences: list[str] = []
        hw_clean = hw_lbl.replace("GPU: ", "").replace("CPU: ", "") if hw_lbl else ""
        if p50_all is not None:
            hw_prefix = f'On <strong>{_esc(hw_clean)}</strong>, the' if hw_clean else "The"
            s_lat = (
                f'<strong>Decision speed:</strong> {hw_prefix} bot made decisions in a median of '
                f'<strong class="mono">{_fmt_ms(p50_all)}</strong> per 250 ms game tick '
                f'(<strong>95%</strong> of ticks finished within <strong class="mono">{_fmt_ms(p95_all)}</strong>; '
                f'slowest single tick was <strong class="mono">{_fmt_ms(max_all)}</strong>).'
            )
            if p50_nw is not None:
                s_lat += (
                    f' On ticks where it actually played a card or used an ability (instead of waiting), '
                    f'median time was <strong class="mono">{_fmt_ms(p50_nw)}</strong> '
                    f'(<strong>95%</strong> within <strong class="mono">{_fmt_ms(p95_nw)}</strong>, '
                    f'slowest <strong class="mono">{_fmt_ms(max_nw)}</strong>).'
                )
            cutoff_max = max(float(max_all or 0.0), float(max_nw or 0.0))
            if hangs > 0 or cutoff_max >= 3000.0:
                s_lat += (
                    f' Exceeded the <strong class="mono">3,000 ms</strong> timeout limit '
                    f'(<strong class="mono">{hangs}</strong> hang{"s" if hangs != 1 else ""} — any single tick slower than 3 seconds counts as a hang).'
                )
            elif float(p50_all) > 250.0:
                s_lat += (
                    ' Median latency exceeded real-time (<strong class="mono">250 ms</strong> per tick), '
                    'though every tick stayed below the <strong class="mono">3,000 ms</strong> hang timeout.'
                )
            elif cutoff_max >= 2500.0:
                s_lat += (
                    ' Worst-case ticks approached the <strong class="mono">3,000 ms</strong> timeout limit '
                    '(any single tick slower than 3 seconds counts as a hang).'
                )
            else:
                s_lat += (
                    ' Every tick stayed well under the <strong class="mono">3,000 ms</strong> timeout limit '
                    '(any single tick slower than 3 seconds counts as a hang).'
                )
            diag_sentences.append(s_lat)

        dec_frag = f'Completed <strong class="mono">{decisions_tot:,}</strong> decisions' if decisions_tot > 0 else "Finished the run"
        if clean_ok:
            diag_sentences.append(
                f'<strong>Runtime health:</strong> {dec_frag} with <strong>0 hangs</strong>, '
                f'<strong>0 illegal moves</strong>, <strong>0 errors</strong>, and <strong>0 engine faults</strong>.'
            )
        else:
            diag_sentences.append(
                f'<strong>Runtime health:</strong> {dec_frag} with '
                f'<strong class="mono">{hangs}</strong> hangs (&gt;3 s), '
                f'<strong class="mono">{illegal}</strong> illegal moves, '
                f'<strong class="mono">{errors}</strong> errors, and '
                f'<strong class="mono">{faults}</strong> engine faults.'
            )

        if s0_wr is not None and s1_wr is not None:
            gap_pp = abs(s0_wr - s1_wr)
            n0, n1 = len(s0_g), len(s1_g)
            p_pool = (sum(float(g["y"]) for g in s0_g) + sum(float(g["y"]) for g in s1_g)) / max(n0 + n1, 1)
            se_seat = math.sqrt(max(p_pool * (1.0 - p_pool) * (1.0 / max(n0, 1) + 1.0 / max(n1, 1)), 1e-12))
            z_seat = abs((s0_wr - s1_wr) / 100.0) / se_seat
            cp_s0 = f', <strong class="mono">{s0_cp:.1f}</strong> plays/game' if s0_cp is not None else ""
            cp_s1 = f', <strong class="mono">{s1_cp:.1f}</strong> plays/game' if s1_cp is not None else ""
            if gap_pp >= 10.0 and z_seat >= 2.0:
                verdict = f'a statistically significant <strong class="mono">{gap_pp:.1f} pp</strong> gap between sides — check for a top/bottom coordinate-flip bug.'
            elif gap_pp < 5.0:
                verdict = "balanced across both sides with no sign of a flipped-coordinate bug."
            else:
                verdict = f'a <strong class="mono">{gap_pp:.1f} pp</strong> gap, within normal sampling variance at this sample size (no corroborated seat bias).'
            diag_sentences.append(
                f'<strong>Seat symmetry:</strong> The model won <strong class="mono">{s0_wr:.1f}%</strong> of games on the '
                f'bottom/blue side (Seat 0, {len(s0_g)} games{cp_s0}) and <strong class="mono">{s1_wr:.1f}%</strong> on the '
                f'top/red side (Seat 1, {len(s1_g)} games{cp_s1}) — {verdict}'
            )

        tempo_bits: list[str] = []
        if avg_plays is not None and has_cp and tot_dur_s > 0:
            tempo_bits.append(
                f'Played an average of <strong class="mono">{avg_plays:.1f}</strong> cards per game '
                f'(<strong class="mono">{tot_cp / (tot_dur_s / 60.0):.1f}</strong> cards/min)'
            )
        elif avg_plays is not None:
            tempo_bits.append(f'Played an average of <strong class="mono">{avg_plays:.1f}</strong> cards per game')
        if fp_vals:
            if tempo_bits:
                tempo_bits[-1] += f', playing its first card at <strong class="mono">{float(np.mean(fp_vals)):.1f} s</strong> on average.'
            else:
                tempo_bits.append(f'Played its first card at <strong class="mono">{float(np.mean(fp_vals)):.1f} s</strong> on average.')
        elif tempo_bits:
            tempo_bits[-1] += "."
        if aw > 0:
            n_g_eff = total_games or len(games)
            if ap == 0:
                tempo_bits.append(
                    'Never pressed a Hero or Champion ability (0 times across games where an ability became ready '
                    '— check that your adapter maps ability actions).'
                )
            else:
                per_g_ab = f' (~<strong class="mono">{ap / n_g_eff:.1f}</strong> / game)' if n_g_eff > 0 else ""
                tempo_bits.append(
                    f'Pressed a Hero or Champion ability <strong class="mono">{ap:,}</strong> times{per_g_ab}.'
                )
        if tempo_bits:
            diag_sentences.append(f'<strong>Tempo &amp; abilities:</strong> {" ".join(tempo_bits)}')

        eff_bits: list[str] = []
        leak_pct = (100.0 * tot_cw / tot_dec_g) if tot_dec_g > 0 else None
        eleak_vals = [float(g["elixir_leaked"]) for g in games if g.get("elixir_leaked") is not None]
        if eleak_vals:
            eleak_pg: float | None = float(np.mean(eleak_vals))
        elif tot_dec_g > 0 and (total_games or len(games)) > 0:
            eleak_pg = (tot_cw / max(total_games or len(games), 1)) * (0.25 / 2.8)
        else:
            eleak_pg = None
        stalled_to_end = diag.get("stalled_to_end")
        n_g_eff_st = total_games or len(games)
        if stalled_cnt == 0:
            stall_phrase = f'never froze at full 10 elixir for &ge;10 s (<strong class="mono">0 / {n_g_eff_st}</strong> games).'
        elif stalled_to_end is not None and int(stalled_to_end) == 0:
            stall_phrase = (
                f'paused at full 10 elixir for &ge;10 s in <strong class="mono">{stalled_cnt} / {n_g_eff_st}</strong> games '
                f'(all resumed playing cleanly).'
            )
        else:
            stall_phrase = (
                f'froze at full 10 elixir for &ge;10 s in <strong class="mono">{stalled_cnt} / {n_g_eff_st}</strong> games '
                f'(check whether the bot gets stuck outputting WAIT when legal plays exist).'
            )
        if eleak_pg is not None and leak_pct is not None and has_stalled:
            leak_warn = " (elevated elixir waste)" if leak_pct >= 5.0 else ""
            eff_bits.append(
                f'Leaked <strong class="mono">{eleak_pg:.2f}</strong> elixir/game on average '
                f'(<strong class="mono">{leak_pct:.1f}%</strong> of all game ticks waiting at full 10 elixir after first play){leak_warn}; '
                f'{stall_phrase}'
            )
        elif leak_pct is not None and has_stalled:
            leak_warn = " (elevated elixir waste)" if leak_pct >= 5.0 else ""
            eff_bits.append(
                f'Spent <strong class="mono">{leak_pct:.1f}%</strong> of all game ticks waiting at full 10 elixir '
                f'(after first play){leak_warn}; {stall_phrase}'
            )
        elif leak_pct is not None:
            leak_warn = " (elevated elixir waste)" if leak_pct >= 5.0 else ""
            eff_bits.append(
                f'Spent <strong class="mono">{leak_pct:.1f}%</strong> of all game ticks waiting at full 10 elixir '
                f'(after first play){leak_warn}.'
            )
        elif has_stalled:
            eff_bits.append(stall_phrase[0].upper() + stall_phrase[1:])
        if has_rref:
            denom_dec = decisions_tot or tot_dec_g
            rref_rate_pct = (100.0 * tot_rref / denom_dec) if denom_dec > 0 else 0.0
            rref_pct = f' (<strong class="mono">{rref_rate_pct:.2f}%</strong> of decisions)' if denom_dec > 0 else ""
            rrc = diag.get("run_refusal_counts") or {}
            reason_explain_map = {
                "over": "match ended during the 1-second play delay",
                "king_dead": "a King Tower fell during the 1-second play delay",
                "not_placed": "target tile became blocked/invalid during the 1-second play delay",
                "placement_blocked": "target tile became occupied/invalid during the 1-second play delay",
                "not_enough_elixir": "elixir dropped below card cost before the queued play resolved",
                "insufficient_elixir": "elixir dropped before the queued play resolved",
                "not_in_hand": "card was no longer in hand when the queued play resolved",
                "card_not_in_hand": "card cycled out of hand before the queued play resolved",
                "start_cooldown": "opening play-lock cooldown was still active when the play resolved",
            }
            reason_list_html = ""
            if tot_rref > 0 and isinstance(rrc, dict) and rrc:
                sorted_rrc = sorted(rrc.items(), key=lambda kv: (-int(kv[1]), str(kv[0])))
                li_r: list[str] = []
                for rk, rv in sorted_rrc:
                    expl = reason_explain_map.get(str(rk).lower())
                    if expl:
                        li_r.append(f'<li><strong class="mono">{_esc(rk)}</strong> ({int(rv):,}) — {expl}</li>')
                    else:
                        li_r.append(f'<li><strong class="mono">{_esc(rk)}</strong> ({int(rv):,})</li>')
                reason_list_html = f'<ul class="diag-sub-list">{"".join(li_r)}</ul>'
            if tot_rref == 0:
                eff_bits.append('Had <strong>0</strong> delayed execution refusals.')
            elif rref_rate_pct < 0.2:
                if reason_list_html:
                    eff_bits.append(
                        f'Had <strong class="mono">{tot_rref:,}</strong> delayed execution refusals{rref_pct}, '
                        f'for the following reasons:{reason_list_html}'
                    )
                else:
                    eff_bits.append(f'Had <strong class="mono">{tot_rref:,}</strong> delayed execution refusals{rref_pct}.')
            else:
                if reason_list_html:
                    eff_bits.append(
                        f'Had <strong class="mono">{tot_rref:,}</strong> delayed execution refusals{rref_pct} '
                        f'(elevated rate may hurt win rate — check for stale masks or overlapping queued plays), '
                        f'for the following reasons:{reason_list_html}'
                    )
                else:
                    eff_bits.append(
                        f'Had <strong class="mono">{tot_rref:,}</strong> delayed execution refusals{rref_pct} '
                        f'(elevated rate may hurt win rate — check for stale masks or overlapping queued plays).'
                    )
        if eff_bits:
            diag_sentences.append(f'<strong>Elixir &amp; execution refusals:</strong> {" ".join(eff_bits)}')

        beh_card_html = ""
        if diag_sentences:
            li_html = "".join(f'<li>{s}</li>' for s in diag_sentences)
            beh_card_html = f"""
            <section class="card">
              <div class="card-head"><div><h2>Runtime &amp; Gameplay Diagnostics</h2></div></div>
              <ul class="diag-prose-list">{li_html}</ul>
            </section>"""

        # Website-matching Play Style card (high-signal aggregate behavioral metrics, shown when >= 10 games)
        ps = dict(summary.get("play_style") or {})
        if not ps and len(games) >= 10:
            dur_vals = [float(g["duration_s"]) for g in games if g.get("duration_s") is not None]
            if dur_vals:
                avg_ds = int(round(float(np.mean(dur_vals))))
                ps["duration"] = f"{avg_ds // 60}:{avg_ds % 60:02d}"
                ps["duration_sec"] = avg_ds
                ps["ot_rate"] = int(round(100.0 * sum(1 for d in dur_vals if d > 180.0) / len(dur_vals)))
            win_g = [g for g in games if float(g.get("y", 0.0)) == 1.0 and g.get("cand_crowns") is not None]
            if win_g:
                ps["three_crown_pct"] = int(round(100.0 * sum(1 for g in win_g if int(g["cand_crowns"]) == 3) / len(win_g)))
            if fp_vals:
                ps["first_play_s"] = round(float(np.mean(fp_vals)), 1)
            if has_cp and tot_dur_s > 0:
                ps["cards_per_min"] = round(tot_cp / (tot_dur_s / 60.0), 1)
        if ps and (total_games or len(games)) >= 10:
            ps_cards: list[tuple[str, str, float, bool]] = []
            if ps.get("bridge_pct") is not None:
                v = float(ps["bridge_pct"])
                ps_cards.append(("Bridge & front-half plays", f"{int(round(v))}%", min(100.0, max(0.0, v)), False))
            if ps.get("three_crown_pct") is not None:
                v = float(ps["three_crown_pct"])
                ps_cards.append(("3-crown win rate", f"{int(round(v))}%", min(100.0, v * 3.0), False))
            if ps.get("duration") and ps.get("duration_sec") is not None:
                v = float(ps["duration_sec"])
                ps_cards.append(("Avg match duration", str(ps["duration"]), min(100.0, v / 3.0), False))
            if ps.get("ot_rate") is not None:
                v = float(ps["ot_rate"])
                ps_cards.append(("Overtime rate", f"{int(round(v))}%", min(100.0, max(0.0, v)), True))
            if ps.get("first_play_s") is not None:
                v = float(ps["first_play_s"])
                ps_cards.append(("Avg time to first card", f"{v:.1f}s", min(100.0, v / 20.0 * 100.0), True))
            if ps.get("cards_per_min") is not None:
                v = float(ps["cards_per_min"])
                ps_cards.append(("Cards played per minute", f"{v:.1f}", min(100.0, v / 12.0 * 100.0), True))
            if ps_cards:
                ps_items_html = "".join(
                    f'<div class="ps-card">'
                    f'<div class="ps-top"><span>{_esc(lbl)}</span><strong class="mono">{_esc(val_s)}</strong></div>'
                    f'<div class="ps-bar{" ps-alt" if is_alt else ""}"><i style="width:{pct:.1f}%"></i></div>'
                    f'</div>'
                    for lbl, val_s, pct, is_alt in ps_cards
                )
                play_style_html = f"""
                <section class="card">
                  <div class="card-head">
                    <div><h2>Play Style</h2></div>
                    <span class="chip mono">{total_games or len(games)} games</span>
                  </div>
                  <div class="ps-grid">{ps_items_html}</div>
                </section>"""

        # Page 3: Objective Elo-Adjusted Matchups vs. Opponent's Deck
        # Strictly gated on corroboration (n >= 15 games per opponent deck AND |z| >= 1.65 vs expected WR)
        # so small/medium runs (60g / 180g across 45 decks) never surface noisy 2-4 game coincidences.
        min_mu_g = 15
        prior_m = 8.0
        strong_mu: list[tuple[float, float, float, int, float, str]] = []
        weak_mu: list[tuple[float, float, float, int, float, str]] = []
        for dk, v in opp_deck_agg.items():
            gv = int(v["g"])
            if gv < min_mu_g:
                continue
            exp_wr = float(v["exp"]) / gv
            act_wr = float(v["w"]) / gv
            se_mu = math.sqrt(max(exp_wr * (1.0 - exp_wr) / gv, 1e-9))
            z_mu = (act_wr - exp_wr) / se_mu
            if abs(z_mu) < 1.65:
                continue
            shrunk_delta = float(v["diff"]) / (gv + prior_m)
            item = (shrunk_delta, exp_wr, act_wr, gv, float(v["w"]), dk)
            if z_mu > 0:
                strong_mu.append(item)
            else:
                weak_mu.append(item)
        if strong_mu or weak_mu:
            strong_mu.sort(key=lambda t: (-t[0], -t[3], t[5]))
            weak_mu.sort(key=lambda t: (t[0], -t[3], t[5]))
            best_mu = strong_mu[:5]
            worst_mu = weak_mu[:5]

            def _mu_tr(exp_wr: float, act_wr: float, g_v: int, w_v: float, dk: str) -> str:
                exp_p = int(round(100.0 * exp_wr))
                act_p = int(round(100.0 * act_wr))
                d_p = act_p - exp_p
                d_cls = "mu-pos" if d_p > 0 else ("mu-neg" if d_p < 0 else "mu-neu")
                d_s = f"{d_p:+d}%" if d_p != 0 else "0%"
                wl_s = f"{int(round(w_v))}–{max(0, g_v - int(round(w_v)))}"
                return (
                    f'<tr>'
                    f'<td class="mu-td-deck mono">{_esc(dk)}</td>'
                    f'<td class="mu-td-num mono">{exp_p}%</td>'
                    f'<td class="mu-td-num mono"><strong>{act_p}%</strong> <span class="mu-wl">({wl_s})</span></td>'
                    f'<td class="mu-td-num mono"><strong class="mu-delta {d_cls}">{d_s}</strong></td>'
                    f'</tr>'
                )

            def _mu_table(rows_slice) -> str:
                if not rows_slice:
                    return '<div class="empty-note">None corroborated at this sample size</div>'
                body = "".join(_mu_tr(ew, aw_v, g_v, w_v, dk) for _, ew, aw_v, g_v, w_v, dk in rows_slice)
                return (
                    '<table class="mu-table"><thead><tr>'
                    '<th>Opponent Deck</th><th class="num">Expected</th>'
                    '<th class="num">Actual (W–L)</th><th class="num">Delta</th>'
                    f'</tr></thead><tbody>{body}</tbody></table>'
                )

            adj_chip = '<span class="chip">Elo-adjusted · n≥15</span>' if used_elo_expected else '<span class="chip">Opponent-adjusted · n≥15</span>'
            exp_note = (
                '<div class="crown-explain">'
                'Only opponent decks with <strong>n ≥ 15 games</strong> and a statistically corroborated deviation '
                '(|z| ≥ 1.65) from expected win rate are shown.'
                '</div>'
            )
            mu_card_html = f"""
            <section class="card">
              <div class="card-head">
                <div><h2>Matchups vs. Opponent's Deck</h2></div>
                {adj_chip}
              </div>
              <div class="mu-split">
                <div class="mu-col good"><h3>Strongest Against</h3>{_mu_table(best_mu)}</div>
                <div class="mu-col bad"><h3>Weakest Against</h3>{_mu_table(worst_mu)}</div>
              </div>
              {exp_note}
            </section>"""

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
    --green: #2e8b6a;
    --green-soft: #e6f6ef;
    --red: #b84b58;
    --red-soft: #fbecee;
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
    background: linear-gradient(135deg, #16245c 0%, #1d3c94 65%, #2855c9 100%);
    color: #ffffff;
    padding: 18px 26px;
  }}
  .brand-logo {{ width: 24px; height: 24px; border-radius: 6px; flex-shrink: 0; display: block; }}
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
  .brand-title {{ font-size: 13px; font-weight: 700; letter-spacing: 0.08em; text-transform: uppercase; color: #c9d8ff; }}
  .badge-unofficial {{
    background: rgba(255, 255, 255, 0.16);
    color: #ffffff;
    border: 1px solid rgba(255, 255, 255, 0.28);
    font-size: 10.5px;
    font-weight: 700;
    letter-spacing: 0.05em;
    padding: 2px 8px;
    border-radius: 999px;
    text-transform: uppercase;
  }}
  .badge-lookahead {{
    background: rgba(56, 189, 248, 0.22);
    color: #e0f2fe;
    border: 1px solid rgba(125, 211, 252, 0.55);
    font-size: 10.5px;
    font-weight: 700;
    letter-spacing: 0.05em;
    padding: 2px 8px;
    border-radius: 999px;
    text-transform: uppercase;
  }}
  .hero h1 {{ font-size: 22px; font-weight: 800; color: #ffffff; letter-spacing: -0.02em; overflow-wrap: anywhere; word-break: break-word; }}
  .hero-meta {{ font-size: 12px; color: #d5e2ff; display: flex; gap: 14px; flex-wrap: wrap; margin-top: 4px; }}
  .hero-meta strong {{ color: #ffffff; }}
  .snap-pill {{ display: inline-block; font-size: 9.5px; font-weight: 700; letter-spacing: 0.03em; padding: 1px 6px; border-radius: 999px; margin-left: 4px; vertical-align: 1px; }}
  .snap-pill-stale {{ background: rgba(251, 191, 36, 0.22); color: #fde68a; border: 1px solid rgba(251, 191, 36, 0.5); }}
  .snap-pill-pinned {{ background: rgba(255, 255, 255, 0.14); color: #e2e8f0; border: 1px solid rgba(255, 255, 255, 0.28); }}
  .hero-mode-card {{
    background: rgba(255, 255, 255, 0.78);
    border: 1px solid #e7d192;
    border-radius: 10px;
    padding: 8px 14px;
    text-align: right;
    flex-shrink: 0;
  }}
  .hero-mode-k {{ font-size: 9.5px; font-weight: 700; letter-spacing: 0.06em; text-transform: uppercase; color: #92400e; }}
  .hero-mode-v {{ font-size: 14px; font-weight: 800; color: #16245c; line-height: 1.25; margin-top: 1px; }}
  .hero-mode-sub {{ font-size: 11px; color: #6b5324; }}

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
    display: flex;
    flex-direction: column;
    justify-content: space-between;
  }}
  .kpi-label {{ font-size: 11px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.06em; color: var(--muted); margin-bottom: 5px; white-space: nowrap; }}
  .kpi-val {{ font-size: 24px; font-weight: 800; color: var(--text); letter-spacing: -0.02em; line-height: 1.15; }}
  .kpi-mode-val {{ font-size: 22px; font-weight: 800; color: var(--text); letter-spacing: -0.02em; line-height: 1.15; }}
  .pill-ok-hdr {{ display: inline-block; background: rgba(167, 243, 208, 0.18); color: #a7f3d0; border: 1px solid rgba(167, 243, 208, 0.42); font-size: 10.5px; font-weight: 700; padding: 2px 8px; border-radius: 999px; letter-spacing: 0.05em; text-transform: uppercase; }}
  .pill-warn-hdr {{ display: inline-block; background: rgba(254, 202, 202, 0.22); color: #fecaca; border: 1px solid rgba(254, 202, 202, 0.45); font-size: 10.5px; font-weight: 700; padding: 2px 8px; border-radius: 999px; letter-spacing: 0.05em; text-transform: uppercase; }}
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
  .delta-pos {{ background: rgba(79, 131, 204, 0.14); color: #2c5694; padding: 2px 7px; border-radius: 6px; font-weight: 700; font-size: 11.5px; }}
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

  /* Heatmap Table — clean editorial hairline grid with crisp outer frame */
  table.hm-table {{ width: 100%; table-layout: fixed; border-collapse: separate; border-spacing: 0; font-size: 11.5px; border: 1px solid #d5dbe6; border-radius: 6px; overflow: hidden; }}
  table.hm-table th {{ font-size: 10.5px; font-weight: 700; color: var(--text-2); padding: 7px 6px; text-align: center; vertical-align: bottom; line-height: 1.25; border-bottom: 1px solid #d5dbe6; border-left: 1px solid #edf0f6; }}
  table.hm-table thead tr:first-child th:first-child {{ border-left: none; }}
  table.hm-table th.hm-opp-th {{ white-space: normal; overflow-wrap: break-word; font-size: 9.5px; background: var(--surface-2); }}
  table.hm-table th.hm-opp-local {{ background: #eef3fb; color: #16245c; box-shadow: inset 0 -2px 0 0 #243b7a; }}
  table.hm-table th.hm-meta-th {{ text-align: right; font-size: 9.5px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.04em; color: var(--muted); background: var(--surface-2); padding: 6px 10px 6px 6px; vertical-align: middle; border-bottom: 1px solid #d5dbe6; border-right: 1px solid #cbd5e1; line-height: 1.25; }}
  table.hm-table th.left {{ text-align: left; white-space: nowrap; }}
  table.hm-table th.hm-overall-th {{ border-left: 1.5px solid #cbd5e1; color: var(--navy); white-space: nowrap; background: var(--surface-2); }}
  td.hm-deck {{ font-weight: 600; color: var(--text); padding: 6px 10px 6px 8px; white-space: normal; overflow-wrap: anywhere; line-height: 1.25; border-bottom: 1px solid #e8ecf4; background: #ffffff; }}
  td.hm-meta {{ text-align: right; font-size: 10.5px; font-weight: 600; color: var(--muted); padding: 6px 10px 6px 6px; white-space: nowrap; border-bottom: 1px solid #e8ecf4; border-right: 1px solid #cbd5e1; background: #ffffff; }}
  td.hm-cell {{ text-align: center; padding: 6px 6px; white-space: nowrap; line-height: 1.25; border-bottom: 1px solid #e8ecf4; border-left: 1px solid #edf0f6; }}
  table.hm-table tbody:last-child tr:last-child td {{ border-bottom: none; }}
  td.hm-local-cell {{ font-weight: 700; box-shadow: inset 0 0 0 1px rgba(36, 59, 122, 0.42); }}
  td.hm-overall {{ border-left: 1.5px solid #cbd5e1; }}
  td.hm-foot-label {{ font-weight: 800; color: var(--navy); border-top: 1.5px solid var(--navy); border-bottom: none; padding-top: 8px; }}
  td.hm-foot-cell {{ border-top: 1.5px solid var(--navy); border-bottom: none; padding-top: 7px; padding-bottom: 7px; }}
  td.hm-empty {{ background: #ffffff; color: #cbd5e1; }}
  td.hm-tri-blank {{ background: #fafaf8; border-color: #f1f3f7; }}
  td.hm-self {{ background: #eef1f6; }}
  td.hm-snap {{ background: #f4f5f7; color: #7c8798; font-weight: 400; }}
  td.hm-snap-colored {{ font-weight: 500; }}
  .hm-wl-top {{ display: block; font-weight: 700; line-height: 1.2; }}
  .hm-pct-sub {{ display: block; font-size: 10px; opacity: 0.85; font-weight: 600; line-height: 1.2; }}
  th.hm-th-rot {{ height: 110px; vertical-align: bottom; padding: 6px 2px; }}
  .hm-rot-lbl {{ writing-mode: vertical-rl; transform: rotate(180deg); white-space: nowrap; margin: 0 auto; font-size: 10px; line-height: 1.2; }}
  td.hm-band {{ background-color: #f1f6ff; }}
  td.hm-self.hm-band {{ background: #e3edff; }}
  td.hm-empty.hm-band {{ background: #f1f6ff; color: #94a3b8; }}
  tr.hm-row-loc td.hm-deck {{ background: #eef3fb; color: #16245c; font-weight: 700; box-shadow: inset 3px 0 0 0 #243b7a; padding-left: 10px; }}
  ul.diag-prose-list {{ list-style: none; margin: 2px 0 0; padding: 0; display: flex; flex-direction: column; gap: 0; }}
  ul.diag-prose-list li {{
    font-size: 12px; line-height: 1.52; color: var(--text);
    padding: 8px 4px 8px 16px; border-bottom: 1px solid #eef0f4; position: relative;
  }}
  ul.diag-prose-list li::before {{
    content: ""; position: absolute; left: 2px; top: 14px;
    width: 6px; height: 6px; border-radius: 50%; background: #64748b; opacity: 0.72;
  }}
  ul.diag-prose-list li:last-child {{ border-bottom: none; padding-bottom: 2px; }}
  ul.diag-sub-list {{ list-style: disc; margin: 5px 0 2px 18px; padding: 0; display: flex; flex-direction: column; gap: 3px; }}
  ul.diag-sub-list li {{ font-size: 11.5px; line-height: 1.45; color: var(--text-2); padding: 0; border-bottom: none; position: static; }}
  ul.diag-sub-list li::before {{ content: none; display: none; }}
  .crown-explain {{
    margin-top: 10px; padding-top: 8px; border-top: 1px solid #efefe9;
    font-size: 11px; line-height: 1.48; color: var(--text-2);
  }}
  tr.row-local td {{ background: #eef3fb; }}
  tr.row-local td:first-child {{ border-left: 3px solid #243b7a; padding-left: 9px; color: #16245c; }}
  table.mu-table {{ width: 100%; border-collapse: collapse; font-size: 11px; }}
  table.mu-table th {{
    text-align: left; font-size: 9.5px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.04em;
    color: var(--muted); padding: 4px 6px; border-bottom: 1px solid var(--line);
  }}
  table.mu-table th.num, table.mu-table td.mu-td-num, table.mu-table td.mu-td-meta {{ text-align: right; white-space: nowrap; }}
  table.mu-table td {{ padding: 5px 6px; border-bottom: 1px solid #f1f3f7; color: var(--text); vertical-align: middle; }}
  table.mu-table tr:last-child td {{ border-bottom: none; }}
  td.mu-td-deck {{ font-weight: 600; color: var(--text); max-width: 145px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }}
  td.mu-td-meta {{ font-size: 10px; color: var(--muted); }}
  td.mu-td-num {{ font-size: 10.8px; color: var(--text-2); }}
  .mu-wl {{ font-size: 10px; color: var(--muted); font-weight: 400; }}
  .hm-n {{ font-size: 10px; opacity: 0.88; margin-left: 5px; white-space: nowrap; font-weight: 500; }}
  .hm-n-blk {{ display: block; margin-left: 0; margin-top: 1px; }}
  .hm-scale {{ display: flex; align-items: center; gap: 6px; font-size: 10.5px; color: var(--muted); font-family: var(--font-mono); flex-wrap: wrap; }}
  .hm-leg-item {{ display: inline-flex; align-items: center; gap: 4px; font-family: var(--font-body); font-size: 10.5px; color: var(--text-2); font-weight: 500; }}
  .hm-leg-sep {{ display: inline-block; width: 1px; height: 10px; background: var(--line); margin: 0 2px; }}
  .hm-sw {{ display: inline-block; width: 11px; height: 11px; border-radius: 3px; }}
  .hm-sw-new {{ background: linear-gradient(135deg, rgba(79,131,204,0.26) 50%, rgba(212,106,118,0.26) 50%); border: 1.5px solid rgba(36, 59, 122, 0.72); }}
  .hm-sw-snap {{ background: linear-gradient(135deg, rgba(79,131,204,0.22) 50%, rgba(212,106,118,0.22) 50%); border: 1px solid #cbd5e1; }}
  .hm-grad {{ display: inline-block; width: 64px; height: 8px; border-radius: 999px; background: linear-gradient(90deg, rgba(212,106,118,0.30), #ffffff 50%, rgba(79,131,204,0.30)); border: 1px solid var(--line); }}
  .nc-banner {{ background: #fff7ed; border: 1.5px solid #ea580c; border-left: 6px solid #c2410c; border-radius: 10px; padding: 12px 16px; color: #7c2d12; break-inside: avoid; page-break-inside: avoid; }}
  .nc-banner.nc-override {{ background: #fef2f2; border-color: #dc2626; border-left-color: #991b1b; color: #7f1d1d; }}
  .nc-title {{ font-size: 13px; font-weight: 800; margin-bottom: 4px; }}
  .nc-body {{ font-size: 11.8px; line-height: 1.45; }}
  .nc-body code {{ font-family: var(--font-mono); font-size: 11px; background: rgba(0, 0, 0, 0.06); padding: 1px 5px; border-radius: 4px; white-space: nowrap; }}
  .nc-meta {{ font-size: 11px; margin-top: 5px; opacity: 0.92; }}
  .ps-grid {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 10px; }}
  .ps-card {{ background: var(--surface-2); border: 1px solid var(--line); border-radius: 8px; padding: 9px 11px; }}
  .ps-top {{ display: flex; justify-content: space-between; align-items: baseline; gap: 6px; font-size: 11.5px; color: var(--text-2); }}
  .ps-top strong {{ font-size: 13.5px; color: var(--text); }}
  .ps-bar {{ height: 6px; background: #e8ecf4; border-radius: 999px; overflow: hidden; margin-top: 7px; }}
  .ps-bar i {{ display: block; height: 100%; border-radius: 999px; background: #2c5694; }}
  .ps-bar.ps-alt i {{ background: #64748b; }}
  .mu-delta {{ font-weight: 700; }}
  .mu-pos {{ color: #2c5694; }}
  .mu-neg {{ color: var(--red); }}
  .mu-neu {{ color: var(--muted); }}
  .empty-note {{ padding: 36px 12px; text-align: center; color: var(--muted); font-size: 12px; }}

  .kpi-primary {{
    border-color: #b7c8f8;
    background: linear-gradient(180deg, #f5f8ff 0%, #ffffff 100%);
  }}
  .kpi-ref .kpi-val {{ color: var(--text); font-weight: 800; }}
  .tag-ref {{
    display: inline-block; background: #eef1f6; color: #475569;
    font-size: 9.5px; font-weight: 700; letter-spacing: 0.05em;
    padding: 1px 6px; border-radius: 999px; margin-left: 5px; vertical-align: 1px;
  }}
  .tag-local {{
    display: inline-block; background: #e2ebfa; color: #16245c; border: 1px solid #b9ccef;
    font-size: 9px; font-weight: 700; letter-spacing: 0.04em;
    padding: 0 5px; border-radius: 999px; margin-left: 4px; vertical-align: 1px;
    font-family: var(--font-body);
  }}
  .hm-deck-in {{ display: flex; justify-content: space-between; align-items: baseline; gap: 6px; }}
  .hm-share {{ font-size: 9.5px; font-weight: 600; color: var(--muted); flex-shrink: 0; }}
  .hm-low-n {{ opacity: 0.68; }}
  .mu-share {{ font-size: 9.5px; font-weight: 600; color: var(--muted); background: #eef1f6; padding: 0 4px; border-radius: 4px; margin-left: 3px; }}
  .beh-rate {{ font-size: 11px; font-weight: 600; color: var(--muted); }}
  .beh-sub {{ font-size: 9.5px; color: var(--muted); margin-top: 2px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }}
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
  .crown-legend .win-dir {{ color: #2c5694; }}
  table.hm-table th.hm-super {{
    font-size: 10px; font-weight: 800; letter-spacing: 0.06em; text-transform: uppercase;
    color: var(--navy); background: var(--surface-2); padding: 6px 8px; border-bottom: 1px solid var(--line);
  }}
  table.hm-table th.hm-row-lbl {{
    text-align: left; font-size: 10px; font-weight: 800; letter-spacing: 0.06em;
    text-transform: uppercase; color: var(--navy); background: var(--surface-2);
    padding: 6px 8px; vertical-align: middle; border-bottom: 1px solid var(--line);
  }}
  .p2-grid {{ display: grid; grid-template-columns: 1.25fr 1fr; gap: 14px; }}
  .mu-split {{ display: grid; grid-template-columns: 1fr 1fr; gap: 10px; margin-top: 4px; }}
  .mu-col h3 {{ font-size: 11px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.05em; margin-bottom: 6px; }}
  .mu-col.good h3 {{ color: #2c5694; }}
  .mu-col.bad h3 {{ color: var(--red); }}
  .mu-row {{ display: flex; justify-content: space-between; align-items: center; gap: 6px; padding: 5px 8px; border-radius: 6px; background: var(--surface-2); margin-bottom: 4px; font-size: 10.8px; }}
  .mu-deck {{ font-weight: 600; color: var(--text); min-width: 0; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }}
  .mu-stat {{ font-size: 10.5px; color: var(--text-2); flex-shrink: 0; white-space: nowrap; }}
  .phase-inline {{ display: flex; flex-direction: column; gap: 11px; margin-top: 6px; }}
  .phase-list {{ display: flex; flex-direction: column; gap: 8px; margin-top: 4px; }}
  .phase-row {{ display: grid; grid-template-columns: 126px 1fr 108px; align-items: center; gap: 10px; font-size: 11px; }}
  .phase-hdr {{ font-size: 9.5px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.05em; color: var(--muted); padding-bottom: 3px; border-bottom: 1px solid #f1f3f7; margin-bottom: 1px; }}
  .phase-lbl {{ font-weight: 600; color: var(--text); white-space: nowrap; }}
  .phase-share-cell {{ display: flex; align-items: center; gap: 7px; min-width: 0; }}
  .phase-track {{ flex: 1; height: 7px; background: #eef1f6; border-radius: 999px; overflow: hidden; }}
  .phase-fill {{ height: 100%; border-radius: 999px; background: #64748b; }}
  .phase-share-txt {{ font-size: 10.5px; color: var(--text); white-space: nowrap; min-width: 54px; }}
  .phase-n {{ color: var(--muted); font-weight: 400; font-size: 10px; }}
  .phase-wr {{ text-align: right; white-space: nowrap; font-size: 10.5px; }}
  .phase-wr-pill {{ display: inline-block; padding: 1px 6px; border-radius: 999px; font-weight: 700; font-size: 10.5px; }}
  .phase-wr-pos {{ background: rgba(79, 131, 204, 0.14); color: #2c5694; }}
  .phase-wr-neg {{ background: rgba(212, 106, 118, 0.14); color: #9e3542; }}
  .phase-wr-neu {{ background: #eef1f6; color: #475569; }}
  .phase-val {{ text-align: right; color: var(--text-2); font-size: 10.5px; }}
  .beh-grid {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px; margin-top: 12px; padding-top: 10px; border-top: 1px solid #efefe9; }}
  .beh-grid-6 {{ display: grid; grid-template-columns: repeat(6, 1fr); gap: 8px; margin-top: 2px; }}
  .beh-box {{ background: var(--surface-2); border: 1px solid var(--line); border-radius: 8px; padding: 8px 10px; min-width: 0; }}
  .beh-k {{ font-size: 9.5px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.04em; color: var(--muted); }}
  .beh-v {{ font-size: 14px; font-weight: 800; color: var(--text); margin-top: 3px; white-space: nowrap; }}
  .nc-banner {{
    background: #fff7ed;
    border: 1.5px solid #ea580c;
    border-left: 6px solid #c2410c;
    border-radius: 10px;
    padding: 12px 16px;
    color: #7c2d12;
    break-inside: avoid;
    page-break-inside: avoid;
  }}
  .nc-banner.nc-override {{
    background: #fef2f2;
    border-color: #dc2626;
    border-left-color: #991b1b;
    color: #7f1d1d;
  }}
  .nc-title {{ font-size: 13px; font-weight: 800; letter-spacing: -0.01em; margin-bottom: 4px; }}
  .nc-body {{ font-size: 11.8px; line-height: 1.45; }}
  .nc-body code {{ font-family: var(--font-mono); font-size: 11px; background: rgba(0, 0, 0, 0.06); padding: 1px 5px; border-radius: 4px; white-space: nowrap; }}
  .nc-meta {{ font-size: 11px; margin-top: 5px; opacity: 0.92; }}
  .ps-grid {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 10px; }}
  .ps-card {{ background: var(--surface-2); border: 1px solid var(--line); border-radius: 8px; padding: 9px 11px; }}
  .ps-top {{ display: flex; justify-content: space-between; align-items: baseline; gap: 6px; font-size: 11.5px; color: var(--text-2); }}
  .ps-top strong {{ font-size: 13.5px; color: var(--text); }}
  .ps-bar {{ height: 6px; background: #e8ecf4; border-radius: 999px; overflow: hidden; margin-top: 7px; }}
  .ps-bar i {{ display: block; height: 100%; border-radius: 999px; background: #2c5694; }}
  .ps-bar.ps-alt i {{ background: #64748b; }}

  footer {{ max-width: 1080px; margin: 0 auto 24px; padding: 0 20px; font-size: 11px; color: var(--muted); display: flex; justify-content: space-between; flex-wrap: wrap; gap: 8px; }}

  @media print {{
    @page {{ size: letter; margin: 7mm; }}
    body {{ background: #ffffff; zoom: 0.88; }}
    .table-wrap {{ overflow: visible; }}
    .hero {{ border-radius: 10px; padding: 12px 18px; }}
    .hero h1 {{ font-size: 21px; }}
    .wrap {{ margin: 9px auto 0; padding: 0; gap: 10px; }}
    .card {{ box-shadow: none; break-inside: avoid; page-break-inside: avoid; padding: 12px 15px; }}
    .card.card-hm {{ break-inside: auto; page-break-inside: auto; }}
    .card.card-hm thead {{ display: table-header-group; }}
    .card.card-hm tfoot {{ display: table-row-group; }}
    .card.card-hm tr {{ break-inside: avoid; page-break-inside: avoid; }}
    .card-head {{ margin-bottom: 8px; }}
    .kpi {{ box-shadow: none; padding: 10px 13px; }}
    .kpi-val {{ font-size: 23px; }}
    table.score-table {{ margin-top: 6px; font-size: 12px; }}
    table.score-table td, table.score-table th {{ padding: 5.5px 10px; }}
    .section-divider {{ margin: 8px 0 4px; padding-top: 8px; }}
    .diag-grid {{ gap: 12px; }}
    table.hm-table {{ font-size: 11.5px; }}
    table.hm-table th {{ padding: 7px 6px; font-size: 10.5px; }}
    td.hm-deck {{ padding: 6.5px 12px 6.5px 6px; }}
    td.hm-cell {{ padding: 6.5px 6px; }}
    .p2-grid {{ gap: 12px; }}
    .mu-row {{ padding: 5px 8px; margin-bottom: 4px; font-size: 11.5px; }}
    .beh-grid {{ margin-top: 10px; padding-top: 10px; gap: 8px; }}
    .beh-box {{ padding: 8px 10px; }}
    .beh-v {{ font-size: 14.5px; }}
    .lat-list {{ gap: 9px; margin-top: 6px; }}
    .seat-box {{ padding: 10px 12px; }}
    .seat-wr {{ font-size: 21px; }}
    .health-strip {{ margin-top: 10px; padding-top: 8px; }}
    .page-break-before {{ break-before: page; page-break-before: always; }}
    footer {{ padding: 10px 0 0; margin-bottom: 0; }}
  }}
</style>
</head>
<body>
  <header class="hero">
    <div class="hero-inner">
      <div>
        <div class="brand-row">
          {_TOWERBENCH_LOGO_SVG}
          <span class="brand-title">TowerBench Eval</span>
          <span class="badge-unofficial">Local Eval</span>
          {f'<span class="badge-lookahead">Lookahead</span>' if uses_lookahead else ''}
        </div>
        <h1 class="mono">{_esc(bot_name)}</h1>
        <div class="hero-meta">
          <span>Level: <strong>{card_level}</strong> (cards &amp; towers)</span>
          <span>Games: <strong>{total_games}</strong> paired</span>
          {f'<span>Decks: <strong>{_esc(mode_detail)}</strong></span>' if mode_detail else ''}
          {_render_snapshot_hero_meta(summary, snap_id)}
          {f'<span>Lookahead: <strong>PublicLookahead</strong></span>' if uses_lookahead else ''}
          {f'<span>Seed: <strong class="mono">{_esc(seed)}</strong></span>' if seed is not None else ''}
          <span>Health: <strong style="color:{'#fde68a' if (clean_ok and int((summary.get('no_contest') or {}).get('count') or 0) > 0) else ('#a7f3d0' if clean_ok else '#fecaca')}">{(f"{int((summary.get('no_contest') or {}).get('count') or 0)} no-contest" if (clean_ok and int((summary.get('no_contest') or {}).get('count') or 0) > 0) else ('Clean' if clean_ok else (f'{hangs} hang' + ('s' if hangs != 1 else '') if hangs > 0 and illegal == 0 and errors == 0 and faults == 0 else 'Issues')))}</strong></span>
        </div>
      </div>
    </div>
  </header>

  <main class="wrap">
    {_render_no_contest_banner_html(summary.get("no_contest"))}
    <section class="kpi-grid">
      <div class="kpi">
        <div class="kpi-label">Eval Mode</div>
        <div class="kpi-mode-val">{_esc(mode)}</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">Win Rate</div>
        <div class="kpi-val mono">{kpi_wr_main}</div>
      </div>
      <div class="kpi kpi-ref">
        <div class="kpi-label">Estimated Elo</div>
        <div class="kpi-val mono">{kpi_elo_main}</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">Decision Latency (p50)</div>
        <div class="kpi-val mono">{kpi_lat_main}</div>
      </div>
    </section>

    <section class="card">
      <div class="card-head">
        <div>
          <h2>Head-to-Head vs. Opponents</h2>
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
              <th class="num">Est. Elo</th>
              <th class="num">Record</th>
              <th>Win Rate</th>
              <th class="num">Avg ΔCrowns</th>
              <th class="num">Avg Duration</th>
            </tr>
          </thead>
          <tbody>{"".join(opp_rows_html)}</tbody>
        </table>
      </div>
      {f'<div class="section-divider"><h3>Estimated Elo</h3></div>{elo_svg}' if elo_svg else ''}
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
        <div class="crown-explain">
          <strong class="mono">+1</strong> means winning by 1 more crown (e.g., <span style="white-space:nowrap">1–0</span> or <span style="white-space:nowrap">2–1</span>);
          <strong class="mono">+3</strong> is a 3-crown sweep <span style="white-space:nowrap">(3–0)</span>. Negative bars (<strong class="mono">−1</strong>,
          <strong class="mono">−3</strong>) are losses by that crown margin.
        </div>
      </div>

      <div class="card">
        <div class="card-head">
          <div>
            <h2>Game Phase Breakdown</h2>
          </div>
          <span class="chip mono">{total_games} games</span>
        </div>
        {phase_inline_html or '<div class="empty-note">Phase telemetry unavailable</div>'}
      </div>
    </section>

    <div class="page-break-before" style="display:flex;flex-direction:column;gap:12px;">
      {play_style_html}
      {dur_card_html}
      {single_h2h_html}
      {beh_card_html}
    </div>

    {f'<div class="page-break-before" style="display:flex;flex-direction:column;gap:12px;">{hm_html}{mu_card_html}</div>' if (hm_html or mu_card_html) else ''}
  </main>

  <footer class="mono">
    <span>TowerBench Local Evaluation SDK{(' · Run --budget standard or thorough for deck &amp; matchup breakdowns' if not hm_html else (' · Run --budget thorough for per-deck Elo &amp; matchup breakdowns' if not mu_card_html else ''))}</span>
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


def _render_no_contest_banner_html(nc: dict[str, Any] | None) -> str:
    """Render a prominent HTML/PDF warning banner when mutual-stall no-contest games occurred."""
    if not isinstance(nc, dict):
        return ""
    cnt = int(nc.get("count") or 0)
    if cnt <= 0:
        return ""
    tot = int(nc.get("total_completed") or cnt)
    pct = 100.0 * cnt / max(tot, 1)
    by_opp = nc.get("by_opponent") or {}
    opp_parts = [f"{_esc(k)} ({int(v)})" for k, v in list(by_opp.items())[:6]]
    if len(by_opp) > 6:
        opp_parts.append(f"+{len(by_opp) - 6} more")
    opp_line = (
        f'<div class="nc-meta"><strong>Affected matchups:</strong> {", ".join(opp_parts)}</div>'
        if opp_parts
        else ""
    )
    if nc.get("included_override"):
        title = f"Mutual-Stall No-Contest Warning ({cnt} / {tot} games, {pct:.1f}%) — Scored via Override"
        body = (
            "Neither side played a card before 180 s (end of regulation) in these games. "
            "They were <strong>included in scoring &amp; Elo via <code>--include-no-contest</code></strong>. "
            "These games are excluded by default, so this Elo estimate may be skewed."
        )
        cls = "nc-banner nc-override"
    else:
        title = f"Mutual-Stall No-Contest Warning ({cnt} / {tot} games, {pct:.1f}%) — Excluded from Scoring"
        body = (
            "Neither side played a card before 180 s (end of regulation) in these games, so they were "
            "<strong>excluded from win rate &amp; Elo calibration</strong>. "
            "This typically indicates a learned mutual-wait deadlock or broken opening policy. "
            "To override and score these games anyway, re-run with <code>--include-no-contest</code>."
        )
        cls = "nc-banner"
    return (
        f'<section class="{cls}" role="alert">'
        f'<div class="nc-title">&#9888; {title}</div>'
        f'<div class="nc-body">{body}</div>'
        f'{opp_line}'
        f'</section>'
    )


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
            cmap = plt.cm.RdBu.with_extremes(bad="#f1f5f9")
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
        pdf_path = out / pdf_filename_for(summary)
        with PdfPages(pdf_path) as pdf:
            for f in figs:
                pdf.savefig(f, bbox_inches="tight")
        written.append(pdf_path)
    for f in figs:
        plt.close(f)
    return written


def _h2h_cell_style(wr: float) -> tuple[str, str]:
    """Blue (>50%) / orange (<50%) matrix tint matching TowerBench lab /matrix.html."""
    a = min(abs(wr - 0.5) * 1.6, 0.78)
    if wr > 0.5:
        bg = f"rgba(37,99,235,{a:.2f})"
        fg = "#ffffff" if a >= 0.52 else "#121a33"
    elif wr < 0.5:
        bg = f"rgba(217,70,50,{a:.2f})"
        fg = "#ffffff" if a >= 0.55 else "#121a33"
    else:
        bg = "rgba(148,163,184,0.12)"
        fg = "#121a33"
    return bg, fg


def build_multibot_report_html(summary: dict[str, Any], out_dir: str | Path) -> str:
    """Build a crisp 2-page HTML/CSS/SVG report for multi-bot / checkpoint evaluations.

    Page 1: Standings table + Joint Estimated Elo Ladder.
    Page 2: Color-coded Bot x Bot Head-to-Head W/L Matrix (100% locally measured) + Per-bot telemetry.
    """
    snap_id = str(summary.get("snapshot_id", ""))
    game_data = str(summary.get("game_data", ""))
    card_level = int(summary.get("card_level") or 11)
    mode = str(summary.get("mode", "generalist")).capitalize()
    mode_detail = str(summary.get("mode_detail", ""))
    total_games = int(summary.get("total_clean_games", summary.get("games_scheduled")) or 0)
    seed = summary.get("seed")
    calibrated = bool(summary.get("calibrated"))
    round_robin = bool(summary.get("round_robin"))
    local_bots: dict[str, dict[str, Any]] = dict(summary.get("bots") or {})
    ref_elos: dict[str, dict[str, Any]] = dict(summary.get("reference_elos") or {})
    h2h: dict[str, dict[str, dict[str, Any]]] = dict(summary.get("h2h") or {})
    per_bot_runtime: dict[str, dict[str, Any]] = dict(summary.get("per_bot_runtime") or {})
    per_bot_diag: dict[str, dict[str, Any]] = dict(summary.get("per_bot_diagnostics") or {})

    # Order local bots by Elo desc (fallback win_rate desc)
    ordered_local = sorted(
        local_bots.keys(),
        key=lambda b: (
            local_bots[b].get("elo") is not None,
            float(local_bots[b].get("elo") or 0.0),
            float(local_bots[b].get("win_rate") or 0.0),
        ),
        reverse=True,
    )
    top_bot = ordered_local[0] if ordered_local else "—"
    top_elo = local_bots[top_bot].get("elo") if ordered_local else None
    top_elo_s = f"~{float(top_elo):.0f}" if top_elo is not None else "N/A"
    top_wr = local_bots[top_bot].get("win_rate") if ordered_local else None
    top_sub = f"{top_bot} · {100.0 * float(top_wr):.1f}% WR" if (ordered_local and top_wr is not None) else top_bot

    n_local = len(ordered_local)
    n_refs = len([r for r in ref_elos if r not in local_bots])
    tot_hangs = sum(int((per_bot_runtime.get(b) or {}).get("hangs", 0)) for b in ordered_local)
    tot_ill = sum(int((per_bot_runtime.get(b) or {}).get("illegal_actions", 0)) for b in ordered_local)
    tot_err = sum(int((per_bot_runtime.get(b) or {}).get("bot_errors", 0)) for b in ordered_local)
    tot_flt = sum(int((per_bot_runtime.get(b) or {}).get("faults", 0)) for b in ordered_local)
    clean_all = (tot_hangs == 0 and tot_ill == 0 and tot_err == 0 and tot_flt == 0)
    kpi_health = '<span class="pill-ok">CLEAN</span>' if clean_all else '<span class="pill-warn">ISSUES</span>'

    # Standings table rows (local bots first, ranked)
    stand_rows: list[str] = []
    for rank_i, bid in enumerate(ordered_local, start=1):
        b = local_bots[bid]
        rt = per_bot_runtime.get(bid) or {}
        elo_v = b.get("elo")
        ci_v = b.get("elo_ci95")
        se_v = b.get("elo_se")
        elo_s = f"~{float(elo_v):.0f}" if elo_v is not None else "—"
        half_ci = (0.5 * (float(ci_v[1]) - float(ci_v[0]))) if ci_v else (1.96 * float(se_v) if se_v else None)
        ci_s = f'<span class="ci-sub">± {half_ci:.0f}</span>' if (half_ci is not None and half_ci > 0) else ""
        g_n = int(b.get("games") or 0)
        w_n = float(b.get("wins") or 0.0)
        wr = 100.0 * float(b.get("win_rate") or 0.0)
        rg = int(b.get("vs_refs_games") or 0)
        rw = float(b.get("vs_refs_wins") or 0.0)
        ref_rec = f"{_fmt_wl(rw, rg)} ({100.0 * rw / rg:.0f}%)" if rg > 0 else "—"
        p50 = rt.get("latency_p50_ms")
        p50_s = _fmt_ms(p50)
        b_ok = (int(rt.get("hangs", 0)) == 0 and int(rt.get("illegal_actions", 0)) == 0
                and int(rt.get("bot_errors", 0)) == 0 and int(rt.get("faults", 0)) == 0)
        hlth_s = '<span class="pill-ok-sm">OK</span>' if b_ok else '<span class="pill-warn-sm">WARN</span>'
        bar_col = "#4f83cc" if wr >= 52.0 else ("#8492a6" if wr >= 48.0 else "#d46a76")
        stand_rows.append(f"""
        <tr>
          <td class="mono num"><strong>#{rank_i}</strong></td>
          <td class="mono opp-name">{_esc(bid)} <span class="tag-local">LOCAL</span></td>
          <td class="mono num"><strong>{elo_s}</strong> {ci_s}</td>
          <td class="mono num"><strong>{_fmt_wl(w_n, g_n)}</strong></td>
          <td>
            <div class="wr-cell">
              <div class="wr-bar-track"><div class="wr-bar-fill" style="width:{min(100.0, max(0.0, wr)):.1f}%;background:{bar_col}"></div></div>
              <span class="mono wr-txt"><strong>{wr:.1f}%</strong></span>
            </div>
          </td>
          <td class="mono num">{ref_rec}</td>
          <td class="mono num">{p50_s}</td>
          <td class="num">{hlth_s}</td>
        </tr>""")

    # Joint Elo Ladder SVG (all local bots highlighted + reference anchors)
    highlights = [
        (bid, float(local_bots[bid]["elo"]), local_bots[bid].get("elo_ci95"), True)
        for bid in ordered_local
        if local_bots[bid].get("elo") is not None
    ]
    ref_only = {k: v for k, v in ref_elos.items() if k not in local_bots}
    elo_svg = (
        _render_elo_ladder_svg("", 0.0, None, ref_only, extra_highlights=highlights)
        if highlights else ""
    )

    # Page 2: Editorial hairline Bot x Bot Head-to-Head Win Rate Matrix (local % + snapshot ref posterior %)
    ref_h2h_pct: dict[str, dict[str, float]] = dict(summary.get("ref_h2h_pct") or {})
    all_matrix_bots: list[tuple[str, str, float | None, bool, bool]] = []
    for bid in ordered_local:
        e_v = local_bots[bid].get("elo")
        all_matrix_bots.append((bid, bid, float(e_v) if e_v is not None else None, True, True))
    for rid, rmeta in ref_only.items():
        if rid in h2h or rid in ref_h2h_pct:
            e_v = rmeta.get("elo")
            all_matrix_bots.append((rid, rid, float(e_v) if e_v is not None else None, False, False))
    all_matrix_bots.sort(key=lambda t: (t[2] is not None, float(t[2] or 0.0), t[3]), reverse=True)
    multi_h2h_card = _render_bot_h2h_matrix_card(
        all_matrix_bots,
        h2h,
        ref_h2h_pct,
        section_cls="card page-break-before",
        title="Head-to-Head Win Rate",
    )

    # Page 2 Bottom: Per-Bot Runtime, Seat Symmetry & Refusal Comparison Table
    diag_rows: list[str] = []
    for bid in ordered_local:
        rt = per_bot_runtime.get(bid) or {}
        dg = per_bot_diag.get(bid) or {}
        p50_s = _fmt_ms(rt.get("latency_p50_ms"))
        p95_s = _fmt_ms(rt.get("latency_p95_ms"))
        seats = dg.get("seats") or []
        s0_s = f"{100.0 * float(seats[0]['win_rate']):.1f}%" if (len(seats) > 0 and seats[0].get("win_rate") is not None) else "—"
        s1_s = f"{100.0 * float(seats[1]['win_rate']):.1f}%" if (len(seats) > 1 and seats[1].get("win_rate") is not None) else "—"
        ppg = dg.get("plays_per_game")
        ppg_s = f"{float(ppg):.1f}" if ppg is not None else "—"
        aw = int(dg.get("ability_windows") or rt.get("ability_windows") or 0)
        ap = int(dg.get("ability_plays") or rt.get("ability_plays") or 0)
        ab_s = f"{100.0 * ap / aw:.1f}%" if aw > 0 else "—"
        dec_n = int(dg.get("decisions") or rt.get("decisions") or 0)
        rref = int(dg.get("run_refusals") or 0)
        rref_s = f"{rref:,} ({100.0 * rref / dec_n:.2f}%)" if dec_n > 0 else str(rref)
        rrc = dg.get("run_refusal_counts") or {}
        if rref > 0 and isinstance(rrc, dict) and rrc:
            tk = max(rrc.items(), key=lambda kv: kv[1])[0]
            rref_s += f' <span class="ci-sub">({_esc(_short_lbl(str(tk), 20))})</span>'
        b_ok = (int(rt.get("hangs", 0)) == 0 and int(rt.get("illegal_actions", 0)) == 0
                and int(rt.get("bot_errors", 0)) == 0 and int(rt.get("faults", 0)) == 0)
        hlth = '<span class="pill-ok-sm">CLEAN</span>' if b_ok else '<span class="pill-warn-sm">ISSUES</span>'
        diag_rows.append(f"""
        <tr>
          <td class="mono opp-name">{_esc(bid)}</td>
          <td class="mono num">{p50_s} / {p95_s}</td>
          <td class="mono num">{s0_s} / {s1_s}</td>
          <td class="mono num">{ppg_s}</td>
          <td class="mono num">{ab_s}</td>
          <td class="mono num">{rref_s}</td>
          <td class="num">{hlth}</td>
        </tr>""")

    cal_lbl = "Anchored to Snapshot Refs" if calibrated else "Relative Local Scale (1200 center)"
    rr_lbl = "Round-Robin + Refs" if (round_robin and n_refs > 0) else ("Local Round-Robin" if round_robin else "vs Reference Anchors")

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>TowerBench Multi-Bot Eval ({n_local} bots)</title>
<style>
  :root {{
    --font-body: "Inter", "Lato", system-ui, -apple-system, "Segoe UI", sans-serif;
    --font-mono: "JetBrains Mono", "DejaVu Sans Mono", ui-monospace, Consolas, monospace;
    --bg: #f7f8fa;
    --navy: #16245c;
    --brand: #1f4fd6;
    --gold: #f2b01e;
    --surface: #ffffff;
    --surface-2: #f8f9fc;
    --line: #e2e4ec;
    --text: #121a33;
    --text-2: #3b4669;
    --muted: #5b6278;
    --green: #2e8b6a;
    --green-soft: #e6f6ef;
    --red: #b84b58;
    --red-soft: #fbecee;
  }}
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{ font-family: var(--font-body); background: var(--bg); color: var(--text); line-height: 1.45; -webkit-print-color-adjust: exact; print-color-adjust: exact; }}
  .mono {{ font-family: var(--font-mono); font-variant-numeric: tabular-nums; }}
  .hero {{ background: linear-gradient(135deg, #16245c 0%, #1d3c94 65%, #2855c9 100%); color: #ffffff; padding: 16px 24px 14px; }}
  .brand-logo {{ width: 22px; height: 22px; border-radius: 5px; flex-shrink: 0; display: block; }}
  .hero-inner {{ max-width: 1080px; margin: 0 auto; }}
  .brand-row {{ display: flex; align-items: center; gap: 10px; margin-bottom: 4px; }}
  .brand-title {{ font-size: 12.5px; font-weight: 700; letter-spacing: 0.08em; text-transform: uppercase; color: #c9d8ff; }}
  .badge-unofficial {{ background: rgba(255, 255, 255, 0.16); color: #ffffff; border: 1px solid rgba(255, 255, 255, 0.28); font-size: 10px; font-weight: 700; letter-spacing: 0.05em; padding: 2px 8px; border-radius: 999px; text-transform: uppercase; }}
  .hero h1 {{ font-size: 21px; font-weight: 800; color: #ffffff; letter-spacing: -0.02em; }}
  .hero-meta {{ font-size: 11.5px; color: #d5e2ff; display: flex; gap: 14px; flex-wrap: wrap; margin-top: 4px; }}
  .hero-meta strong {{ color: #ffffff; }}
  .snap-pill {{ display: inline-block; font-size: 9.5px; font-weight: 700; letter-spacing: 0.03em; padding: 1px 6px; border-radius: 999px; margin-left: 4px; vertical-align: 1px; }}
  .snap-pill-stale {{ background: rgba(251, 191, 36, 0.22); color: #fde68a; border: 1px solid rgba(251, 191, 36, 0.5); }}
  .snap-pill-pinned {{ background: rgba(255, 255, 255, 0.14); color: #e2e8f0; border: 1px solid rgba(255, 255, 255, 0.28); }}
  .wrap {{ max-width: 1080px; margin: 14px auto 20px; padding: 0 20px; display: flex; flex-direction: column; gap: 12px; }}
  .kpi-grid {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 10px; }}
  .kpi {{ background: var(--surface); border: 1px solid var(--line); border-radius: 12px; padding: 11px 14px; }}
  .kpi-primary {{ border-color: #b7c8f8; background: linear-gradient(180deg, #f5f8ff 0%, #ffffff 100%); }}
  .kpi-label {{ font-size: 10.5px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.06em; color: var(--muted); margin-bottom: 4px; }}
  .kpi-val {{ font-size: 22px; font-weight: 800; color: var(--text); line-height: 1.15; }}
  .kpi-sub {{ font-size: 10.5px; color: var(--muted); margin-top: 3px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }}
  .pill-ok {{ display: inline-block; background: var(--green-soft); color: var(--green); font-size: 13px; font-weight: 800; padding: 2px 10px; border-radius: 999px; }}
  .pill-warn {{ display: inline-block; background: var(--red-soft); color: var(--red); font-size: 13px; font-weight: 800; padding: 2px 10px; border-radius: 999px; }}
  .pill-ok-sm {{ display: inline-block; background: var(--green-soft); color: var(--green); font-size: 10px; font-weight: 800; padding: 1px 7px; border-radius: 999px; }}
  .pill-warn-sm {{ display: inline-block; background: var(--red-soft); color: var(--red); font-size: 10px; font-weight: 800; padding: 1px 7px; border-radius: 999px; }}
  .tag-local {{ display: inline-block; background: #e2ebfa; color: #16245c; border: 1px solid #b9ccef; font-size: 8.5px; font-weight: 700; letter-spacing: 0.04em; padding: 0 5px; border-radius: 999px; margin-left: 4px; vertical-align: 1px; font-family: var(--font-body); }}
  .tag-spec {{ display: inline-block; background: #fff3d1; color: #7a5300; border: 1px solid #f2b01e; font-size: 8.5px; font-weight: 700; letter-spacing: 0.03em; padding: 0 5px; border-radius: 999px; margin-left: 4px; vertical-align: 1px; font-family: var(--font-mono); }}
  .tag-ref {{ display: inline-block; background: #eef1f6; color: #475569; font-size: 9.5px; font-weight: 700; letter-spacing: 0.05em; padding: 1px 6px; border-radius: 999px; margin-left: 5px; }}
  .card {{ background: var(--surface); border: 1px solid var(--line); border-radius: 12px; padding: 14px 16px; }}
  .card-head {{ display: flex; justify-content: space-between; align-items: flex-start; gap: 10px; margin-bottom: 8px; flex-wrap: wrap; }}
  .card h2 {{ font-size: 14px; font-weight: 700; color: var(--text); }}
  .card-sub {{ font-size: 11px; color: var(--muted); margin-top: 2px; }}
  .chip {{ display: inline-flex; align-items: center; background: var(--surface-2); border: 1px solid var(--line); border-radius: 999px; padding: 2px 9px; font-size: 10.5px; font-weight: 600; color: var(--text-2); }}
  .chart-svg {{ width: 100%; height: auto; display: block; }}
  .table-wrap {{ overflow-x: auto; }}
  table.score-table {{ width: 100%; border-collapse: collapse; font-size: 12px; margin-top: 6px; }}
  table.score-table th {{ text-align: left; font-size: 10.5px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.04em; color: var(--muted); background: var(--surface-2); padding: 7px 9px; border-top: 1px solid var(--line); border-bottom: 1px solid var(--line); }}
  table.score-table th.num, table.score-table td.num {{ text-align: right; }}
  table.score-table td {{ padding: 7px 9px; border-bottom: 1px solid #efefe9; white-space: nowrap; color: var(--text); vertical-align: middle; }}
  table.score-table tr:last-child td {{ border-bottom: none; }}
  .opp-name {{ font-weight: 600; color: var(--navy); }}
  .ci-sub {{ font-size: 10px; color: var(--muted); font-weight: 500; }}
  .wr-cell {{ display: flex; align-items: center; gap: 7px; min-width: 110px; }}
  .wr-bar-track {{ flex: 1 1 48px; max-width: 72px; height: 7px; background: #e8ebf2; border-radius: 999px; overflow: hidden; }}
  .wr-bar-fill {{ height: 100%; border-radius: 999px; }}
  .wr-txt {{ font-size: 11.5px; flex-shrink: 0; }}
  .section-divider {{ margin: 10px 0 6px; padding-top: 10px; border-top: 1px dashed #e2e8f0; display: flex; justify-content: space-between; align-items: baseline; }}
  .section-divider h3 {{ font-size: 12px; font-weight: 700; color: #3b4669; }}

  /* Editorial hairline matrix (shared style with single-bot deck & H2H tables) */
  table.hm-table {{ width: 100%; table-layout: fixed; border-collapse: separate; border-spacing: 0; font-size: 11.5px; margin-top: 4px; border: 1px solid #d5dbe6; border-radius: 6px; overflow: hidden; }}
  table.hm-table th {{ font-size: 10.5px; font-weight: 700; color: var(--text-2); padding: 7px 6px; text-align: center; vertical-align: bottom; line-height: 1.25; border-bottom: 1px solid #d5dbe6; border-left: 1px solid #edf0f6; background: var(--surface-2); }}
  table.hm-table thead tr:first-child th:first-child {{ border-left: none; }}
  table.hm-table th.hm-opp-local {{ background: #eef3fb; color: #16245c; box-shadow: inset 0 -2px 0 0 #243b7a; }}
  table.hm-table th.hm-row-lbl {{ text-align: left; font-size: 10px; font-weight: 800; letter-spacing: 0.05em; text-transform: uppercase; color: var(--navy); padding-left: 8px; vertical-align: middle; }}
  table.hm-table th.hm-overall-th {{ border-left: 1.5px solid #cbd5e1; color: var(--navy); white-space: nowrap; }}
  td.hm-deck {{ font-weight: 600; color: var(--text); padding: 7px 10px 7px 8px; border-bottom: 1px solid #e8ecf4; background: #ffffff; }}
  tr.hm-row-loc td.hm-deck {{ background: #eef3fb; color: #16245c; font-weight: 700; box-shadow: inset 3px 0 0 0 #243b7a; padding-left: 10px; }}
  .hm-deck-in {{ display: flex; justify-content: space-between; align-items: baseline; gap: 6px; }}
  .hm-share {{ font-size: 10px; font-weight: 600; color: var(--muted); flex-shrink: 0; }}
  td.hm-cell {{ text-align: center; padding: 7px 6px; white-space: nowrap; border-bottom: 1px solid #e8ecf4; border-left: 1px solid #edf0f6; }}
  table.hm-table tbody:last-child tr:last-child td {{ border-bottom: none; }}
  td.hm-local-cell {{ font-weight: 700; box-shadow: inset 0 0 0 1px rgba(36, 59, 122, 0.42); }}
  td.hm-overall {{ border-left: 1.5px solid #cbd5e1; }}
  td.hm-empty {{ background: #ffffff; color: #cbd5e1; }}
  td.hm-tri-blank {{ background: #fafaf8; border-color: #f1f3f7; }}
  td.hm-self {{ background: #eef1f6; }}
  td.hm-snap {{ background: #f4f5f7; color: #7c8798; font-weight: 400; }}
  td.hm-snap-colored {{ font-weight: 500; }}
  .hm-wl-top {{ display: block; font-weight: 700; line-height: 1.2; }}
  .hm-pct-sub {{ display: block; font-size: 10px; opacity: 0.85; font-weight: 600; line-height: 1.2; }}
  th.hm-th-rot {{ height: 110px; vertical-align: bottom; padding: 6px 2px; }}
  .hm-rot-lbl {{ writing-mode: vertical-rl; transform: rotate(180deg); white-space: nowrap; margin: 0 auto; font-size: 10px; line-height: 1.2; }}
  td.hm-band {{ background-color: #f1f6ff; }}
  td.hm-self.hm-band {{ background: #e3edff; }}
  td.hm-empty.hm-band {{ background: #f1f6ff; color: #94a3b8; }}
  .hm-n {{ font-size: 10px; opacity: 0.88; margin-left: 5px; white-space: nowrap; font-weight: 500; }}
  .hm-scale {{ display: flex; align-items: center; gap: 6px; font-size: 10.5px; color: var(--muted); font-family: var(--font-mono); flex-wrap: wrap; }}
  .hm-leg-item {{ display: inline-flex; align-items: center; gap: 4px; font-family: var(--font-body); font-size: 10.5px; color: var(--text-2); font-weight: 500; }}
  .hm-leg-sep {{ display: inline-block; width: 1px; height: 10px; background: var(--line); margin: 0 2px; }}
  .hm-sw {{ display: inline-block; width: 11px; height: 11px; border-radius: 3px; }}
  .hm-sw-new {{ background: linear-gradient(135deg, rgba(79,131,204,0.26) 50%, rgba(212,106,118,0.26) 50%); border: 1.5px solid rgba(36, 59, 122, 0.72); }}
  .hm-sw-snap {{ background: linear-gradient(135deg, rgba(79,131,204,0.22) 50%, rgba(212,106,118,0.22) 50%); border: 1px solid #cbd5e1; }}
  .hm-grad {{ display: inline-block; width: 64px; height: 8px; border-radius: 999px; background: linear-gradient(90deg, rgba(212,106,118,0.30), #ffffff 50%, rgba(79,131,204,0.30)); border: 1px solid var(--line); }}
  .nc-banner {{ background: #fff7ed; border: 1.5px solid #ea580c; border-left: 6px solid #c2410c; border-radius: 10px; padding: 12px 16px; color: #7c2d12; break-inside: avoid; page-break-inside: avoid; }}
  .nc-banner.nc-override {{ background: #fef2f2; border-color: #dc2626; border-left-color: #991b1b; color: #7f1d1d; }}
  .nc-title {{ font-size: 13px; font-weight: 800; margin-bottom: 4px; }}
  .nc-body {{ font-size: 11.8px; line-height: 1.45; }}
  .nc-body code {{ font-family: var(--font-mono); font-size: 11px; background: rgba(0, 0, 0, 0.06); padding: 1px 5px; border-radius: 4px; white-space: nowrap; }}
  .nc-meta {{ font-size: 11px; margin-top: 5px; opacity: 0.92; }}
  .ps-grid {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 10px; }}
  .ps-card {{ background: var(--surface-2); border: 1px solid var(--line); border-radius: 8px; padding: 9px 11px; }}
  .ps-top {{ display: flex; justify-content: space-between; align-items: baseline; gap: 6px; font-size: 11.5px; color: var(--text-2); }}
  .ps-top strong {{ font-size: 13.5px; color: var(--text); }}
  .ps-bar {{ height: 6px; background: #e8ecf4; border-radius: 999px; overflow: hidden; margin-top: 7px; }}
  .ps-bar i {{ display: block; height: 100%; border-radius: 999px; background: #2c5694; }}
  .ps-bar.ps-alt i {{ background: #64748b; }}

  footer {{ max-width: 1080px; margin: 0 auto 16px; padding: 0 20px; font-size: 10.5px; color: var(--muted); display: flex; justify-content: space-between; flex-wrap: wrap; gap: 8px; }}
  @media print {{
    @page {{ size: letter; margin: 7mm; }}
    body {{ background: #ffffff; zoom: 0.88; }}
    .hero {{ border-radius: 10px; padding: 12px 18px; }}
    .wrap {{ margin: 9px auto 0; padding: 0; gap: 10px; }}
    .card {{ box-shadow: none; break-inside: avoid; page-break-inside: avoid; padding: 12px 15px; }}
    .card.card-hm {{ break-inside: auto; page-break-inside: auto; }}
    .card.card-hm thead {{ display: table-header-group; }}
    .card.card-hm tfoot {{ display: table-row-group; }}
    .card.card-hm tr {{ break-inside: avoid; page-break-inside: avoid; }}
    .page-break-before {{ break-before: page; page-break-before: always; }}
    footer {{ padding: 8px 0 0; margin-bottom: 0; }}
  }}
</style>
</head>
<body>
  <header class="hero">
    <div class="hero-inner">
      <div class="brand-row">
        {_TOWERBENCH_LOGO_SVG}
        <span class="brand-title">TowerBench Eval</span>
        <span class="badge-unofficial">Multi-Bot Arena</span>
      </div>
      <h1>Multi-Bot Evaluation ({n_local} Local Bots)</h1>
      <div class="hero-meta">
        <span>Mode: <strong>{_esc(mode)}</strong> ({_esc(mode_detail)})</span>
        <span>Format: <strong>{_esc(rr_lbl)}</strong></span>
        <span>Level: <strong>{card_level}</strong></span>
        <span>Games: <strong>{total_games}</strong> paired</span>
        {_render_snapshot_hero_meta(summary, snap_id)}
        {f'<span>Seed: <strong class="mono">{_esc(seed)}</strong></span>' if seed is not None else ''}
      </div>
    </div>
  </header>

  <main class="wrap">
    {_render_no_contest_banner_html(summary.get("no_contest"))}
    <section class="kpi-grid">
      <div class="kpi kpi-primary">
        <div class="kpi-label">Top Local Bot</div>
        <div class="kpi-val mono" style="font-size:18px">{_esc(_short_lbl(top_bot, 18))} <span style="color:#243b7a">{top_elo_s}</span></div>
      </div>
      <div class="kpi">
        <div class="kpi-label">Bots Evaluated</div>
        <div class="kpi-val mono">{n_local} <span style="font-size:13px;color:var(--muted);font-weight:600">local</span></div>
      </div>
      <div class="kpi">
        <div class="kpi-label">Total Games</div>
        <div class="kpi-val mono">{total_games:,}</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">Runtime Health</div>
        <div class="kpi-val">{kpi_health}</div>
      </div>
    </section>

    <section class="card">
      <div class="card-head">
        <div>
          <h2>Local Bot Standings</h2>
        </div>
        <span class="chip mono">Snapshot {_esc(snap_id)}</span>
      </div>
      <div class="table-wrap">
        <table class="score-table">
          <thead>
            <tr>
              <th class="num" style="width:6%">#</th>
              <th style="width:26%">Bot</th>
              <th class="num" style="width:16%">Est. Elo (95% CI)</th>
              <th class="num" style="width:12%">Overall W–L</th>
              <th style="width:16%">Win Rate</th>
              <th class="num" style="width:12%">vs. Refs</th>
              <th class="num" style="width:7%">p50</th>
              <th class="num" style="width:5%">OK</th>
            </tr>
          </thead>
          <tbody>{"".join(stand_rows)}</tbody>
        </table>
      </div>
      {f'<div class="section-divider"><h3>Joint Estimated Elo Ladder</h3></div>{elo_svg}' if elo_svg else ''}
    </section>

    {multi_h2h_card}

    <section class="card">
      <div class="card-head">
        <div>
          <h2>Per-Bot Latency, Seat Symmetry &amp; Telemetry</h2>
        </div>
      </div>
      <div class="table-wrap">
        <table class="score-table">
          <thead>
            <tr>
              <th style="width:22%">Bot</th>
              <th class="num" style="width:16%">Latency (p50 / p95)</th>
              <th class="num" style="width:15%">Seat 0 / Seat 1 WR</th>
              <th class="num" style="width:9%">Plays/g</th>
              <th class="num" style="width:9%">Ability %</th>
              <th class="num" style="width:21%">Run Refusals</th>
              <th class="num" style="width:8%">Health</th>
            </tr>
          </thead>
          <tbody>{"".join(diag_rows)}</tbody>
        </table>
      </div>
    </section>
  </main>

  <footer class="mono">
    <span>TowerBench Local Evaluation SDK · Multi-Bot Arena</span>
    <span>crforge data {_esc(game_data or snap_id)}</span>
  </footer>
</body>
</html>"""


def save_eval_plots(summary: dict[str, Any], out_dir: str | Path) -> list[Path]:
    """Write ``report.html`` (zero-dependency HTML/SVG dashboard), self-identifying PDF, and PNGs."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    is_multi = summary.get("kind") == "multi_bot"
    html_path = out / "report.html"
    html_text = build_multibot_report_html(summary, out) if is_multi else build_report_html(summary, out)
    html_path.write_text(html_text, encoding="utf-8")
    written.append(html_path)

    pdf_path = out / pdf_filename_for(summary)
    dash_png = out / "dashboard.png"
    deck_rows = len(summary.get("bots") or {}) if is_multi else len(summary.get("deck_opponent_matrix") or {})
    browser_ok = _render_html_with_browser(
        html_path, pdf_path, dash_png,
        deck_rows=deck_rows,
    )
    if browser_ok:
        written.append(pdf_path)
        if dash_png.exists():
            written.append(dash_png)

    if not is_multi:
        try:
            written.extend(_save_matplotlib_fallback(summary, out, write_pdf=not browser_ok))
        except ImportError:
            pass

    return written
