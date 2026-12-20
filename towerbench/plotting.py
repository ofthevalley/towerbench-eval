"""Visual report generator (PNG charts + combined ``report.pdf``) for ``towerbench eval``."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np


def save_eval_plots(summary: dict[str, Any], out_dir: str | Path) -> list[Path]:
    """Write ``elo_ladder.png``, ``opponent_breakdown.png``, ``deck_heatmap.png``, and ``report.pdf``."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    bot_name = str(summary.get("bot", "candidate"))
    snap_id = str(summary.get("snapshot_id", ""))
    mode = str(summary.get("mode", "generalist")).capitalize()
    elo_val = summary.get("elo")
    elo_ci = summary.get("elo_ci95")
    per_opp = summary.get("per_opponent") or {}
    ref_elos = summary.get("reference_elos") or {}
    matrix = summary.get("deck_opponent_matrix") or {}

    figs: list[Any] = []

    # 1. Elo Ladder vs Reference Opponents
    if elo_val is not None:
        fig, ax = plt.subplots(figsize=(7.5, 4.2))
        labels = []
        vals = []
        errs = []
        colors = []
        items = [(k, float(v["elo"]), float(v.get("elo_se", 0.0)) * 1.96, False)
                 for k, v in ref_elos.items() if v.get("elo") is not None]
        cand_err = 0.5 * (float(elo_ci[1]) - float(elo_ci[0])) if elo_ci else 0.0
        items.append((f"{bot_name} (Candidate)", float(elo_val), cand_err, True))
        items.sort(key=lambda t: t[1])
        for lbl, val, err, is_cand in items:
            labels.append(lbl)
            vals.append(val)
            errs.append(err)
            colors.append("#d9534f" if is_cand else "#4a7c9b")
        y = np.arange(len(labels))
        ax.barh(y, vals, color=colors, alpha=0.88, height=0.55)
        ax.errorbar(vals, y, xerr=errs, fmt="none", ecolor="#222222", elinewidth=1.4, capsize=4)
        for yi, v, e in zip(y, vals, errs):
            ax.text(v + e + 8, yi, f"{v:.0f} ± {e:.0f}" if e > 0 else f"{v:.0f}",
                    va="center", fontsize=9)
        ax.set_yticks(y)
        ax.set_yticklabels(labels, fontsize=9)
        ax.set_xlabel("TowerBench Elo (Unofficial ELO Estimate)")
        ax.set_title(f"{bot_name} — {mode} Elo Placement [Unofficial ELO Estimate]\nSnapshot: {snap_id}",
                     fontsize=10.5)
        xmin = max(600, min(v - e for v, e in zip(vals, errs)) - 80)
        xmax = max(v + e for v, e in zip(vals, errs)) + 140
        ax.set_xlim(xmin, xmax)
        ax.grid(axis="x", linestyle="--", alpha=0.35)
        fig.tight_layout()
        p1 = out / "elo_ladder.png"
        fig.savefig(p1, dpi=150)
        written.append(p1)
        figs.append(fig)

    # 2. Per-Opponent Win Rate Breakdown with 95% Wilson CIs
    if per_opp:
        fig, ax = plt.subplots(figsize=(7.5, 4.0))
        opps = list(per_opp.keys())
        wrs = [100.0 * float(per_opp[o]["win_rate"] or 0.0) for o in opps]
        lo_err = [100.0 * max((per_opp[o]["win_rate"] or 0.0) - per_opp[o]["ci95"][0], 0.0) for o in opps]
        hi_err = [100.0 * max(per_opp[o]["ci95"][1] - (per_opp[o]["win_rate"] or 0.0), 0.0) for o in opps]
        x = np.arange(len(opps))
        ax.bar(x, wrs, color="#3b82a6", alpha=0.88, width=0.52)
        ax.errorbar(x, wrs, yerr=[lo_err, hi_err], fmt="none", ecolor="#222222", capsize=5, elinewidth=1.4)
        ax.axhline(50.0, color="#888888", linestyle="--", linewidth=1.0)
        for xi, o, w in zip(x, opps, wrs):
            g = per_opp[o]["games"]
            ax.text(xi, min(97.0, w + hi_err[xi] + 2.5), f"{w:.1f}%\n(n={g})", ha="center", va="bottom", fontsize=8.5)
        ax.set_xticks(x)
        ax.set_xticklabels(opps, rotation=15, ha="right", fontsize=8.5)
        ax.set_ylim(0, 108)
        ax.set_ylabel("Win Rate (%)")
        ax.set_title(f"{bot_name} — Win Rate vs. Reference Opponents [Unofficial ELO Estimate]", fontsize=10.5)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        fig.tight_layout()
        p2 = out / "opponent_breakdown.png"
        fig.savefig(p2, dpi=150)
        written.append(p2)
        figs.append(fig)

    # 3. Deck x Opponent Win-Rate Heatmap
    if matrix:
        decks = sorted(matrix.keys())
        opps = sorted({o for row in matrix.values() for o in row})
        if decks and opps:
            grid = np.full((len(decks), len(opps)), np.nan, dtype=float)
            counts = np.zeros((len(decks), len(opps)), dtype=int)
            for r_i, d in enumerate(decks):
                for c_i, o in enumerate(opps):
                    cell = matrix.get(d, {}).get(o)
                    if cell and cell.get("games", 0) > 0:
                        grid[r_i, c_i] = 100.0 * float(cell["wins"]) / int(cell["games"])
                        counts[r_i, c_i] = int(cell["games"])
            h = max(4.2, 0.34 * len(decks) + 1.6)
            fig, ax = plt.subplots(figsize=(max(6.2, 1.8 * len(opps) + 2.5), h))
            cmap = plt.cm.RdYlGn.with_extremes(bad="#eeeeee")
            im = ax.imshow(grid, cmap=cmap, vmin=0.0, vmax=100.0, aspect="auto")
            ax.set_xticks(np.arange(len(opps)))
            ax.set_xticklabels(opps, rotation=20, ha="right", fontsize=8.5)
            ax.set_yticks(np.arange(len(decks)))
            ax.set_yticklabels(decks, fontsize=8.5)
            for r_i in range(len(decks)):
                for c_i in range(len(opps)):
                    if counts[r_i, c_i] > 0:
                        val = grid[r_i, c_i]
                        txt_c = "black" if 25.0 <= val <= 78.0 else "white"
                        ax.text(c_i, r_i, f"{val:.0f}%\n({counts[r_i, c_i]})",
                                ha="center", va="center", fontsize=7.5, color=txt_c)
            cbar = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.03)
            cbar.set_label("Win Rate (%)")
            y_lbl = "Candidate Deck" if summary.get("mode") == "generalist" else "Opponent Deck"
            ax.set_ylabel(y_lbl)
            ax.set_title(f"{bot_name} — {y_lbl} × Opponent Win Rate [Unofficial ELO Estimate]", fontsize=10.5)
            fig.tight_layout()
            p3 = out / "deck_heatmap.png"
            fig.savefig(p3, dpi=150)
            written.append(p3)
            figs.append(fig)

    # 4. Combined report.pdf
    if figs:
        pdf_path = out / "report.pdf"
        with PdfPages(pdf_path) as pdf:
            for f in figs:
                pdf.savefig(f)
        written.append(pdf_path)
        for f in figs:
            plt.close(f)

    return written
