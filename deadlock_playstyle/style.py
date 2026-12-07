"""Design tokens and small drawing helpers shared by every figure.

One sans-serif type family, ink colors for all text, a recessive grid on
the value axis only, no tick marks, and short left-aligned titles. The
playstyle palette was checked with a color-vision-deficiency validator
(OKLab distances under protanopia, deuteranopia and tritanopia); every
playstyle also has its own marker, so no figure relies on color alone.
"""
from __future__ import annotations

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

# Text and structure
INK = "#1F2933"        # titles, values, labels
INK_SOFT = "#52606D"   # axis labels, tick labels, notes
MUTED = "#9AA5B1"      # reference lines, de-emphasized marks
GRID = "#E4E7EB"       # gridlines and panel shading
SURFACE = "#FFFFFF"

# Data colors
SLATE = "#33505F"      # single-series data
SLATE_LIGHT = "#A9BCC8"
TEAL = "#008C9E"
TERRACOTTA = "#CB4E3A"
VIOLET = "#7650B5"
GOLD = "#DBA41E"
GREEN = "#2F9B57"
STONE = "#9AA5B1"

STYLE_COLORS = {"Fighter": TERRACOTTA, "Laner": TEAL, "Jungler": GREEN,
                "Box runner": GOLD, "Healer": VIOLET, "Typical": STONE}
STYLE_MARKERS = {"Fighter": "o", "Laner": "s", "Jungler": "^",
                 "Box runner": "D", "Healer": "P", "Typical": "X"}
STYLE_ORDER = ["Fighter", "Laner", "Jungler", "Box runner", "Healer",
               "Typical"]

# Sequential (one hue, light to dark) and diverging (two hues, neutral
# middle) color maps
SEQUENTIAL = LinearSegmentedColormap.from_list(
    "slate", ["#FFFFFF", "#DCE5EB", "#8FA9BA", "#3F6276", "#14293A"])
DIVERGING = LinearSegmentedColormap.from_list(
    "terracotta_teal", [TERRACOTTA, "#E9B4A8", "#F4F2EE", "#9FD0D7", TEAL])
# Lighter versions for map densities: the sequential ramp stops at SLATE
# instead of near-black, and the diverging one has a white, not warm,
# middle, so empty map areas stay white
MAP_SEQUENTIAL = LinearSegmentedColormap.from_list(
    "slate_light", ["#FFFFFF", "#E8EEF2", "#B4C6D1", "#6F8C9E", SLATE])
MAP_DIVERGING = LinearSegmentedColormap.from_list(
    "terracotta_teal_white",
    [TERRACOTTA, "#EBB9AE", "#FFFFFF", "#A6D5DC", TEAL])
SHAP_MAP =LinearSegmentedColormap.from_list(
    "shap", [TEAL, "#C9C3D9", TERRACOTTA])

FONTS = ["Inter 18pt", "Inter", "Helvetica Neue", "Helvetica", "Arial",
         "Liberation Sans", "DejaVu Sans"]

# Figure widths in inches: one column of text and the full text width
NARROW, WIDE = 7.2, 10.5


def use_report_style() -> None:
    """Set the matplotlib defaults shared by every figure."""
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": FONTS,
        "font.size": 9.5, "text.color": INK,
        "figure.dpi": 100, "savefig.dpi": 200,
        "figure.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "axes.facecolor": SURFACE, "axes.edgecolor": MUTED,
        "axes.linewidth": 0.8, "axes.labelcolor": INK_SOFT,
        "axes.labelsize": 9.5, "axes.titlesize": 11,
        "axes.titleweight": "semibold", "axes.titlecolor": INK,
        "axes.titlelocation": "left", "axes.titlepad": 10,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": False, "grid.color": GRID, "grid.linewidth": 0.8,
        "axes.axisbelow": True,
        "xtick.major.size": 0, "ytick.major.size": 0,
        "xtick.minor.size": 0, "ytick.minor.size": 0,
        "xtick.major.pad": 5, "ytick.major.pad": 5,
        "xtick.color": INK_SOFT, "ytick.color": INK_SOFT,
        "xtick.labelsize": 9, "ytick.labelsize": 9,
        "legend.frameon": False, "legend.fontsize": 9,
        "legend.handlelength": 1.2, "legend.columnspacing": 1.4,
        "lines.linewidth": 1.8, "lines.solid_capstyle": "round",
    })


def value_grid(ax, axis: str = "y") -> None:
    """Show light gridlines on the value axis only."""
    ax.grid(True, axis=axis)
    ax.grid(False, axis="x" if axis == "y" else "y")


def bare(ax, keep: str = "") -> None:
    """Hide the spines of ``ax`` except those named in ``keep``."""
    for side in ("left", "right", "top", "bottom"):
        ax.spines[side].set_visible(side in keep)


def title(ax, text: str, panel: str | None = None,
          sub: str | None = None, pad: float = 10) -> None:
    """Left-aligned title, with an optional panel letter and subtitle.

    ``pad`` (points) leaves room for anything drawn above the plot area,
    such as a legend.
    """
    ax.set_title(f"{panel}   {text}" if panel else text, loc="left",
                 pad=pad + (15 if sub else 0))
    if sub:
        ax.subtitle = ax.annotate(
            sub, (0, 1), xycoords="axes fraction", xytext=(0, pad + 2),
            textcoords="offset points", fontsize=8.5, color=INK_SOFT,
            va="bottom")


def align_to_labels(fig, ax) -> None:
    """Start the title, subtitle and top legend at the y-axis labels.

    Charts with long category names then read from one left edge, as in
    newspaper and agency style guides. Call it after ``tight_layout``.
    """
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    texts = [t for t in ax.get_yticklabels() + [ax.yaxis.label]
             if t.get_text() and t.get_visible()]
    if not texts:
        return
    left = min(t.get_window_extent(renderer).x0 for t in texts)
    x = ax.transAxes.inverted().transform((left, 0))[0]
    ax._left_title.set_x(x)  # the title drawn by loc="left"
    if getattr(ax, "subtitle", None) is not None:
        ax.subtitle.xy = (x, 1)
    legend = ax.get_legend()
    if legend is not None:
        anchor = legend.get_bbox_to_anchor().transformed(
            ax.transAxes.inverted())
        legend.set_bbox_to_anchor((x, anchor.y0), transform=ax.transAxes)


def note(ax, x, y, text: str, **kwargs):
    """Small annotation text in the secondary ink."""
    style = {"fontsize": 8.5, "color": INK_SOFT}
    style.update(kwargs)
    return ax.text(x, y, text, **style)


def style_handles(styles) -> list:
    """Legend handles (marker and color) for the given playstyles."""
    return [plt.Line2D([], [], ls="none", marker=STYLE_MARKERS[s], ms=6,
                       color=STYLE_COLORS[s], label=s)
            for s in STYLE_ORDER if s in set(styles)]


def top_legend(ax, handles, columns: int | None = None, y: float = 1.02):
    """A one-row legend placed above the plot area, aligned left."""
    return ax.legend(handles=handles, loc="lower left",
                     bbox_to_anchor=(0, y), ncol=columns or len(handles),
                     borderaxespad=0, handletextpad=0.4)
