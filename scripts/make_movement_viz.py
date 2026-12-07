"""Glowing movement and death visuals on a dark, map-free canvas.

Two inputs are supported:

* ``--positions``: per-player positions (``match_id``, ``hero_id``,
  ``game_time_s``, ``x``, ``y``, ``team``, ``archetype``; optional
  ``hero_id``).  Gives an all-players overview animation (fading additive
  trails that accumulate into a density trace of the map), a Laner vs
  Fighter side-by-side animation and per-archetype occupancy small
  multiples.  Several matches are overlaid on one shared game clock.
* ``--deaths``: the pipeline's ``death_sample`` (``hero_id``,
  ``archetype``, ``won``, ``t``, ``x``, ``y``).  It has no team column, so
  colors follow the archetype (first archetype amber, second blue), not
  the team.  Gives death-density small multiples and a Laner vs Fighter
  "each flash = 1 death" animation.

Team 0 is "The Amber Hand" (amber), team 1 "The Sapphire Flame" (cyan).
Callout cards come only from a JSON file or from ``--auto-callouts``
(densest cell of the data in a time window), never from typed positions.
``--make-synthetic PATH`` writes a made-up positions set for testing.
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.ndimage import gaussian_filter  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
BG = np.array([5, 7, 13]) / 255
AMBER = np.array([255, 179, 71]) / 255
CYAN = np.array([90, 200, 250]) / 255
TEAM_COLORS = {0: AMBER, 1: CYAN}
TEAM_NAMES = {0: "The Amber Hand", 1: "The Sapphire Flame"}
GRID = 420           # cells per side of the accumulation grid
TRAIL_TAU = 45.0     # trail fade time (game s)
FLASH_TAU = 9.0      # death flash fade time (game s)
WINDOWS = [(0, 120), (120, 240), (240, 360), (360, 480)]


# ------------------------------------------------------------------- data
def load_frame(path):
    """Read a Parquet file/folder or CSV into a DataFrame."""
    path = Path(path)
    if path.suffix == ".csv":
        return pd.read_csv(path)
    return pd.read_parquet(path)


def load_deaths(path):
    """Load deaths and rename to ``game_time_s`` when needed."""
    deaths = load_frame(path)
    return deaths.rename(columns={"t": "game_time_s"})


def get_labels():
    """Return hero names and archetype labels from the report helpers.

    Falls back to empty dicts (numbers are used) if the report module or
    the saved results are unavailable.
    """
    try:
        sys.path.insert(0, str(ROOT))
        from deadlock_playstyle import report
        names = report.hero_names(ROOT / "data" / "assets")
        prof = report.load_table(ROOT / "data" / "results" / "full",
                                 "archetype_profiles")
        named = report.name_archetypes(prof)
        arch = {(r.hero_id, r.archetype): r.style
                for r in named.itertuples()}
        return names, arch
    except Exception:  # noqa: BLE001 - labels are optional
        return {}, {}


def add_style(df, arch_labels):
    """Add a text ``style`` column from a text or numeric archetype."""
    out = df.copy()
    if not pd.api.types.is_numeric_dtype(out["archetype"]):
        out["style"] = out["archetype"]
    else:
        out["style"] = [arch_labels.get((h, a), f"Archetype {a}")
                        for h, a in zip(out["hero_id"], out["archetype"])]
    return out


def attach_players(deaths, pos):
    """Fill ``team``/``archetype``/``hero_id`` of deaths from positions.

    A player is a ``(match_id, hero_id)`` pair.  Deaths may lack
    ``archetype``; it is looked up in the positions table.
    """
    cols = [c for c in ("team", "archetype")
            if c in pos.columns and c not in deaths.columns]
    if not cols:
        return deaths
    who = pos.drop_duplicates(["match_id", "hero_id"])
    return deaths.merge(who[["match_id", "hero_id"] + cols],
                        on=["match_id", "hero_id"], how="left")


def flip_teams(df, flip):
    """Mirror team 1 through the origin; a no-op without a team column."""
    if not flip or "team" not in df.columns:
        return df
    out = df.copy()
    mask = out["team"] == 1
    out.loc[mask, ["x", "y"]] = -out.loc[mask, ["x", "y"]].to_numpy()
    return out


def map_bounds(x, y, pct=0.5, pad=0.04):
    """Return (xmin, xmax, ymin, ymax) from robust percentiles."""
    x0, x1 = np.percentile(x, [pct, 100 - pct])
    y0, y1 = np.percentile(y, [pct, 100 - pct])
    px, py = (x1 - x0) * pad, (y1 - y0) * pad
    return x0 - px, x1 + px, y0 - py, y1 + py


def fmt_clock(seconds):
    """Format seconds as mm:ss."""
    seconds = int(max(seconds, 0))
    return f"{seconds // 60:02d}:{seconds % 60:02d}"


def make_segments(pos, max_gap=15):
    """Turn position samples into per-player movement segments.

    Each row becomes a segment from the player's previous sample to this
    one (dropped across gaps over ``max_gap`` s).  Returns a DataFrame
    with ``t, x0, y0, x1, y1`` sorted by time.
    """
    if "alive" in pos.columns:  # hide trails while dead
        pos = pos[pos["alive"].astype(bool)]
    pos = pos.sort_values(["match_id", "hero_id", "game_time_s"])
    keys = [pos["match_id"], pos["hero_id"]]
    prev = pos.groupby(keys)[["game_time_s", "x", "y"]].shift()
    gap = pos["game_time_s"] - prev["game_time_s"]
    keep = (gap > 0) & (gap <= max_gap)
    seg = pd.DataFrame({"t": pos["game_time_s"], "x0": prev["x"],
                        "y0": prev["y"], "x1": pos["x"], "y1": pos["y"]})
    return seg[keep].sort_values("t").reset_index(drop=True)


# ---------------------------------------------------------------- layers
def cell_index(x, y, bounds):
    """Map coordinates to flat grid indices (-1 outside the map)."""
    xmin, xmax, ymin, ymax = bounds
    ix = np.floor((x - xmin) / (xmax - xmin) * GRID).astype(int)
    iy = np.floor((y - ymin) / (ymax - ymin) * GRID).astype(int)
    ok = (ix >= 0) & (ix < GRID) & (iy >= 0) & (iy < GRID)
    return np.where(ok, iy * GRID + ix, -1)


def splat(buf, idx, weight=1.0):
    """Add ``weight`` at each flat index of ``buf`` (ignoring -1)."""
    idx = idx[idx >= 0]
    if len(idx):
        buf += weight * np.bincount(idx, minlength=GRID * GRID).reshape(
            GRID, GRID)


def glow(core, sigma):
    """Return ``core`` plus a Gaussian bloom of itself."""
    return core + 0.9 * gaussian_filter(core, sigma) * sigma


class Layer:
    """One colored stream: trails, accumulated trace and death flashes."""

    def __init__(self, bounds, color, seg=None, deaths=None):
        """Store the data and zero the buffers."""
        self.bounds, self.color = bounds, np.asarray(color)
        self.seg, self.deaths = seg, deaths
        self.trail = np.zeros((GRID, GRID))
        self.trace = np.zeros((GRID, GRID))
        self.flash = np.zeros((GRID, GRID))
        self.n_deaths = 0
        self.ref = self._reference()

    def _reference(self):
        """Pick the trace scale from the full-match density (p99)."""
        buf = np.zeros((GRID, GRID))
        if self.seg is not None and len(self.seg):
            splat(buf, cell_index(self.seg["x1"].to_numpy(),
                                  self.seg["y1"].to_numpy(), self.bounds))
        if self.deaths is not None and len(self.deaths):
            splat(buf, cell_index(self.deaths["x"].to_numpy(),
                                  self.deaths["y"].to_numpy(), self.bounds))
        return max(np.percentile(buf[buf > 0], 99), 1) if buf.any() else 1

    def advance(self, t0, t1):
        """Fade the buffers by ``t1 - t0`` and add what happened in it."""
        self.trail *= np.exp(-(t1 - t0) / TRAIL_TAU)
        self.flash *= np.exp(-(t1 - t0) / FLASH_TAU)
        if self.seg is not None:
            s = self.seg[(self.seg["t"] > t0) & (self.seg["t"] <= t1)]
            for k in np.linspace(0, 1, 6):  # interpolate along each move
                x = s["x0"].to_numpy() * (1 - k) + s["x1"].to_numpy() * k
                y = s["y0"].to_numpy() * (1 - k) + s["y1"].to_numpy() * k
                idx = cell_index(x, y, self.bounds)
                splat(self.trail, idx, 1 / 6)
                splat(self.trace, idx, 1 / 6)
        if self.deaths is not None:
            d = self.deaths[(self.deaths["game_time_s"] > t0)
                            & (self.deaths["game_time_s"] <= t1)]
            idx = cell_index(d["x"].to_numpy(), d["y"].to_numpy(),
                             self.bounds)
            splat(self.flash, idx, 1.0)
            splat(self.trace, idx, 1.0)
            self.n_deaths += int((idx >= 0).sum())

    def rgb(self):
        """Return the layer's glowing RGB contribution."""
        dens = np.log1p(self.trace / self.ref * 4) / np.log1p(4)
        core = 1 - np.exp(-(0.8 * self.trail + 0.5 * dens))
        out = glow(core, 2.0)[..., None] * self.color * 0.55
        flash = np.minimum(gaussian_filter(self.flash, 2.5) * 60, 4)
        hot = 0.5 * self.color + 0.5
        return out + flash[..., None] * hot


def compose(layers):
    """Add the layers on the dark background (additive blending)."""
    img = np.broadcast_to(BG, (GRID, GRID, 3)).copy()
    for layer in layers:
        img += layer.rgb()
    # soft white-hot shoulder where traffic is densest
    img += np.clip(img - 0.85, 0, None) * 0.5
    return np.clip(img, 0, 1)


# ------------------------------------------------------------ small mult.
def hist_counts(df, bounds):
    """Count points per grid cell for a DataFrame with x and y."""
    buf = np.zeros((GRID, GRID))
    splat(buf, cell_index(df["x"].to_numpy(), df["y"].to_numpy(), bounds))
    return buf


def density_rgb(counts_colors, vmax):
    """Log-scaled, glowing additive image from (counts, color) pairs."""
    img = np.broadcast_to(BG, (GRID, GRID, 3)).copy()
    for counts, color in counts_colors:
        core = np.log1p(counts) / np.log1p(vmax)
        img += glow(np.clip(core, 0, 1.5), 1.5)[..., None] * color * 0.5
    return np.clip(img, 0, 1)


def small_multiples(rows, windows, bounds, path, title, dpi=110):
    """Draw rows of density maps over time windows and save a PNG.

    ``rows`` is a list of ``(label, [(df, color), ...], time_col)``;
    each df holds ``x``, ``y`` and ``game_time_s``.  ``windows`` is a list
    of (start_s, end_s) or ``None`` for the whole match as one column.
    """
    windows = windows or [(0, np.inf)]
    cells = {}
    for r, (_, groups, _) in enumerate(rows):
        for c, (a, b) in enumerate(windows):
            cells[r, c] = [(hist_counts(df[(df["game_time_s"] >= a)
                                           & (df["game_time_s"] < b)],
                                        bounds), col) for df, col in groups]
    vmax = max(np.percentile(h[h > 0], 90) if h.any() else 1
               for v in cells.values() for h, _ in v)
    xmin, xmax, ymin, ymax = bounds
    aspect = (ymax - ymin) / (xmax - xmin)
    fig, axes = plt.subplots(len(rows), len(windows), squeeze=False,
                             figsize=(2.6 * len(windows),
                                      2.6 * aspect * len(rows) + 0.9),
                             facecolor=BG)
    for (r, c), ax in np.ndenumerate(axes):
        ax.imshow(density_rgb(cells[r, c], vmax), origin="lower",
                  extent=bounds, aspect="equal")
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
        if r == 0 and windows[c][1] != np.inf:
            ax.set_title(f"{windows[c][0] // 60}-{windows[c][1] // 60} min",
                         color="w", fontsize=9)
        if c == 0:
            ax.set_ylabel(rows[r][0], color="w", fontsize=8)
    import textwrap
    # wrap long titles so narrow (one-column) grids don't cut them off
    width = max(28, int(fig.get_figwidth() * 11))
    fig.suptitle(textwrap.fill(title, width), color="w", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(path, dpi=dpi, facecolor=BG)
    plt.close(fig)


# -------------------------------------------------------------- animation
class Scene:
    """A figure with one or more panels drawn from ``Layer`` stacks."""

    def __init__(self, panels, bounds, title, speed, dpi, callouts=()):
        """Create the figure; ``panels`` is a list of (title, layers)."""
        self.panels, self.bounds, self.speed = panels, bounds, speed
        self.callouts = list(callouts)
        n = len(panels)
        xmin, xmax, ymin, ymax = bounds
        aspect = (ymax - ymin) / (xmax - xmin)
        w = 5.0 * n + 0.4
        h = 5.0 * aspect + 1.0
        self.fig = plt.figure(figsize=(w, h), dpi=dpi, facecolor=BG)
        self.images, self.counters, self.axes = [], [], []
        for i, (ptitle, layers) in enumerate(panels):
            ax = self.fig.add_axes([0.02 + i * 0.98 / n, 0.03,
                                    0.94 / n, 1 - 1.0 / h - 0.03])
            ax.set_axis_off()
            ax.set_facecolor(BG)
            self.images.append(ax.imshow(
                compose(layers), origin="lower", extent=bounds,
                aspect="equal", interpolation="bilinear"))
            ax.set_title(ptitle, color="w", fontsize=9, pad=3)
            self.counters.append(ax.text(
                0.02, 0.02, "", transform=ax.transAxes, color="#dddddd",
                fontsize=9, family="monospace"))
            self.axes.append(ax)
        self.fig.text(0.02, 1 - 0.3 / h, title, color="w", fontsize=10,
                      weight="bold", va="center")
        self.clock = self.fig.text(0.98, 1 - 0.28 / h, "", color="w",
                                   fontsize=12, family="monospace",
                                   ha="right", va="center")
        self.badge = self.fig.text(
            0.98, 1 - 0.58 / h, f"{speed:.0f}x SPEED", color="#ffd9a0",
            fontsize=8, ha="right", va="center", family="monospace",
            bbox=dict(boxstyle="round,pad=0.25", fc="#1b1408",
                      ec="#ffb347", lw=0.8))
        self.cards = []

    def draw(self, t):
        """Update the artists for game time ``t`` and return an RGB frame."""
        for im, (_, layers), cnt in zip(self.images, self.panels,
                                        self.counters):
            im.set_data(compose(layers))
            if any(layer.deaths is not None for layer in layers):
                cnt.set_text(f"deaths: {sum(ly.n_deaths for ly in layers)}")
        self.clock.set_text(f"MATCH TIME {fmt_clock(t)}")
        for card in self.cards:
            card.remove()
        self.cards = []
        for c in self.callouts:
            if c["t"] <= t < c["t"] + c.get("duration", 90):
                self.cards.append(self.axes[0].annotate(
                    c["text"], (c["x"], c["y"]), xytext=(0.5, 0.92),
                    textcoords="axes fraction", color="w", fontsize=7,
                    ha="center", va="top",
                    arrowprops=dict(arrowstyle="-", color="#ffd9a0",
                                    lw=0.8),
                    bbox=dict(boxstyle="round,pad=0.3", fc="#10131c",
                              ec="#ffd9a0", lw=0.8)))
        self.fig.canvas.draw()
        return np.asarray(self.fig.canvas.buffer_rgba())[..., :3].copy()


def write_mp4(path, frames, fps):
    """Encode RGB frames to H.264 with the ffmpeg binary (no plugin needed).

    imageio's mp4 writer needs the imageio-ffmpeg package, which is often
    missing and then silently picks a TIFF writer; the CLI avoids that.
    """
    import shutil
    import subprocess

    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        import imageio
        imageio.mimsave(path, frames, fps=fps, codec="libx264", quality=6,
                        macro_block_size=1)
        return
    h, w = frames[0].shape[:2]
    cmd = [ffmpeg, "-y", "-loglevel", "error", "-f", "rawvideo",
           "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(fps), "-i", "-",
           "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23",
           str(path)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for frame in frames:
        proc.stdin.write(np.ascontiguousarray(frame[..., :3]).tobytes())
    proc.stdin.close()
    if proc.wait() != 0:
        raise RuntimeError("ffmpeg failed to encode " + str(path))


def run_scene(scene, t_end, fps, speed, max_frames, out_base, formats):
    """Step ``scene`` through game time and write MP4/GIF/PNG files.

    ``png`` writes a still of the last frame (the full trails).

    The speed is raised if needed so the clip has at most ``max_frames``
    frames; the badge shows the speed actually used.  Returns the paths.
    """
    import imageio
    speed = max(speed, t_end * fps / max_frames)
    scene.badge.set_text(f"{speed:.0f}x SPEED")
    step = speed / fps
    frames, t = [], 0.0
    while t < t_end:
        for _, layers in scene.panels:
            for layer in layers:
                layer.advance(t, t + step)
        t += step
        frames.append(scene.draw(t))
    h, w = frames[0].shape[:2]
    frames = [f[:h // 2 * 2, :w // 2 * 2] for f in frames]
    paths = []
    for fmt in formats:
        path = Path(f"{out_base}.{fmt}")
        if fmt == "mp4":
            write_mp4(path, frames, fps)
        elif fmt == "png":
            imageio.imwrite(path, frames[-1])
        else:
            skip = max(1, -(-len(frames) // 150))  # <= 150 GIF frames
            small = [f[::2, ::2] for f in frames[::skip]]  # half size
            imageio.mimsave(path, small, duration=1000 * skip / fps,
                            loop=0, palettesize=32)
        paths.append(path)
    plt.close(scene.fig)
    return paths


# --------------------------------------------------------------- callouts
def derive_callouts(df, windows, label, bounds):
    """Make one card per window at the densest cell of ``df``.

    Position and time come from the data: the cell with the most points
    in the window and the window's median time of points in that cell.
    """
    cards = []
    for a, b in windows:
        sub = df[(df["game_time_s"] >= a) & (df["game_time_s"] < b)]
        idx = cell_index(sub["x"].to_numpy(), sub["y"].to_numpy(), bounds)
        sub = sub[idx >= 0]
        idx = idx[idx >= 0]
        if not len(sub):
            continue
        top = np.bincount(idx).argmax()
        hit = sub[idx == top]
        cards.append({"t": float(a), "duration": float(b - a),
                      "x": float(hit["x"].median()),
                      "y": float(hit["y"].median()),
                      "text": f"{label} hot spot {a // 60}-{b // 60} min: "
                              f"{len(hit)} pts"})
    return cards


def load_callouts(path):
    """Read callout cards (``t, x, y, text[, duration]``) from JSON."""
    return json.loads(Path(path).read_text()) if path else []


# -------------------------------------------------------------- synthetic
def synthetic_positions(n_matches=4, minutes=30, seed=7):
    """Build a made-up positions set: 3 lanes, jungle roamers, bases.

    Players get random deaths followed by a respawn at their base.
    Returns ``(positions, deaths, archetypes)`` in the schema of
    ``fetch_replays.py``; ``archetypes`` is keyed by (match_id, hero_id).
    """
    rng = np.random.default_rng(seed)
    base = {0: np.array([-8000., -8000.]), 1: np.array([8000., 8000.])}
    lanes = [np.array(p, float) for p in (
        [[-8000, -8000], [-8500, 0], [-8000, 8000], [0, 8500], [8000, 8000]],
        [[-8000, -8000], [0, 0], [8000, 8000]],
        [[-8000, -8000], [0, -8500], [8000, -8000], [8500, 0],
         [8000, 8000]])]
    camps = rng.uniform(-5500, 5500, (14, 2))
    secs = np.arange(0, minutes * 60)
    rows, deaths, arch = [], [], []
    for m in range(n_matches):
        for team in (0, 1):
            for slot in range(6):
                lane = slot % 3
                style = ("Laner", "Laner", "Laner", "Fighter", "Fighter",
                         "Roamer")[slot]
                if slot == 0 and m % 2:  # hero 15 swaps style per match
                    style = "Fighter"
                hero = 15 + slot + 10 * team
                pts = lanes[lane]
                seg = np.r_[0, np.cumsum(np.hypot(*np.diff(pts, axis=0).T))]
                phase = rng.uniform(0, 6.3)
                wob = 0.1 * np.sin(secs / 110 + phase)
                u = np.clip((0.36 if team == 0 else 0.64) + wob
                            + 0.01 * rng.standard_normal(len(secs)).cumsum()
                            / 8, 0.05, 0.95)
                if style == "Fighter":  # fights drift to the lane middle
                    u = np.clip(0.5 + (u - 0.5) * 0.4, 0, 1)
                s = u * seg[-1]
                xy = np.c_[np.interp(s, seg, pts[:, 0]),
                           np.interp(s, seg, pts[:, 1])]
                if style == "Roamer":  # random walk between jungle camps
                    cur, tgt = camps[rng.integers(14)].copy(), camps[0]
                    for i in range(len(secs)):
                        if np.hypot(*(tgt - cur)) < 150:
                            tgt = camps[rng.integers(14)]
                        cur = cur + (tgt - cur) / np.hypot(*(tgt - cur)) \
                            * 260
                        xy[i] = cur
                xy = xy + rng.normal(0, 120, xy.shape)
                ramp = np.clip(secs / 90, 0, 1)[:, None]  # leave the base
                xy = base[team] * (1 - ramp) + xy * ramp
                # deaths: rate rises over the match; respawn at base
                n_d = rng.poisson(2 + 0.2 * minutes
                                  * (1.4 if style == "Fighter" else 1))
                alive = np.ones(len(secs), bool)
                for td in np.sort(rng.integers(120, len(secs) - 60, n_d)):
                    deaths.append((m, hero, team, float(td), *xy[td],
                                   int(rng.integers(15, 37))))
                    end = min(td + 20 + td // 90, len(secs))
                    xy[td:end] = base[team]
                    alive[td:end] = False
                arch.append((m, hero, style))
                rows.append(pd.DataFrame({
                    "match_id": m, "hero_id": hero, "team": team,
                    "start_lane": lane, "game_time_s": secs,
                    "x": xy[:, 0], "y": xy[:, 1], "alive": alive}))
    pos = pd.concat(rows, ignore_index=True)
    dth = pd.DataFrame(deaths, columns=[
        "match_id", "hero_id", "team", "game_time_s", "x", "y",
        "attacker_hero_id"])
    arch = pd.DataFrame(arch, columns=["match_id", "hero_id", "archetype"])
    return pos, dth, arch


# -------------------------------------------------------------------- cli
def style_color(i):
    """Return the amber/cyan color for the first/second style."""
    return (AMBER, CYAN)[i % 2]


def deaths_outputs(args, names, arch_labels):
    """Write the deaths-only small multiples and the flash animation."""
    out = Path(args.out)
    deaths = add_style(load_deaths(args.deaths), arch_labels)
    deaths = flip_teams(deaths, args.flip)
    bounds = map_bounds(deaths["x"], deaths["y"])
    count = deaths.groupby("hero_id").size()
    pairs = [h for h in count.sort_values(ascending=False).index
             if {"Laner", "Fighter"} <= set(
                 deaths.loc[deaths["hero_id"] == h, "style"])]
    hero = args.hero or pairs[0]
    heroes = [hero] + [h for h in pairs if h != hero][:1]
    hname = lambda h: names.get(h, f"Hero {h}")  # noqa: E731
    rows = []
    for h in heroes:
        sub = deaths[deaths["hero_id"] == h]
        for a, g in sub.groupby("archetype"):
            if len(g) < 5000:
                continue
            style = g["style"].iloc[0]
            rows.append((f"{hname(h)}\n{style} ({a})",
                         [(g, style_color(0 if style == "Laner" else 1))]))
    rows = [(lab, grp, None) for lab, grp in rows]
    small_multiples(rows, WINDOWS, bounds, out / "fig16_deaths_windows.png",
                    "Where deaths happen, by archetype and time "
                    "(sampled deaths; color = archetype)")
    pooled = []
    for style, g in deaths.groupby("style"):
        pooled.append((style, [(g, style_color(0 if style == "Laner"
                                               else 1))], None))
    small_multiples(pooled, None, bounds, out / "fig16_deaths_pooled.png",
                    "Deaths per archetype, all sampled heroes, full match")
    sub = deaths[deaths["hero_id"] == hero]
    layers = []
    for i, style in enumerate(("Laner", "Fighter")):
        d = sub[sub["style"] == style]
        d = d[d["game_time_s"] <= args.minutes * 60]
        layers.append((f"{style}: each flash = 1 death",
                       [Layer(bounds, style_color(i), deaths=d)]))
    cards = load_callouts(args.callouts)
    if args.auto_callouts:
        cards += derive_callouts(sub, WINDOWS[1:3], hname(hero), bounds)
    scene = Scene(layers, bounds, f"{hname(hero)} deaths (color = "
                  f"archetype)", args.speed, args.dpi, cards)
    return run_scene(scene, args.minutes * 60, args.fps, args.speed,
                     args.max_frames, out / "fig16_deaths_anim",
                     args.format)


def positions_outputs(args, names, arch_labels):
    """Write overview, Laner-vs-Fighter animations and occupancy PNG."""
    out = Path(args.out)
    pos = load_frame(args.positions)
    if "archetype" not in pos.columns:  # real positions: join archetypes
        if not args.player_archetypes:
            pos["archetype"] = "All"
        else:
            arch = load_frame(args.player_archetypes).rename(
                columns={"shared_archetype": "archetype"})
            pos = pos.merge(arch[["match_id", "hero_id", "archetype"]],
                            on=["match_id", "hero_id"], how="left")
    deaths = None
    if args.position_deaths:
        deaths = attach_players(load_frame(args.position_deaths), pos)
        deaths = flip_teams(add_style(deaths, arch_labels), args.flip)
    pos = flip_teams(add_style(pos, arch_labels), args.flip)
    pos = pos[pos["game_time_s"] <= args.minutes * 60]
    bounds = map_bounds(pos["x"], pos["y"])
    hero = args.hero
    if hero is None and "hero_id" in pos:
        hero = pos["hero_id"].mode()[0]
    hname = names.get(hero, "") if hero is not None else ""

    def layers_for(p, d):
        """Build one amber and one cyan layer from positions and deaths."""
        res = []
        for team in (0, 1):
            seg = make_segments(p[p["team"] == team])
            dd = None if d is None else d[d["team"] == team]
            res.append(Layer(bounds, TEAM_COLORS[team], seg, dd))
        return res

    cards = load_callouts(args.callouts)
    if args.auto_callouts:
        cards += derive_callouts(pos, WINDOWS[1:3], "Traffic", bounds)
    t_end = float(pos["game_time_s"].max())
    made = []
    title = "Amber Hand vs Sapphire Flame"
    scene = Scene([("all players", layers_for(pos, deaths))], bounds,
                  title, args.speed, args.dpi, cards)
    made += run_scene(scene, t_end, args.fps, args.speed, args.max_frames,
                      out / "fig21_trails", [*args.format, "png"])
    one = pos[pos["hero_id"] == hero] if "hero_id" in pos else pos
    if {"Laner", "Fighter"} <= set(one["style"]):  # needs archetypes
        panels = []
        for style in ("Laner", "Fighter"):
            p = one[one["style"] == style]
            d = None if deaths is None else deaths[
                deaths["style"] == style]
            panels.append((f"{hname} {style}".strip(), layers_for(p, d)))
        scene = Scene(panels, bounds, "Laner vs Fighter", args.speed,
                      args.dpi, [])
        made += run_scene(scene, t_end, args.fps, args.speed, args.max_frames,
                          out / "fig21_laner_vs_fighter", args.format)
    rows = []
    for style, g in pos.groupby("style"):
        # too few replay players for a readable map (e.g. rare Healers)
        if g[["match_id", "hero_id"]].drop_duplicates().shape[0] < 50:
            continue
        rows.append((style, [(g[g["team"] == t], TEAM_COLORS[t])
                             for t in (0, 1)], None))
    path = out / "fig21_occupancy.png"
    small_multiples(rows, WINDOWS, bounds, path,
                    "Occupancy by archetype (amber = team 0, blue = team 1)")
    return made + [path]


def parse_args():
    """Parse the command line."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--deaths", help="death_sample Parquet folder")
    ap.add_argument("--positions", help="positions Parquet/CSV")
    ap.add_argument("--position-deaths", help="optional deaths Parquet/CSV "
                    "with team, for flashes over positions")
    ap.add_argument("--player-archetypes", help="Parquet/CSV with match_id,"
                    " hero_id, archetype (or shared_archetype)")
    ap.add_argument("--out", default=str(ROOT / "figures"))
    ap.add_argument("--hero", type=int, help="hero_id for Laner vs Fighter")
    ap.add_argument("--speed", type=float, default=40, help="game s per s")
    ap.add_argument("--fps", type=int, default=20)
    ap.add_argument("--max-frames", type=int, default=900)
    ap.add_argument("--dpi", type=int, default=90)
    ap.add_argument("--minutes", type=float, default=30)
    ap.add_argument("--format", nargs="+", default=["mp4"],
                    choices=["mp4", "gif"])
    ap.add_argument("--flip", action="store_true",
                    help="mirror team 1 (no-op without a team column)")
    ap.add_argument("--callouts", help="JSON list of t, x, y, text cards")
    ap.add_argument("--auto-callouts", action="store_true",
                    help="cards at the densest data cell per window")
    ap.add_argument("--make-synthetic", metavar="DIR",
                    help="write synthetic positions.parquet/deaths.parquet")
    return ap.parse_args()


def main():
    """Run the requested outputs and print the files written."""
    args = parse_args()
    if args.make_synthetic:
        pos, dth, arch = synthetic_positions()
        d = Path(args.make_synthetic)
        d.mkdir(parents=True, exist_ok=True)
        pos.to_parquet(d / "positions.parquet")
        dth.to_parquet(d / "deaths.parquet")
        arch.to_parquet(d / "archetypes.parquet")
        print("wrote", d)
        return
    Path(args.out).mkdir(parents=True, exist_ok=True)
    names, arch_labels = get_labels()
    made = []
    if args.positions:
        made += positions_outputs(args, names, arch_labels)
    if args.deaths:
        made += deaths_outputs(args, names, arch_labels)
    made += [Path(args.out) / f for f in (
        "fig16_deaths_windows.png", "fig16_deaths_pooled.png")
        if args.deaths]
    for path in dict.fromkeys(made):
        print(f"{path}  {path.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
