"""Compare the final tilted and transported distributions on a common spatial scale."""
import base64
import json
from io import StringIO
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from contourpy import contour_generator
from matplotlib.collections import LineCollection
from matplotlib.path import Path as Outline
from matplotlib.patches import ConnectionPatch, PathPatch, Polygon
from matplotlib.transforms import Affine2D
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.special import xlogy

from analysis import grid
from conditions import old_paths
from dataset import segment_geometry, trees
from engine import Mixture
from spatial_conditions import read_model

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
FIGURES = ROOT / "figures"
TARGET_SIGMA = 0.01
BANDWIDTH = 0.04
BOUND = 1.8
SIDE = 720
WEIGHTS = np.arange(1, 17)
PURPLE = "#7954a3"
GREEN = "#216653"
INK = "#26382e"
SELECTED = "#b75424"
OTHER = "#63736a"
HATCH_INK = "#4b4b46"


def read_json(name):
    return json.loads((DATA / name).read_text())


def probability(values):
    return values / values.sum()


def effective_area(mass, pitch):
    # Equal-area quadrature of exp(-integral f log f), in square plot units.
    return pitch**2 * np.exp(-xlogy(mass, mass).sum())


def endpoint_kde(points, axis, pitch):
    """Evaluate the bandwidth-0.04 Gaussian at the saved coordinates, without binning them."""
    mass = np.zeros((len(axis), len(axis)))
    radius = 8 * BANDWIDTH
    for x, y in points:
        ix = slice(*np.searchsorted(axis, [x - radius, x + radius]))
        iy = slice(*np.searchsorted(axis, [y - radius, y + radius]))
        kx = np.exp(-0.5 * ((axis[ix] - x) / BANDWIDTH)**2)
        ky = np.exp(-0.5 * ((axis[iy] - y) / BANDWIDTH)**2)
        mass[iy, ix] += np.outer(ky, kx)
    # Check the integration window before normalizing, to catch cropped kernels.
    np.testing.assert_allclose(mass.sum() * pitch**2 / (2 * np.pi * BANDWIDTH**2 * len(points)), 1, atol=1e-7)
    return probability(mass)


def hdr_thresholds(mass, fractions):
    ranked = np.sort(mass.ravel())[::-1]
    return ranked[np.searchsorted(np.cumsum(ranked), fractions)]


def save_figure(fig, filename):
    output = StringIO()
    font_dir = ROOT / "vendor"
    has_text = any(text.get_text() for text in fig.findobj(matplotlib.text.Text))
    metadata = {"Date": None}
    if has_text:
        metadata["Rights"] = (font_dir / "dm-sans.LICENSE").read_text()
    fig.savefig(output, format="svg", transparent=True, metadata=metadata)
    plt.close(fig)
    svg = output.getvalue()
    if has_text:
        # SVG images have their own font context, including when downloaded.
        woff = base64.b64encode((font_dir / "dm-sans.woff2").read_bytes()).decode("ascii")
        font_css = (f"@font-face{{font-family:'DM Sans';src:url(data:font/woff2;base64,{woff}) "
                    "format('woff2');font-weight:100 1000}text{font-family:'DM Sans',sans-serif!important}")
        svg = svg.replace("</style>", font_css + "</style>", 1)
    (FIGURES / filename).write_text(svg)


def center_band_field(axis, skeleton, radii):
    # Union of the simulator's round-ended center bands at the target noise.
    field = np.full((len(axis), len(axis)), -1.0)
    pitch = axis[1] - axis[0]
    for (start, end), radius in zip(skeleton, radii):
        lo = np.minimum(start, end) - radius - 2 * pitch
        hi = np.maximum(start, end) + radius + 2 * pitch
        ix = slice(*np.searchsorted(axis, [lo[0], hi[0]]))
        iy = slice(*np.searchsorted(axis, [lo[1], hi[1]]))
        x, y = np.meshgrid(axis[ix] - start[0], axis[iy] - start[1])
        dx, dy = end - start
        t = np.clip((x * dx + y * dy) / (dx * dx + dy * dy), 0, 1)
        signed = 1 - np.hypot(x - t * dx, y - t * dy) / radius
        np.maximum(field[iy, ix], signed, out=field[iy, ix])
    return field


def selection_paths(axis, origins, band_field):
    masses = [probability(pdf).reshape(len(axis), len(axis)) for pdf in origins]
    levels = [hdr_thresholds(mass, [0.95, 0.80, 0.50]) for mass in masses]
    outer = np.maximum(*(mass / thresholds[0] - 1 for mass, thresholds in zip(masses, levels)))
    layers = []

    def add_layer(field, fill, edge):
        points, codes = contour_generator(x=axis, y=axis, z=field, fill_type="OuterCode").filled(0, np.inf)
        path = Outline.make_compound_path(*(Outline(p, c) for p, c in zip(points, codes)))
        layers.append((path, fill, edge))

    # Broad pale edges and darker inner levels mirror the condition picker thumbnails.
    for index, fills, edge in [(1, ["#e6eae2", "#d4dbd1", "#bdc9bd"], "#8e9c90"),
                               (0, ["#efdcc9", "#e1b899", "#ca9068"], "#aa7557")]:
        for level, fill in enumerate(fills):
            field = masses[index] / levels[index][level] - 1
            if band_field is not None:
                if level == 0:
                    field = outer
                if index == 0:
                    field = np.minimum(field, band_field)
            add_layer(field, fill, edge)
    return layers


def plot_slice(ax, distance, densities, show_other, density_ceiling):
    selected, other = densities
    ax.axvline(0, color="#acaaa1", linewidth=0.8, linestyle=":")
    ax.fill_between(distance, np.minimum(selected, other), facecolor="none", edgecolor=HATCH_INK,
                    hatch="/////", linewidth=0)
    center_marker = dict(marker="o", markevery=[np.argmin(np.abs(distance))], ms=3.5, mfc="white")
    ax.plot(distance, selected, color=SELECTED, linewidth=1.8, **center_marker)
    # Tree B peaks below 2e-60 on this slice. Its baseline would look like a second axis.
    if show_other:
        ax.plot(distance, other, color=OTHER, linewidth=1.8, **center_marker)
    ax.set(xlim=(distance[0], distance[-1]), ylim=(0, density_ceiling), xticks=[distance[0], 0, distance[-1]])
    ax.set_xlabel("Distance from branch center", fontsize=10, color=INK)
    ax.set_ylabel("Density", fontsize=10, color=INK)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#a2aea3")
    ax.tick_params(labelsize=9, colors="#536357", length=2)


def plot_tilt_factor(ax, factors):
    ax.set_title("At the marked center", fontsize=10, color=INK, pad=8)
    ax.set(xlim=(1, 16), ylim=(0, 1.1), xticks=[1, 4, 8, 12, 16], yticks=[0, 0.5, 1],
           yticklabels=["0", "0.5", "1"])
    ax.set_xlabel("Guidance strength  w", fontsize=10, color=INK)
    ax.set_ylabel(r"$\Pr(C\mid X_0=x)^w$", fontsize=10, color=INK)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#a2aea3")
    ax.tick_params(labelsize=9, colors="#536357", length=2)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#dadfd7", linewidth=0.7)
    ax.plot(WEIGHTS, factors, color=INK, linewidth=1.8, marker="o", markevery=[0, -1],
            markersize=4, markerfacecolor="white", clip_on=False)
    near_top = factors[-1] > 0.9
    ax.annotate(f"≈ {factors[-1]:.2g}", (WEIGHTS[-1], factors[-1]),
                xytext=(0, -7 if near_top else 7), textcoords="offset points",
                ha="right", va="top" if near_top else "bottom", fontsize=10, color=INK)


def draw_section(tree_ax, graph_ax, paths, cut, distance, pdfs, show_other, ceiling, stacked=False):
    # Rotate an exact copy of the mapped geometry into the coordinate frame of the cut.
    mid = cut[len(cut) // 2]
    direction = (cut[-1] - cut[0]) / (distance[-1] - distance[0])
    along = np.array([-direction[1], direction[0]])
    to_local = Affine2D.from_values(direction[0], along[0], direction[1], along[1],
                                    -(direction @ mid), -(along @ mid))
    plot_slice(graph_ax, distance, pdfs, show_other, ceiling)
    strip_height = 0.26
    zoom = graph_ax.inset_axes([0, 1.18, 1, strip_height])
    zoom.set(xlim=(distance[0], distance[-1]), xticks=[], yticks=[])
    # Equal spatial scales in the enlargement; the marked box has exactly its aspect ratio.
    fig = graph_ax.figure
    pos = graph_ax.get_position()
    extent = distance[-1] * (strip_height * pos.height * fig.get_figheight()) / (pos.width * fig.get_figwidth())
    zoom.set_ylim(-extent, extent)
    for ax, transform, lw in ((tree_ax, tree_ax.transData, 0.35), (zoom, to_local + zoom.transData, 0.65)):
        for path, fill, edge in paths:
            ax.add_patch(PathPatch(path, facecolor=fill, edgecolor=edge, linewidth=lw * 0.75, transform=transform))
    tree_ax.set(aspect="equal", xlim=(-1.54, 1.54), ylim=(-1.55, 1.55))
    tree_ax.set_axis_off()
    corners = np.array([cut[0] - extent * along, cut[-1] - extent * along,
                        cut[-1] + extent * along, cut[0] + extent * along])
    tree_ax.add_patch(Polygon(corners, facecolor="none", edgecolor="white", linewidth=3))
    tree_ax.add_patch(Polygon(corners, facecolor="none", edgecolor=INK, linewidth=1.25))
    tree_ax.plot(*cut.T, color=INK, linewidth=0.9)
    for spine in zoom.spines.values():
        spine.set_color(OTHER)
    for corner, target in ([(0, (0, 1)), (1, (1, 1))] if stacked else [(1, (0, 0)), (2, (0, 1))]):
        fig.add_artist(ConnectionPatch(corners[corner], target, tree_ax.transData, zoom.transAxes,
                                      color="#929d90", linewidth=0.75, zorder=0.6))
    zoom.axhline(0, color=INK, linewidth=1, linestyle="--")
    zoom.plot([0], [0], "o", ms=4, mfc="white", mec=INK)
    zoom.set_title("Marked cut, enlarged", fontsize=10, color=INK, pad=4)
    fig.add_artist(ConnectionPatch((0, -extent), (0, ceiling), zoom.transData, graph_ax.transData,
                                  color=OTHER, linewidth=0.8, linestyle=":"))


def save_section(slug, title, paths, cut, distance, pdfs, show_other, ceiling, stacked):
    if stacked:
        fig = plt.figure(figsize=(3.4, 3.3))
        tree_ax = fig.add_axes([0.10, 0.62, 0.80, 0.29])
        graph_ax = fig.add_axes([0.15, 0.14, 0.80, 0.24])
    else:
        fig = plt.figure(figsize=(6.25, 2.55))
        tree_ax = fig.add_axes([0.01, 0.04, 0.40, 0.83])
        graph_ax = fig.add_axes([0.54, 0.19, 0.42, 0.43])
    tree_ax.set_title(title, fontsize=10, color=INK)
    draw_section(tree_ax, graph_ax, paths, cut, distance, pdfs, show_other, ceiling, stacked)
    suffix = "-mobile" if stacked else ""
    save_figure(fig, f"diversity-{slug}-slice{suffix}.svg")


def plot_map(ax, axis, skeleton, densities, branch_outline):
    tilt, empirical, points = densities
    tilt_levels = hdr_thresholds(tilt, [0.90, 0.50])
    ax.set_aspect("equal")
    if branch_outline is not None:
        ax.add_patch(PathPatch(branch_outline, facecolor="#e1e6dd", edgecolor="#c8d1c6",
                               linewidth=0.25, zorder=0))
    ax.add_collection(LineCollection(skeleton, colors="#c2c9bf", linewidths=0.8, zorder=0))
    # On a centerline hundreds of endpoints can cover the entire band. Keep
    # their positions visible through the fill and draw the boundaries last.
    centerlines = branch_outline is not None
    ax.scatter(*points.T, s=1.8, color=GREEN, alpha=0.52, linewidths=0,
               zorder=1 if centerlines else 3)
    ax.contourf(axis, axis, tilt, levels=[*tilt_levels, tilt.max()],
                colors=["#ccbada", "#a285be"] if centerlines else ["#e3d8ed", "#bba4cf"],
                alpha=0.65 if centerlines else 1, zorder=1.5)
    ax.contour(axis, axis, tilt, levels=tilt_levels, colors=PURPLE, linewidths=0.65, zorder=2.3)
    ax.contour(axis, axis, empirical, levels=hdr_thresholds(empirical, [0.90]), colors=GREEN,
               linewidths=0.9, linestyles="dashed")
    ax.set(xlim=(-1.60, 1.60), ylim=(-1.58, 1.58))
    ax.set_axis_off()


def plot_trend(ax, areas):
    ax.spines[["left", "top", "right"]].set_visible(False)
    ax.spines["bottom"].set_color("#a2aea3")
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#dadfd7", linewidth=0.7)
    ax.tick_params(length=0, pad=4, colors="#4c5c50", labelsize=10)
    ax.set(xlim=(1, 16.2), ylim=(0, 1.85), xticks=[1, 4, 8, 12, 16], yticks=[0, 0.5, 1, 1.5])
    ax.set_xlabel("Guidance strength  w", color=INK, fontsize=11, labelpad=6)
    ax.set_ylabel("Diversity", color=INK, fontsize=11)
    for values, color, name, style in zip(areas.T, [PURPLE, GREEN], ["Tilt", "CFG"], ["-", "--"]):
        ax.plot(WEIGHTS, values, color=color, linewidth=1.8, linestyle=style)
        ax.plot([1, 16], values[[0, -1]], "o", color=color, markersize=3.5, clip_on=False)
        ax.annotate(f"{name} {values[-1]:.2f}", (16, values[-1]), (6, 0),
                    textcoords="offset points", va="center", color=color, fontsize=10, fontweight="bold")


def smooth_mass(mass, pitch):
    blurred = gaussian_filter(mass, BANDWIDTH / pitch, mode="constant", truncate=8)
    np.testing.assert_allclose(blurred.sum(), 1, atol=1e-7)
    return probability(blurred)


def measure(key, profile, log_base, posterior, log_conditional, axis, pitch, manifest):
    side = len(axis)
    # Equal class priors in both examples. Compare conditional PDFs before display smoothing.
    base = np.exp(log_base)
    origins = (2 * base * posterior, 2 * base * (1 - posterior))
    overlap = np.minimum(*origins).sum() * pitch**2
    rec = profile["sweeps"][key]
    saved_weights = rec.get("weights", profile["weights"])
    shape = (len(saved_weights), len(manifest["displayFrames"]), manifest["particles"], 2)
    paths, scale = old_paths(DATA, rec, shape)
    log_post = np.log(posterior, where=posterior > 0, out=np.full_like(posterior, -np.inf))
    conditional = probability(np.exp(log_conditional - log_conditional.max())).reshape(side, side)
    areas, maps = [], {}
    for w in WEIGHTS:
        log_tilt = log_base + w * log_post
        tilt_mass = probability(np.exp(log_tilt - log_tilt.max())).reshape(side, side)
        if w == 1:
            # Bayes' rule holds cell by cell for the independently evaluated conditional.
            np.testing.assert_allclose(tilt_mass, conditional, rtol=1e-10, atol=1e-16)
        points = scale * paths[saved_weights.index(w), -1]
        cfg_mass = endpoint_kde(points, axis, pitch)
        smooth_tilt = smooth_mass(tilt_mass, pitch)
        areas.append((effective_area(smooth_tilt, pitch), effective_area(cfg_mass, pitch)))
        if w in (1, 16):
            plotted_tilt = tilt_mass if key == "core" else smooth_tilt
            maps[w] = (plotted_tilt, cfg_mass, points)
    return overlap, np.array(areas), maps, origins


def write_figures(cases, axis, skeleton, band_field, distance, cut):
    # Export the full figure and the component panels used by the responsive page.
    summary, rows = plt.subplots(2, 6, figsize=(20, 8.5), gridspec_kw={"width_ratios": [1, 1.16, 1, 1, 1, 1.18]})
    summary.subplots_adjust(left=0.035, bottom=0.14, right=0.95, top=0.71, wspace=0.30, hspace=0.88)
    summary.text(0.035, 0.94, "Which distribution covers more area at the final step?",
                 color=INK, fontsize=21, weight="bold")
    summary.text(0.035, 0.89, "Target noise 0.01   ·   1,200 shared Gaussian starts   ·   Diversity measured at bandwidth 0.04",
                 color="#536357", fontsize=11)
    summary.text(0.035, 0.835, "Orange = selected origin     Gray = other origin     Hatched area = shared density along the cut", color=INK, fontsize=10)
    summary.text(0.545, 0.835, "Purple = tilted mass (90%, 50%)     Green = CFG endpoints (dashed = 90%)", color=INK, fontsize=10)
    density_ceiling = 1.09 * max(pdf.max() for _, _, _, pdfs in cases for pdf in pdfs)
    for row, (name, slug, (overlap, areas, maps, origins), slice_pdfs) in zip(rows, cases):
        is_center = slug == "centerlines"
        pos = row[0].get_position()
        origin_pair = "Centerlines and Edges" if is_center else "Tree A and Tree B"
        summary.text(pos.x0, pos.y1 + 0.072, f"{origin_pair}   ·   {overlap:.1%} density overlap",
                     color=INK, fontsize=13, weight="bold")
        paths = selection_paths(axis, origins, band_field if is_center else None)
        title = "Selected centerlines" if is_center else "Selected tree"
        pos = row[1].get_position()
        row[1].set_position([pos.x0, pos.y0, pos.width, pos.height * 0.54])
        row[0].set_title(title, fontsize=10, color=INK)
        draw_section(row[0], row[1], paths, cut, distance, slice_pdfs, is_center, density_ceiling)
        for stacked in (False, True):
            save_section(slug, title, paths, cut, distance, slice_pdfs, is_center, density_ceiling, stacked)
        center_index = np.argmin(np.abs(distance))
        selected, other = (pdf[center_index] for pdf in slice_pdfs)
        # Equal priors for both pairs. log1p retains even Tree B's tiny contribution.
        factors = np.exp(-WEIGHTS * np.log1p(other / selected))
        plot_tilt_factor(row[2], factors)
        left, right = row[1].get_position(), row[2].get_position()
        arrow_y = left.y0 + 0.65 * left.height
        summary.add_artist(ConnectionPatch((left.x1 + 0.001, arrow_y), (right.x0 - 0.027, arrow_y),
                                           summary.transFigure, summary.transFigure, arrowstyle="->",
                                           mutation_scale=9, color=OTHER, linewidth=1))
        row[2].annotate(f"p ≈ {factors[0]:.3g}", (1, factors[0]), xytext=(6, 6),
                        textcoords="offset points", color=INK, fontsize=9)
        fig, ax = plt.subplots(figsize=(3.1, 2.55))
        fig.subplots_adjust(left=0.24, right=0.94, bottom=0.21, top=0.80)
        plot_tilt_factor(ax, factors)
        save_figure(fig, f"diversity-{slug}-tilt-factor.svg")
        for ax, (w, densities) in zip(row[3:5], maps.items()):
            map_args = (axis, skeleton, densities, paths[0][0] if is_center else None)
            plot_map(ax, *map_args)
            ax.set_title(f"w = {w}", color=INK, fontsize=11, weight="bold")
            fig = plt.figure(figsize=(3.35, 2.65))
            plot_map(fig.add_axes([0.01, 0.015, 0.98, 0.97]), *map_args)
            save_figure(fig, f"diversity-{slug}-w{w}.svg")
        plot_trend(row[5], areas)
        row[5].set_title("Effective area (square plot units)", color=INK, fontsize=10, weight="bold")
        fig, ax = plt.subplots(figsize=(3.9, 2.65))
        fig.subplots_adjust(left=0.18, bottom=0.22, right=0.75, top=0.94)
        plot_trend(ax, areas)
        save_figure(fig, f"diversity-{slug}-by-weight.svg")
        print(f"{name}: overlap={overlap:.5%}; areas [tilt, CFG] w=1 {areas[0]}, w=16 {areas[-1]}")
    summary.text(0.035, 0.045, "At w = 16, CFG covers less effective area than the tilt for Tree A and more for Centerlines.",
                 color=INK, fontsize=12, weight="bold")
    save_figure(summary, "cfg-vs-tilt-diversity.svg")


def main():
    matplotlib.rcParams.update({"svg.fonttype": "none", "svg.hashsalt": "cfg-tilt-diversity", "hatch.linewidth": 0.60})
    FIGURES.mkdir(exist_ok=True)
    manifest = read_json("manifest.json")
    xy, pitch = grid(SIDE, BOUND)
    axis = xy[:SIDE, 0]
    models = trees()
    joint = tuple(np.concatenate(pair) for pair in zip(*models))
    start, length, tangent, normal, width = segment_geometry(joint)
    skeleton = np.stack([start, start + length[:, None] * tangent], axis=1)
    classes = Mixture(models)
    log_a, log_b = [classes.evaluate(i, xy, TARGET_SIGMA)[:, 0] for i in range(2)]
    log_sum = np.logaddexp(log_a, log_b)
    log_base = log_sum - np.log(2)
    tree = read_json("target-noise/sweeps.json")[str(TARGET_SIGMA)]
    tree_result = measure("A", tree, log_base, np.exp(log_a - log_sum), log_a, axis, pitch, manifest)
    core = read_json("tree-conditions/band.json")["events"]["core"]
    core_model = Mixture(read_model(DATA, core["model"]))
    core_joint = core_model.evaluate(0, xy, TARGET_SIGMA)[:, 0]
    center_posterior = np.exp(np.minimum(core_joint - log_base, -1e-12))
    core_result = measure("core", core["profiles"][str(TARGET_SIGMA)], log_base, center_posterior,
                          core_joint + np.log(2), axis, pitch, manifest)
    # Use one physical cut through the first left daughter branch for both conditions.
    band_field = center_band_field(axis, skeleton, core["limit"] * np.hypot(width, TARGET_SIGMA))
    distance = np.linspace(-0.05, 0.05, 501)
    cut = skeleton[1].mean(axis=0) - distance[:, None] * normal[1]
    tree_pdfs = [np.exp(classes.evaluate(i, cut, TARGET_SIGMA)[:, 0]) for i in (0, 1)]
    total = tree_pdfs[0] + tree_pdfs[1]
    center_pdf = 2 * np.exp(core_model.evaluate(0, cut, TARGET_SIGMA)[:, 0])
    edge_pdf = np.maximum(0, total - center_pdf)
    write_figures([("Tree A", "tree-a", tree_result, tree_pdfs),
                   ("Centerlines", "centerlines", core_result, (center_pdf, edge_pdf))],
                  axis, skeleton, band_field, distance, cut)


if __name__ == "__main__":
    main()
