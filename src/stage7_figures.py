"""Publication-format figures for the saved GFP benchmark."""

from collections import Counter

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from evolution_files import METHODS
from stage7_metrics import COLORS, GROUPS

FIGURE_FILES = ("figure_1_representative_sequences.png", "figure_2_optimization_performance.png",
                "figure_3_experimental_fitness.png", "figure_4_mutation_positions_enrichment.png",
                "figure_5_mutation_complexity.png", "figure_6_physicochemical_comparison.png",
                "figure_7_hypothesis_evolution.png", "figure_8_success_and_failure.png")
SHORT = dict(zip(METHODS, ("Random", "Model-only", "Standard LLM", "Knowledge LLM")))
LEVELS = (("high", "High fitness", ":"), ("elite", "Elite", "--"), ("initial_best", "Initial best", "-."))


def thresholds_on(ax, thresholds, label=False):
    for name, title, style in LEVELS:
        ax.axhline(thresholds[name], color="0.32", lw=.85, linestyle=style, label=title if label else None, zorder=0)


def legend_methods(ax, **opts):
    handles = [Line2D([0], [0], marker="o", color=COLORS[key], linewidth=1.6, label=SHORT[key]) for key in METHODS]
    ax.legend(handles=handles, frameon=False, **opts)


def figures(out, protocol, observations, perf, sites, props, sequences, hypotheses, cases):
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 9,
                         "axes.labelsize": 9, "axes.titlesize": 10, "figure.titlesize": 12})
    thresholds = protocol["thresholds"]

    def save(fig, index):
        fig.savefig(out / FIGURE_FILES[index-1], dpi=300, bbox_inches="tight", facecolor="white")
        plt.close(fig)

    chosen_positions = sorted({pos for row in sequences for pos in row["mutation_positions"]})
    reference = sequences[0]["sequence"]
    fig, ax = plt.subplots(figsize=(8, 3), layout="constrained")
    for y, row in enumerate(sequences):
        for x, pos in enumerate(chosen_positions):
            char = row["sequence"][pos-1]
            changes = char != reference[pos-1]
            color = COLORS.get(row["method"], "#454c59")
            ax.text(x, y, char, ha="center", va="center", family="monospace", fontsize=11,
                    color="white" if changes else "#5b6269",
                    bbox=dict(boxstyle="round,pad=0.24", facecolor=color, edgecolor="none") if changes else None)
    ax.set(xticks=range(len(chosen_positions)), xticklabels=chosen_positions, yticks=range(len(sequences)),
           yticklabels=[row["name"] for row in sequences], ylim=(len(sequences)-.5, -.5),
           xlim=(-.6, len(chosen_positions)-.4), xlabel="Reference position (1-based)",
           title="GFP reference residues and representative substitutions")
    ax.tick_params(axis="both", length=0)
    ax.spines[["bottom", "left"]].set_visible(False)
    save(fig, 1)

    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.2), layout="constrained")
    for method in METHODS:
        for ax, table, y, title in zip(axes, ("cumulative_performance_summary", "round_performance_summary",
                                              "cumulative_performance_summary"),
                                       ("best_observed", "mean", "elite_count"),
                                       ("Cumulative best", "Round mean", "Cumulative elite"), strict=True):
            rows = [r for r in perf[table] if r["method"] == method]
            ax.plot([r["round"] for r in rows], [r[y] for r in rows], "-o", color=COLORS[method], linewidth=1.5, ms=4)
            ax.set(title=title, xlabel="Round", xticks=[1, 2, 3] if y == "mean" else [0, 1, 2, 3])
            ax.grid(axis="y", alpha=.2)
    axes[0].axhline(thresholds["initial_best"], color=".35", ls=":", lw=1)
    for ax, label in zip(axes, ("Best observed fitness", "Mean experimental fitness", "New elite variants"), strict=True):
        ax.set_ylabel(label)
    legend_methods(axes[2], loc="upper left", fontsize=7.7)
    fig.suptitle("Experimental performance over three evolution rounds")
    save(fig, 2)

    fig, ax = plt.subplots(figsize=(7.1, 3.8), layout="constrained")
    thresholds_on(ax, thresholds, label=True)
    for i, method in enumerate(METHODS):
        values = sorted(row["experimental_fitness"] for row in observations if row["method"] == method)
        box = ax.boxplot(values, positions=[i], widths=.44, patch_artist=True, showfliers=False,
                         medianprops={"color": COLORS[method], "lw": 2}, manage_ticks=False)
        box["boxes"][0].set(facecolor=COLORS[method], alpha=.19)
        jitter = np.random.default_rng(42+i).uniform(-.19, .19, len(values))
        ax.scatter(i+jitter, values, color=COLORS[method], alpha=.62, s=15, edgecolors="none")
    ax.set(xticks=range(4), xticklabels=[f"{SHORT[m]}\n(n=60)" for m in METHODS], ylabel="Experimental fitness",
           title="Experimental fitness of all selected variants")
    ax.legend(loc="center left", bbox_to_anchor=(1.0, .5), fontsize=8, frameon=False)
    save(fig, 3)

    fig, axes = plt.subplots(3, 1, figsize=(10, 8.3), height_ratios=[1.05, 1.45, 1.5], layout="constrained")
    pos_frequency = sites["position_frequency_all_methods"]
    matrix = [[100*r["variant_frequency"] for r in pos_frequency if r["method"] == method and r["scope"] == "all"]
              for method in METHODS]
    hm = axes[0].imshow(matrix, aspect="auto", cmap="cividis", extent=(.5, 238.5, 3.5, -.5), interpolation="nearest")
    axes[0].set(yticks=range(4), yticklabels=[SHORT[m] for m in METHODS], xlabel="Reference position",
                title="A  Recommendation frequency over all 238 reference positions")
    fig.colorbar(hm, ax=axes[0], shrink=.85, label="Variants at site (%)")
    site_evidence = sites["prioritized_site_evidence"]
    ranked = sorted((r for r in site_evidence if r["among_supported_adjusted_enrichment"]),
                    key=lambda r: (-r["adjusted_enrichment"], r["position"]))
    key_positions = sorted(list(dict.fromkeys(r["position"] for r in ranked))[:10])
    if key_positions:
        lookup = {(r["method"], r["position"]): r for r in sites["mutation_count_adjusted_enrichment"]}
        x = np.arange(len(key_positions))
        axes[1].bar(x-.32, [100*lookup["random", p]["candidate_frequency"] for p in key_positions],
                    .15, color="#a6acb4", label="Full pool")
        for i, method in enumerate(METHODS):
            offset = -.16 + i*.16
            axes[1].bar(x+offset, [100*lookup[method, p]["variant_frequency"] for p in key_positions],
                        .15, color=COLORS[method], label=SHORT[method])
            axes[1].scatter(x+offset, [100*lookup[method, p]["expected_frequency"] for p in key_positions],
                            color="#242a33", marker="_", s=22, linewidth=1, label="Count-matched expectation" if i == 0 else None)
        axes[1].set(xticks=x, xticklabels=key_positions, ylabel="Variants at site (%)", xlabel="Reference position",
                    title="B  Supported enriched sites and background frequencies")
        axes[1].legend(ncols=3, fontsize=7, frameon=False, loc="upper left")
    counts = Counter(t for row in observations for t in row["mutant"].split(":"))
    common = sorted(counts, key=lambda t: (-counts[t], t))[:8]
    for i, method in enumerate(METHODS):
        for x, token in enumerate(common):
            rows = [r for r in observations if r["method"] == method and token in r["mutant"].split(":")]
            if rows:
                value = np.mean([r["experimental_fitness"] for r in rows])
                axes[2].scatter(x + (i-1.5)*.17, value, s=20+4*len(rows), color=COLORS[method], alpha=.88)
    axes[2].axhline(thresholds["elite"], c=".42", ls="--", lw=.8)
    axes[2].set(xticks=range(len(common)), xticklabels=common, ylabel="Mean experimental fitness",
                title="C  Common substitutions in measured variants",
                xlabel="Substitution (marker area increases with observation count)")
    fig.suptitle("Mutation usage and enrichment after candidate-pool normalization")
    save(fig, 4)

    fig, axes = plt.subplots(1, 3, figsize=(11, 3.3), layout="constrained")
    x = np.arange(3)
    for i, method in enumerate(METHODS):
        rows = [r for r in perf["mutation_complexity_summary"] if r["method"] == method]
        xx = x+(i-1.5)*.19
        counts = [r["n"] for r in rows]
        bars = axes[0].bar(xx, counts, .18, color=COLORS[method])
        axes[0].bar_label(bars, fontsize=6.7, padding=2)
        for axis, metric, factor in ((axes[1], "mean", 1), (axes[2], "elite_rate", 100)):
            for pos, row in zip(xx, rows, strict=True):
                if row["n"]:
                    axis.scatter(pos, factor*row[metric], color=COLORS[method], marker="x" if row["small_sample"] else "o", s=27)
    for ax, title, label in zip(axes, ("Selection counts", "Mean experimental fitness", "Elite hit rate"),
                                ("Variants", "DMS fitness", "Elite hits (%)"), strict=True):
        ax.set(title=title, ylabel=label, xticks=x, xticklabels=GROUPS)
        ax.grid(axis="y", alpha=.18)
    axes[0].set_ylim(0, 66)
    axes[1].axhline(thresholds["elite"], c=".42", ls="--", lw=.8)
    axes[2].set_ylim(-3, 105)
    legend_methods(axes[2], fontsize=7, loc="upper left")
    fig.suptitle("Optimization by reference-relative mutation complexity")
    save(fig, 5)

    fig, axes = plt.subplots(2, 3, figsize=(10.4, 5.4), layout="constrained")
    metrics = (("mean_blosum62", "Mean BLOSUM62", 1), ("charge_reversal_fraction", "Charge reversal (%)", 100),
               ("polarity_change_fraction", "Polarity change (%)", 100), ("mean_absolute_hydropathy_change", "Mean |hydropathy change|", 1),
               ("mean_absolute_volume_change", "Mean |Grantham volume change|", 1), ("mean_mutation_count", "Mean mutation count", 1))
    for ax, (field, title, scale) in zip(axes.flat, metrics, strict=True):
        for i, method in enumerate(METHODS):
            var, event = [r for r in props["method_property_comparison"] if r["method"] == method]
            y = [scale*var[field], scale*event[field]]
            ax.plot([i-.12, i+.12], y, color=COLORS[method], alpha=.6, lw=.8)
            ax.scatter([i-.12], y[:1], color=COLORS[method], s=24, marker="o")
            ax.scatter([i+.12], y[1:], color=COLORS[method], s=23, marker="s")
        ax.set(title=title, xticks=range(4), xticklabels=["Rand", "Ridge", "LLM", "Know."], xlim=(-.45,3.45))
        ax.grid(axis="y", alpha=.20)
    axes[1,2].legend(handles=[Line2D([0],[0],color=".3",marker=mark,linestyle="none",label=label)
                               for mark,label in (("o","Variant-weighted"),("s","Event-weighted"))], frameon=False, fontsize=7)
    fig.suptitle("Physicochemical profiles of selected and measured sequences")
    save(fig, 6)

    fig, axes = plt.subplots(2, 1, figsize=(9.7, 5.3), layout="constrained")
    abbreviations = {"combine_substitutions": "Combination", "local_parent_optimization": "Parent", "site_focused_exploration": "Site"}
    for ax, method in zip(axes, METHODS[2:], strict=True):
        subset = [r for r in hypotheses if r["method"] == method]
        coordinates = {r["hypothesis_id"]: (r["round"], int(r["hypothesis_id"][-1])) for r in subset}
        for h in subset:
            x, y = coordinates[h["hypothesis_id"]]
            prior = h["previous_hypothesis_id"]
            if prior:
                px, py = coordinates[prior]
                ax.annotate("", xy=(x-.19, y), xytext=(px+.19, py),
                            arrowprops={"arrowstyle": "->", "color": "#68717d", "lw": 1})
            color = COLORS[method]
            ax.text(x, y, f'{h["hypothesis_id"]} · {abbreviations[h["strategy"]]}\n'
                          f'{h["matched_count"]} matched / {h["selected_count"]} measured',
                    ha="center", va="center", fontsize=7.5, color="white" if h["selected_count"] else color,
                    bbox={"boxstyle": "round,pad=.3", "facecolor": color if h["selected_count"] else "white", "edgecolor": color})
        ax.set(xlim=(.6,3.4), ylim=(3.52,.48), xticks=[1,2,3], xticklabels=["Round 1", "Round 2", "Round 3"],
               yticks=[], title=SHORT[method])
        ax.tick_params(length=0)
        ax.spines[["bottom","left"]].set_visible(False)
    fig.suptitle("Hypothesis decisions and measured follow-up")
    save(fig, 7)

    fig, ax = plt.subplots(figsize=(9.5, 4.4), layout="constrained")
    picks = [r for case in cases[:5] for r in case["observations"]]
    for x, row in enumerate(picks):
        color = COLORS[row["method"]]
        pred, actual = row["predicted_fitness"], row["experimental_fitness"]
        ax.plot([x,x], [pred,actual], c=color, alpha=.55, lw=1.2)
        ax.scatter(x, pred, facecolors="white", edgecolors=color, marker="o", s=47, linewidth=1.35, zorder=3)
        ax.scatter(x, actual, color=color, marker="D", s=32)
    thresholds_on(ax, thresholds)
    ax.set(xticks=range(len(picks)), xticklabels=[f'{r["mutant"]}\n{SHORT[r["method"]]} R{r["round"]}' for r in picks],
           ylabel="DMS fitness", title="Representative decisions and pre-measurement prediction errors")
    ax.tick_params(axis="x", labelrotation=23, labelsize=7.3)
    ax.legend(handles=[Line2D([0],[0],color=".3",marker=m,markerfacecolor=fill,linestyle="none",label=label)
                       for m,fill,label in (("o","white","Predicted"),("D",".3","Experimental"))], loc="lower left",frameon=False)
    save(fig, 8)
