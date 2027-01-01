"""Build the paper's figures (vector PDF) and generated LaTeX tables.

Reads only the saved outputs of the analysis (``acm_rewrite/analysis``) and the processed
data (``acm_rewrite/data/processed``); it changes neither. Run from anywhere:

    /opt/anaconda3/envs/cs474/bin/python acm_rewrite/paper/figures/make_figures.py

Writes ``paper/figures/*.pdf`` and ``paper/tables/*.tex``.
"""
from pathlib import Path

import geopandas as gpd
import matplotlib

matplotlib.use("pdf")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

PAPER_DIR = Path(__file__).resolve().parents[1]
PROJECT_DIR = PAPER_DIR.parent
ANALYSIS_DIR = PROJECT_DIR / "analysis"
PROCESSED_DIR = PROJECT_DIR / "data" / "processed"
FIGURES_DIR = PAPER_DIR / "figures"
TABLES_DIR = PAPER_DIR / "tables"
TABLES_DIR.mkdir(exist_ok=True)

# ACM sigconf: column width 241 pt (3.33 in), text width 506 pt (7.0 in)
COLUMN_IN = 3.33
TEXT_IN = 7.0

TEXT_PRIMARY = "#191919"
TEXT_SECONDARY = "#666666"
GRID = "#e6e6e6"
BLUE = "#257de0"        # categorical slot 1: treated / after matching
BLUE_BAND = "#b6d5f8"   # sequential step 150: confidence band
CONTROL_FILL = "#e9e9e9"
# Categorical slots of the default palette, one per structure type (violins)
TYPE_COLORS = {"station": BLUE, "library": "#f47230", "bar": "#00b894", "school": "#f2a600"}
DROPPED_FILL = "#a6a6a6"

TYPES = [  # fixed display order, shared by every figure and table
    ("station", "stations", "'L' stations"),
    ("library", "libraries", "Libraries"),
    ("bar", "bars", "Bars"),
    ("school", "schools", "Public schools"),
]
NOUN = {"station": "stations", "library": "branches", "bar": "bar locations", "school": "schools"}

COVARIATE_LABELS = {
    "total_pop": "Residents",
    "log_pop_density": "Population density (log)",
    "num_households": "Households per resident",
    "m_juv": "Male, 0-19",
    "m_ad": "Male, 20-64",
    "m_eld": "Male, 65+",
    "f_juv": "Female, 0-19",
    "f_eld": "Female, 65+",
    "black_pop": "Black",
    "asian_pop": "Asian/Pacific Islander",
    "hispanic_pop": "Hispanic or Latino",
    "no_highschool": "No high-school diploma",
    "college": "Associate's degree or higher",
    "in_labor": "In labor force",
    "unemployed": "Unemployment rate",
    "median_income": "Median household income",
    "poverty": "Below poverty line",
    "male_never_married": "Male, never married",
    "male_married": "Male, married",
    "male_divorced": "Male, divorced",
    "violent_rate_2018_22": "Violent crime rate, 2018-22",
    "intersection_density": "Intersection density",
    "street_length_density": "Street length density",
    "major_road_share": "Major-road share",
    "alley_density": "Alley density",
    "share_residential": "Residential land share",
    "share_commercial": "Commercial land share",
    "share_industrial": "Industrial land share",
    "share_open_space": "Open-space land share",
    "log_daytime_pop": "Daytime population (log)",
}


def apply_style():
    plt.rcParams.update({
        "pdf.fonttype": 42,  # embed TrueType, never Type 3
        "ps.fonttype": 42,
        "font.family": "DejaVu Sans",
        "font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7,
        "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.5,
        "axes.edgecolor": TEXT_SECONDARY, "axes.labelcolor": TEXT_PRIMARY,
        "axes.titlecolor": TEXT_PRIMARY, "xtick.color": TEXT_SECONDARY, "ytick.color": TEXT_SECONDARY,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5,
        "lines.linewidth": 1.4, "legend.frameon": False,
        "savefig.bbox": None, "savefig.pad_inches": 0.0,
    })


def read_csv(path, **kwargs):
    return pd.read_csv(path, float_precision="round_trip", **kwargs)


# ---------------------------------------------------------------------------------------
# Figure 1: treated tracts and structures, one panel per type
# ---------------------------------------------------------------------------------------
MINUS = "\u2212"


def signed(value, digits):
    text = f"{value:+.{digits}f}"
    return text.replace("-", MINUS)


def plain(value, digits):
    return f"{value:.{digits}f}".replace("-", MINUS)


def figure_treatment_maps():
    tracts = gpd.read_file(PROCESSED_DIR / "geography" / "chicago_city_tracts_2020.gpkg")
    boundary = gpd.read_file(PROCESSED_DIR / "geography" / "chicago_city_boundary.gpkg")
    counts = read_csv(PROCESSED_DIR / "structures" / "structure_counts_and_treatment_by_tract.csv", dtype={"GEOID": str})
    structures = gpd.read_file(PROCESSED_DIR / "structures" / "structure_locations_and_decisions.gpkg")
    tracts = tracts.merge(counts, on="GEOID", how="left")
    # Simplify to 8 m: invisible at print size, keeps the PDF small
    tracts["geometry"] = tracts.geometry.simplify(8, preserve_topology=True)
    boundary["geometry"] = boundary.geometry.simplify(8, preserve_topology=True)
    sample = tracts["in_study_sample"].astype(bool)
    short_noun = {"station": "stations", "library": "branches", "bar": "locations", "school": "schools"}

    fig, axes = plt.subplots(1, 4, figsize=(TEXT_IN, 2.6), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.01, h_pad=0.01, wspace=0.0)
    for ax, (key, _, label) in zip(axes, TYPES):
        treated = sample & tracts[f"treated_{key}"].astype(bool)
        dropped = sample & ~treated & tracts[f"partial_{key}"].astype(bool)
        control = sample & ~treated & ~dropped
        tracts.loc[control].plot(ax=ax, color=CONTROL_FILL, edgecolor="white", linewidth=0.15)
        if dropped.any():
            tracts.loc[dropped].plot(ax=ax, color=DROPPED_FILL, edgecolor="white", linewidth=0.15)
        tracts.loc[treated].plot(ax=ax, color=BLUE, edgecolor="white", linewidth=0.15)
        tracts.loc[~sample].plot(ax=ax, color="white", edgecolor=TEXT_SECONDARY, linewidth=0.2)
        boundary.boundary.plot(ax=ax, color=TEXT_SECONDARY, linewidth=0.35)
        points = structures.loc[(structures["structure_type"] == key) & (structures["decision"] == "include")
                                & structures["GEOID"].isin(tracts.loc[treated, "GEOID"])]
        size = 0.8 if len(points) > 300 else 2.0
        points.plot(ax=ax, color=TEXT_PRIMARY, markersize=size, linewidth=0, zorder=5)
        ax.set_title(label, pad=1, fontweight="bold")
        ax.text(0.5, 0.995, f"{int(treated.sum())} tracts, {len(points)} {short_noun[key]}",
                transform=ax.transAxes, ha="center", va="top", fontsize=6.5, color=TEXT_PRIMARY)
        ax.set_axis_off()
        ax.set_aspect("equal")
    handles = [
        Patch(facecolor=BLUE, label="Treated tract"),
        Patch(facecolor=CONTROL_FILL, label="Control tract"),
        Patch(facecolor=DROPPED_FILL, label="Control dropped (partial exposure)"),
        Patch(facecolor="white", edgecolor=TEXT_SECONDARY, linewidth=0.4, label="Not in sample"),
        Line2D([], [], marker="o", color=TEXT_PRIMARY, linestyle="", markersize=2.2, label="Included structure"),
    ]
    fig.legend(handles=handles, loc="outside lower center", ncol=5,
               handlelength=1.2, columnspacing=1.4, handletextpad=0.5)
    fig.savefig(FIGURES_DIR / "treatment_maps.pdf")
    plt.close(fig)


# ---------------------------------------------------------------------------------------
# Figure 2: tract-level CATE distributions with the ATE and its 95% CI
# ---------------------------------------------------------------------------------------
def figure_tract_ate():
    ate = read_csv(ANALYSIS_DIR / "comparison" / "tables" / "ate_by_structure_type.csv").set_index("structure_type")
    fig, ax = plt.subplots(figsize=(COLUMN_IN, 2.2), layout="constrained")
    ax.axhline(0, color=TEXT_SECONDARY, linewidth=0.7, linestyle="--", zorder=1)
    labels = []
    for x, (key, prefix, label) in enumerate(TYPES):
        cates = read_csv(ANALYSIS_DIR / prefix / "tables" / f"{prefix}_cate_by_tract.csv")
        cates = cates.loc[cates["retained"].astype(bool), "cate"].to_numpy()
        parts = ax.violinplot(cates, positions=[x], widths=0.78, showextrema=False, bw_method=0.3)
        for body in parts["bodies"]:
            body.set_facecolor(TYPE_COLORS[key])
            body.set_edgecolor(TYPE_COLORS[key])
            body.set_alpha(0.4)
            body.set_linewidth(0.8)
            body.set_zorder(2)
        # Solid outline on top of the translucent fill
        for body in ax.violinplot(cates, positions=[x], widths=0.78, showextrema=False, bw_method=0.3)["bodies"]:
            body.set_facecolor("none")
            body.set_edgecolor(TYPE_COLORS[key])
            body.set_linewidth(0.8)
            body.set_alpha(1)
            body.set_zorder(3)
        r = ate.loc[key]
        ax.errorbar([x], [r["ate_per_1000"]],
                    yerr=[[r["ate_per_1000"] - r["ci95_low_per_1000"]], [r["ci95_high_per_1000"] - r["ate_per_1000"]]],
                    fmt="o", color=TEXT_PRIMARY, markersize=3, elinewidth=1.1, capsize=2, zorder=5)
        # ATE and CI printed in a row above the violins, so no label covers a violin or a dot
        ax.text(x, 9.6, f"ATE {signed(r['ate_per_1000'], 2)}\n[{plain(r['ci95_low_per_1000'], 2)}, {plain(r['ci95_high_per_1000'], 2)}]",
                ha="center", va="top", fontsize=5.8, color=TEXT_PRIMARY, linespacing=1.1)
        labels.append(f"{label}\nn = {int(r['tracts_retained'])}")
    ax.set_xticks(range(len(TYPES)))
    ax.set_xticklabels(labels)
    ax.tick_params(axis="x", length=0)
    ax.set_xlim(-0.55, len(TYPES) - 0.35)
    ax.set_ylim(-9, 10)
    ax.set_yticks([-8, -6, -4, -2, 0, 2, 4, 6])
    ax.grid(axis="x", visible=False)
    for tick, line in zip(ax.get_yticks(), ax.get_ygridlines()):
        line.set_visible(tick != 0)  # the dashed zero line replaces this gridline
    ax.set_ylabel("CATE, incidents per 1,000\nresidents per year")
    fig.savefig(FIGURES_DIR / "tract_ate.pdf")
    plt.close(fig)


# ---------------------------------------------------------------------------------------
# Figure 3: ring ATEs by distance
# ---------------------------------------------------------------------------------------
def figure_ring_ate():
    rings = read_csv(ANALYSIS_DIR / "comparison" / "tables" / "ring_ate_by_structure_type.csv")
    fig, axes = plt.subplots(1, 4, figsize=(TEXT_IN, 1.75), sharey=True, layout="constrained")
    fig.get_layout_engine().set(w_pad=0.02, wspace=0.04)
    for ax, (key, _, label) in zip(axes, TYPES):
        r = rings.loc[rings["structure_type"] == key].sort_values("ring_index")
        x = r["ring_midpoint_m"].to_numpy()
        ax.axhline(0, color=TEXT_SECONDARY, linewidth=0.7, linestyle="--", zorder=1)
        ax.fill_between(x, r["ci95_low"], r["ci95_high"], color=BLUE_BAND, linewidth=0, zorder=2, label="95% CI")
        ax.plot(x, r["ate"], color=BLUE, marker="o", markersize=2.6, zorder=3, label="ATE")
        first = r.iloc[0]
        ax.annotate(f"0\u201350 m: {plain(first['ate'], 0)} [{plain(first['ci95_low'], 0)}, {plain(first['ci95_high'], 0)}]",
                    (x[0], first["ci95_high"]), xytext=(2, 2), textcoords="offset points",
                    fontsize=6, color=TEXT_PRIMARY, va="bottom")
        ax.set_title(label, pad=2, fontweight="bold")
        ax.set_xticks([0, 100, 200, 300, 400])
        ax.set_xticklabels(["0", "100", "200", "300", ""])
        ax.set_xlim(0, 400)
    axes[0].set_ylabel("Incidents per km$^2$ per year")
    axes[0].set_ylim(-40, 365)
    axes[0].legend(loc="center right", handlelength=1.4)
    fig.supxlabel("Distance from the structure or control point (ring midpoint, m)", fontsize=7)
    fig.savefig(FIGURES_DIR / "ring_ate.pdf")
    plt.close(fig)


# ---------------------------------------------------------------------------------------
# Figure A1: covariate balance before and after matching
# ---------------------------------------------------------------------------------------
def figure_balance():
    covariate_table = read_csv(ANALYSIS_DIR / "tables" / "matching_covariates.csv")
    covariates = covariate_table["covariate"].tolist()
    groups = covariate_table["group"].tolist()
    fig, axes = plt.subplots(1, 4, figsize=(TEXT_IN, 3.6), sharey=True, sharex=True, layout="constrained")
    fig.get_layout_engine().set(w_pad=0.02, wspace=0.04)
    y = np.arange(len(covariates))[::-1]
    breaks = [y[i] + 0.5 for i in range(1, len(groups)) if groups[i] != groups[i - 1]]
    for ax, (key, prefix, label) in zip(axes, TYPES):
        bal = read_csv(ANALYSIS_DIR / prefix / "tables" / f"{prefix}_covariate_balance.csv").set_index("covariate").loc[covariates]
        before, after = bal["smd_before"].abs().to_numpy(), bal["smd_after"].abs().to_numpy()
        for b in breaks:
            ax.axhline(b, color="#b3b3b3", linewidth=0.4, zorder=1)
        ax.axvline(0.1, color=TEXT_SECONDARY, linewidth=0.6, linestyle="--", zorder=1)
        ax.hlines(y, np.minimum(before, after), np.maximum(before, after), color="#cccccc", linewidth=1.0, zorder=2)
        ax.scatter(before, y, s=10, facecolor="white", edgecolor=TEXT_SECONDARY, linewidth=0.7, zorder=3,
                   label="Before matching (treated vs all controls)")
        ax.scatter(after, y, s=10, color=BLUE, linewidth=0, zorder=4, label="After matching (within match groups)")
        ax.set_title(label, pad=2, fontweight="bold")
        ax.grid(axis="y", visible=False)
    axes[0].set_xlim(0, 0.9)
    axes[0].set_xticks([0, 0.25, 0.5, 0.75])
    axes[0].set_xticklabels(["0", "0.25", "0.5", "0.75"])
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([COVARIATE_LABELS[c] for c in covariates])
    axes[0].set_ylim(-0.7, len(covariates) - 0.3)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncol=2)
    fig.supxlabel("Absolute standardized mean difference (dashed line: 0.1)", fontsize=7)
    fig.savefig(FIGURES_DIR / "covariate_balance.pdf")
    plt.close(fig)


# ---------------------------------------------------------------------------------------
# Figure: heatmap of the learned MALTS weight shares (averaged metric), top covariates
# ---------------------------------------------------------------------------------------
def figure_weight_heatmap(n_rows=15):
    shares = read_csv(ANALYSIS_DIR / "comparison" / "tables" / "malts_weight_shares_by_structure_type.csv")
    order = [label for _, _, label in TYPES]
    shares["mean"] = shares[order].mean(axis=1)
    shown = shares.sort_values("mean", ascending=False).head(n_rows)
    values = 100 * shown[order].to_numpy()
    # Same linear blue ramp as the analysis notebooks (palette steps 100 to 700)
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list(
        "blue_sequential", ["#cce3fd", "#84b9f3", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"])
    fig, ax = plt.subplots(figsize=(COLUMN_IN, 2.75), layout="constrained")
    mesh = ax.pcolormesh(values, cmap=cmap, vmin=0, vmax=values.max(), edgecolors="white", linewidth=1.0)
    for row in range(values.shape[0]):
        for column in range(values.shape[1]):
            value = values[row, column]
            ax.text(column + 0.5, row + 0.5, f"{value:.1f}", ha="center", va="center", fontsize=6,
                    color="white" if value > 0.5 * values.max() else TEXT_PRIMARY)
    ax.set_xticks(np.arange(len(order)) + 0.5)
    ax.set_xticklabels(["'L'\nstations", "Libraries", "Bars", "Public\nschools"])
    ax.set_yticks(np.arange(n_rows) + 0.5)
    ax.set_yticklabels([COVARIATE_LABELS[c] for c in shown["covariate"]])
    ax.set_ylim(n_rows, 0)  # largest share on top
    ax.tick_params(length=0)
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_title("MALTS weight shares, top 15 covariates", pad=3)
    bar = fig.colorbar(mesh, ax=ax, shrink=0.8, aspect=30, pad=0.02)
    bar.set_label("Share of the metric (%)")
    bar.outline.set_visible(False)
    bar.ax.tick_params(length=2)
    fig.savefig(FIGURES_DIR / "malts_weight_heatmap.pdf")
    plt.close(fig)


# ---------------------------------------------------------------------------------------
# Generated tables
# ---------------------------------------------------------------------------------------
def fmt_signed(value, digits):
    return f"${value:+.{digits}f}$".replace("+", "{+}").replace("-", "{-}")


def table_summary():
    summary = read_csv(ANALYSIS_DIR / "comparison" / "tables" / "summary_sample_sizes_thresholds_effects.csv")
    ate = read_csv(ANALYSIS_DIR / "comparison" / "tables" / "ate_by_structure_type.csv")
    rings = read_csv(ANALYSIS_DIR / "comparison" / "tables" / "ring_ate_by_structure_type.csv")
    summary = summary.merge(ate, on="structure_label", suffixes=("", "_ate"))
    columns = {key: summary.loc[summary["structure_type"] == key].iloc[0] for key, _, _ in TYPES}
    ring0 = {key: rings.loc[(rings["structure_type"] == key) & (rings["ring_index"] == 0)].iloc[0] for key, _, _ in TYPES}
    ring1 = {key: rings.loc[(rings["structure_type"] == key) & (rings["ring_index"] == 1)].iloc[0] for key, _, _ in TYPES}

    def row(name, values):
        return name + " & " + " & ".join(values) + r" \\"

    def ci(lo, hi, digits):
        return f"[{lo:.{digits}f}, {hi:.{digits}f}]".replace("-", "$-$")

    lines = [
        row("Treated tracts analyzed", [f"{int(columns[k]['treated_tracts'])}" for k, _, _ in TYPES]),
        row("Control tracts analyzed", [f"{int(columns[k]['control_tracts'])}" for k, _, _ in TYPES]),
        row("\\quad dropped for partial exposure", [f"{int(columns[k]['controls_dropped_partial_exposure'])}" for k, _, _ in TYPES]),
        row("Treated / control tracts pruned", [f"{int(columns[k]['treated_pruned'])} / {int(columns[k]['control_pruned'])}" for k, _, _ in TYPES]),
        row("Tracts retained (enter the ATE)", [f"{int(columns[k]['tracts_retained'])}" for k, _, _ in TYPES]),
        row("Pruning threshold (radius)", [f"{columns[k]['pruning_threshold_radius']:.2f}" for k, _, _ in TYPES]),
        row("Covariates with $|$SMD$|>0.1$, before", [f"{int(columns[k]['covariates_smd_over_0.1_before'])}" for k, _, _ in TYPES]),
        row("\\quad after matching", [f"{int(columns[k]['covariates_smd_over_0.1_after'])}" for k, _, _ in TYPES]),
        r"\midrule",
        r"\multicolumn{5}{@{}l}{\emph{Tract level: incidents per 1,000 residents per year}} \\",
        row("ATE", [fmt_signed(columns[k]["ate_per_1000"], 2) for k, _, _ in TYPES]),
        row("\\quad standard error", [f"{columns[k]['se_per_1000']:.2f}" for k, _, _ in TYPES]),
        row("\\quad 95\\% CI", [ci(columns[k]["ci95_low_per_1000"], columns[k]["ci95_high_per_1000"], 2) for k, _, _ in TYPES]),
        r"\midrule",
        r"\multicolumn{5}{@{}l}{\emph{Rings: incidents per km$^2$ per year}} \\",
        row("ATE, 0--50\\,m", [fmt_signed(ring0[k]["ate"], 0) for k, _, _ in TYPES]),
        row("\\quad 95\\% CI", [ci(ring0[k]["ci95_low"], ring0[k]["ci95_high"], 0) for k, _, _ in TYPES]),
        row("\\quad treated / control mean", [f"{ring0[k]['mean_density_treated_members']:.0f} / {ring0[k]['mean_density_control_members']:.0f}" for k, _, _ in TYPES]),
        row("ATE, 50--100\\,m", [fmt_signed(ring1[k]["ate"], 0) for k, _, _ in TYPES]),
        row("\\quad 95\\% CI", [ci(ring1[k]["ci95_low"], ring1[k]["ci95_high"], 0) for k, _, _ in TYPES]),
    ]
    (TABLES_DIR / "summary_rows.tex").write_text("% Generated by figures/make_figures.py; do not edit by hand.\n" + "\n".join(lines) + "\n")


def table_weights(n_rows=6):
    shares = read_csv(ANALYSIS_DIR / "comparison" / "tables" / "malts_weight_shares_by_structure_type.csv")
    order = ["'L' stations", "Libraries", "Bars", "Public schools"]
    shares["mean"] = shares[order].mean(axis=1)
    shares = shares.sort_values("mean", ascending=False)
    lines = []
    for _, r in shares.head(n_rows).iterrows():
        lines.append(COVARIATE_LABELS[r["covariate"]] + " & " + " & ".join(f"{100 * r[c]:.0f}" for c in order) + r" \\")
    rest = shares.iloc[n_rows:]
    lines.append(r"\midrule")
    lines.append(f"Other {len(rest)} covariates & " + " & ".join(f"{100 * rest[c].sum():.0f}" for c in order) + r" \\")
    (TABLES_DIR / "weight_share_rows.tex").write_text("% Generated by figures/make_figures.py; do not edit by hand.\n" + "\n".join(lines) + "\n")


if __name__ == "__main__":
    apply_style()
    figure_treatment_maps()
    figure_tract_ate()
    figure_ring_ate()
    figure_balance()
    figure_weight_heatmap()
    table_summary()
    table_weights()
    print("figures:", sorted(p.name for p in FIGURES_DIR.glob("*.pdf")))
    print("tables:", sorted(p.name for p in TABLES_DIR.glob("*.tex")))
