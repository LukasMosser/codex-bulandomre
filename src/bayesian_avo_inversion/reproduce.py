from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .inversion import (
    PAPER_TABLE_A,
    PAPER_TABLE_B,
    default_noise_specs,
    default_settings,
    posterior_samples,
    reduction_dataframe,
    run_synthetic_inversion,
    true_parameter_curves,
)
from .paper import extract_reference_image, load_well_log


CORRELATIONS = {"A": 0.0, "B": 0.7}
DISPLAY_NAMES = {
    "vp": "P-wave velocity (m/s)",
    "vs": "S-wave velocity (m/s)",
    "rho": "Density (kg/m^3)",
    "zp": "Acoustic impedance",
    "zs": "Shear impedance",
    "ratio": "Vp/Vs ratio",
}
COLORS = {
    "map": "#0b5ea8",
    "truth": "#111111",
    "interval": "#61a5ff",
    "prior": "#cf4b3c",
    "reproduction": "#0b5ea8",
}


def run_reproduction(output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    settings = default_settings()
    noise_specs = default_noise_specs()
    well_a = load_well_log("A")
    well_b = load_well_log("B")

    results = {
        ("A", label): run_synthetic_inversion(well_a, CORRELATIONS["A"], noise, settings)
        for label, noise in noise_specs.items()
    }
    results.update(
        {
            ("B", label): run_synthetic_inversion(well_b, CORRELATIONS["B"], noise, settings)
            for label, noise in noise_specs.items()
        }
    )

    _plot_digitized_wells(output_dir)
    _plot_forward_comparison(output_dir, results[("A", "1e5")], results[("B", "1e5")])
    _plot_noise_examples(output_dir, results[("A", "1e5")], results[("A", "15")], results[("A", "5")], results[("A", "1")])
    _plot_posterior(output_dir, results[("A", "1e5")], "posterior_model_a_snr_1e5.png")
    _plot_posterior(output_dir, results[("A", "5")], "posterior_model_a_snr_5.png")
    _plot_realisations(output_dir, results[("B", "5")])
    _write_tables(output_dir, results)
    _write_report(output_dir, results)


def _plot_digitized_wells(output_dir: Path) -> None:
    well_a = load_well_log("A")
    well_b = load_well_log("B")
    reference_a = plt.imread(extract_reference_image("well_a"))
    reference_b = plt.imread(extract_reference_image("well_b"))
    fig, axes = plt.subplots(2, 4, figsize=(16, 9), gridspec_kw={"width_ratios": [1.2, 1, 1, 1]})

    axes[0, 0].imshow(reference_a)
    axes[0, 0].axis("off")
    axes[0, 0].set_title("Paper Figure 1")
    axes[1, 0].imshow(reference_b)
    axes[1, 0].axis("off")
    axes[1, 0].set_title("Paper Figure 2")

    for row, well in enumerate([well_a, well_b]):
        for column, (attribute, title) in enumerate(
            [("vp", "Vp"), ("vs", "Vs"), ("rho", "Density")], start=1
        ):
            values = getattr(well, attribute)
            axes[row, column].plot(values, well.time_ms, color=COLORS["truth"], linewidth=1.5)
            axes[row, column].invert_yaxis()
            axes[row, column].grid(alpha=0.2)
            axes[row, column].set_title(f"Well {well.name} {title}")
            if row == 1:
                axes[row, column].set_xlabel(DISPLAY_NAMES[attribute])
            axes[row, column].set_ylabel("Time (ms)")

    fig.tight_layout()
    fig.savefig(output_dir / "digitized_wells.png", dpi=180)
    plt.close(fig)


def _plot_forward_comparison(output_dir: Path, result_a, result_b) -> None:
    reference_a = plt.imread(extract_reference_image("model_a_forward"))
    reference_b = plt.imread(extract_reference_image("model_b_forward"))
    fig, axes = plt.subplots(2, 4, figsize=(16, 9), gridspec_kw={"width_ratios": [1.2, 1, 1, 1]})

    for row, (reference, result) in enumerate([(reference_a, result_a), (reference_b, result_b)]):
        axes[row, 0].imshow(reference)
        axes[row, 0].axis("off")
        axes[row, 0].set_title(f"Paper forward test Well {result.well.name}")
        _imshow_gather(axes[row, 1], result.weak_gather, result, "Weak contrast")
        _imshow_gather(axes[row, 2], result.exact_gather, result, "Zoeppritz")
        _imshow_gather(
            axes[row, 3],
            result.weak_gather - result.exact_gather,
            result,
            f"Difference ({result.modeling_error:.4f})",
        )
    fig.tight_layout()
    fig.savefig(output_dir / "forward_model_comparison.png", dpi=180)
    plt.close(fig)


def _plot_noise_examples(output_dir: Path, *results) -> None:
    reference = plt.imread(extract_reference_image("model_a_noise"))
    fig, axes = plt.subplots(1, 5, figsize=(18, 6), gridspec_kw={"width_ratios": [1.2, 1, 1, 1, 1]})
    axes[0].imshow(reference)
    axes[0].axis("off")
    axes[0].set_title("Paper Figure 5")
    for axis, result in zip(axes[1:], results, strict=True):
        _imshow_gather(axis, result.observed_gather, result, f"S/N={result.noise.label}")
    fig.tight_layout()
    fig.savefig(output_dir / "noise_examples.png", dpi=180)
    plt.close(fig)


def _plot_posterior(output_dir: Path, result, filename: str) -> None:
    reference_name = "posterior_a_snr_1e5" if result.noise.label == "1e5" else "posterior_a_snr_5"
    reference = plt.imread(extract_reference_image(reference_name))
    true_curves = true_parameter_curves(result.well)
    parameters = ["vp", "vs", "rho", "zp", "zs", "ratio"]

    fig = plt.figure(figsize=(16, 10))
    grid = fig.add_gridspec(2, 4, width_ratios=[1.1, 1, 1, 1], height_ratios=[1, 1])
    ref_axis = fig.add_subplot(grid[:, 0])
    ref_axis.imshow(reference)
    ref_axis.axis("off")
    ref_axis.set_title("Paper reference")

    for index, parameter in enumerate(parameters):
        axis = fig.add_subplot(grid[index // 3, (index % 3) + 1])
        posterior = result.posterior_estimates[parameter]
        prior = result.prior_estimates[parameter]
        axis.fill_betweenx(
            result.well.time_ms,
            posterior.lower_95,
            posterior.upper_95,
            color=COLORS["interval"],
            alpha=0.22,
        )
        axis.plot(prior.lower_95, result.well.time_ms, color=COLORS["prior"], linestyle=":", linewidth=1.0)
        axis.plot(prior.upper_95, result.well.time_ms, color=COLORS["prior"], linestyle=":", linewidth=1.0)
        axis.plot(true_curves[parameter], result.well.time_ms, color=COLORS["truth"], linewidth=1.2)
        axis.plot(posterior.map_values, result.well.time_ms, color=COLORS["map"], linewidth=1.8)
        axis.invert_yaxis()
        axis.grid(alpha=0.2)
        axis.set_title(DISPLAY_NAMES[parameter])
        axis.set_ylabel("Time (ms)")
    fig.suptitle(f"Model A posterior reproduction, S/N={result.noise.label}")
    fig.tight_layout()
    fig.savefig(output_dir / filename, dpi=180)
    plt.close(fig)


def _plot_realisations(output_dir: Path, result) -> None:
    reference = plt.imread(extract_reference_image("posterior_b_snr_5_realisations"))
    samples = posterior_samples(
        result.posterior_mean_vector,
        result.posterior_covariance,
        sample_count=40,
        seed=19,
    )
    n_samples = result.well.time_ms.size
    fig = plt.figure(figsize=(16, 10))
    grid = fig.add_gridspec(2, 4, width_ratios=[1.1, 1, 1, 1], height_ratios=[1, 1])
    ref_axis = fig.add_subplot(grid[:, 0])
    ref_axis.imshow(reference)
    ref_axis.axis("off")
    ref_axis.set_title("Paper reference")

    for index, (parameter, offset) in enumerate([("vp", 0), ("vs", n_samples), ("rho", 2 * n_samples)]):
        axis = fig.add_subplot(grid[index // 2, (index % 2) + 1])
        for sample in samples[:30]:
            values = np.exp(sample[offset : offset + n_samples])
            axis.plot(values, result.well.time_ms, color="#b8bec8", linewidth=0.5)
        axis.plot(getattr(result.well, parameter), result.well.time_ms, color=COLORS["truth"], linewidth=1.4)
        axis.invert_yaxis()
        axis.grid(alpha=0.2)
        axis.set_title(f"Well B {DISPLAY_NAMES[parameter]}")
        axis.set_ylabel("Time (ms)")

    fig.suptitle("Posterior realisations, Well B, S/N=5")
    fig.tight_layout()
    fig.savefig(output_dir / "posterior_realisations_model_b_snr_5.png", dpi=180)
    plt.close(fig)


def _write_tables(output_dir: Path, results: dict[tuple[str, str], object]) -> None:
    for well_name, paper_table in [("A", PAPER_TABLE_A), ("B", PAPER_TABLE_B)]:
        rows = []
        for noise_label, paper_values in paper_table.items():
            reproduced = results[(well_name, noise_label)].interval_reduction
            frame = reduction_dataframe(reproduced, paper_values)
            frame.insert(0, "snr", noise_label)
            rows.append(frame)
        table = pd.concat(rows, ignore_index=True)
        table.to_csv(output_dir / f"table_comparison_well_{well_name.lower()}.csv", index=False)


def _write_report(output_dir: Path, results: dict[tuple[str, str], object]) -> None:
    lines = [
        "# Bayesian Linearized AVO Inversion Reproduction",
        "",
        "This workspace reproduces the paper's synthetic study from the publication PDF alone.",
        "The two synthetic wells were digitized from Figures 1 and 2, then used in a discrete linear-Gaussian implementation of the paper's Bayesian AVO inversion.",
        "",
        "## Scope",
        "",
        "- Reproduced: synthetic wells, weak-contrast forward model, exact Zoeppritz comparison, mixed white/colored noise experiments, posterior intervals, posterior realisations, and uncertainty-reduction tables.",
        "- Not reproduced: the Sleipner field-data inversion, because the publication PDF is present but the 3-D seismic and well dataset is not.",
        "",
        "## Modeling error",
        "",
        f"- Well A weak-contrast versus exact Zoeppritz relative squared error: {results[('A', '1e5')].modeling_error:.4f}",
        f"- Well B weak-contrast versus exact Zoeppritz relative squared error: {results[('B', '1e5')].modeling_error:.4f}",
        "",
        "## Table comparison files",
        "",
        "- `table_comparison_well_a.csv`",
        "- `table_comparison_well_b.csv`",
    ]
    (output_dir / "report.md").write_text("\n".join(lines))


def _imshow_gather(axis, gather: np.ndarray, result, title: str) -> None:
    extent = [
        result.settings.angle_deg.min() - 2.0,
        result.settings.angle_deg.max() + 2.0,
        result.settings.time_ms.max(),
        result.settings.time_ms.min(),
    ]
    axis.imshow(gather.T, cmap="gray", aspect="auto", extent=extent)
    axis.set_title(title)
    axis.set_xlabel("Angle (deg.)")
    axis.set_ylabel("Time (ms)")
