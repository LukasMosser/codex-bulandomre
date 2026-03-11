# Bayesian Linearized AVO Inversion

This repository implements the synthetic-study portion of Buland and Omre, "Bayesian linearized AVO inversion" (Geophysics, 2003), reproduces the paper's key synthetic figures and uncertainty-reduction tables, and ships a Streamlit webapp for interactive inspection.

## What is reproduced

- Synthetic wells A and B, digitized from Figures 1 and 2 in the paper PDF
- Weak-contrast Bayesian AVO inversion with a Gaussian prior and Gaussian white plus colored noise
- Weak-contrast versus exact Zoeppritz forward-model comparison
- Synthetic noise experiments for `S/N = 10^5, 15, 5, 1`
- Posterior intervals and posterior realizations
- Table comparisons against the paper's published uncertainty-reduction values

## What is not reproduced

The Sleipner field-data inversion is not reproduced, because the repository only contains the paper PDF and not the field seismic cube, angle gathers, wavelets, or wells used for that section.

## Usage

Install dependencies and run the reproduction:

```bash
uv run bayesian-avo-inversion reproduce --output-dir outputs/reproduction
```

Start the interactive webapp:

```bash
uv run streamlit run app.py
```

## Outputs

The reproduction script writes:

- figures to `outputs/reproduction/`
- table comparisons to `outputs/reproduction/table_comparison_well_a.csv` and `outputs/reproduction/table_comparison_well_b.csv`
- a short summary to `outputs/reproduction/report.md`

## Notes on fidelity

The synthetic wells are digitized from the publication figures, so this reproduction is constrained by the rasterized paper plots rather than the original author arrays. The reproduced tables track the published values closely, especially for the realistic-noise cases.
