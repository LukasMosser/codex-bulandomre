# Bayesian Linearized AVO Inversion Reproduction

This workspace reproduces the paper's synthetic study from the publication PDF alone.
The two synthetic wells were digitized from Figures 1 and 2, then used in a discrete linear-Gaussian implementation of the paper's Bayesian AVO inversion.

## Scope

- Reproduced: synthetic wells, weak-contrast forward model, exact Zoeppritz comparison, mixed white/colored noise experiments, posterior intervals, posterior realisations, and uncertainty-reduction tables.
- Not reproduced: the Sleipner field-data inversion, because the publication PDF is present but the 3-D seismic and well dataset is not.

## Modeling error

- Well A weak-contrast versus exact Zoeppritz relative squared error: 0.0024
- Well B weak-contrast versus exact Zoeppritz relative squared error: 0.0025

## Table comparison files

- `table_comparison_well_a.csv`
- `table_comparison_well_b.csv`