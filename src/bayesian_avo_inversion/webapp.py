from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from .inversion import PAPER_TABLE_A, PAPER_TABLE_B, default_noise_specs, default_settings, reduction_dataframe, run_synthetic_inversion, true_parameter_curves
from .paper import extract_reference_image, load_well_log


CORRELATIONS = {"A": 0.0, "B": 0.7}
PAPER_TABLES = {"A": PAPER_TABLE_A, "B": PAPER_TABLE_B}
PARAMETER_LABELS = {
    "vp": "P-wave velocity",
    "vs": "S-wave velocity",
    "rho": "Density",
    "zp": "Acoustic impedance",
    "zs": "Shear impedance",
    "ratio": "Vp/Vs ratio",
}


def run_app() -> None:
    st.set_page_config(
        page_title="Bayesian Linearized AVO Inversion",
        layout="wide",
    )
    _inject_style()
    settings = default_settings()
    noise_specs = default_noise_specs()

    st.title("Bayesian Linearized AVO Inversion")
    st.caption("Buland and Omre (2003): synthetic-study reproduction from the publication PDF.")

    well_name = st.sidebar.selectbox("Synthetic well", ["A", "B"])
    noise_label = st.sidebar.selectbox("Noise level", list(noise_specs))
    show_exact = st.sidebar.toggle("Show exact Zoeppritz gather", value=True)
    result = _cached_result(well_name, noise_label)
    true_curves = true_parameter_curves(result.well)

    method_tab, wells_tab, posterior_tab, field_tab = st.tabs(
        ["Method", "Synthetic Wells", "Posterior", "Field Notes"]
    )

    with method_tab:
        left, right = st.columns([1.1, 1])
        with left:
            st.subheader("Core model")
            st.markdown(
                """
The paper solves a linear-Gaussian inverse problem for the log elastic parameters
`m(t) = [ln α(t), ln β(t), ln ρ(t)]`.

The forward model combines:

- a weak-contrast PP reflectivity approximation
- a convolutional wavelet model
- a Gaussian prior over the log parameters
- Gaussian white plus colored seismic noise
                """
            )
            st.latex(
                r"d = S A D m + e,\qquad m \sim \mathcal{N}(\mu, \Sigma),\qquad e \sim \mathcal{N}(0, \Sigma_e)"
            )
            st.markdown(
                """
This implementation uses the paper's synthetic settings:

- mean background: `Vp = 3000 m/s`, `Vs = 1500 m/s`, `ρ = 2250 kg/m³`
- temporal kernel: `exp(-(τ / 5 ms)^2)`
- Ricker wavelet: `25 Hz`
- angles: `0°` to `32°` in `4°` steps
- Well A correlation: `0.0`
- Well B correlation: `0.7`
                """
            )

        with right:
            st.subheader("AVO coefficients")
            figure = go.Figure()
            angles = settings.angle_deg
            theta = np.deg2rad(angles)
            ratio = (1500.0 / 3000.0) ** 2
            figure.add_scatter(x=angles, y=0.5 * (1 + np.tan(theta) ** 2), mode="lines+markers", name="aα")
            figure.add_scatter(x=angles, y=-4 * ratio * np.sin(theta) ** 2, mode="lines+markers", name="aβ")
            figure.add_scatter(x=angles, y=0.5 * (1 - 4 * ratio * np.sin(theta) ** 2), mode="lines+markers", name="aρ")
            figure.update_layout(
                template="plotly_white",
                margin=dict(l=20, r=20, t=20, b=20),
                height=360,
                legend=dict(orientation="h"),
            )
            st.plotly_chart(figure, use_container_width=True)

        original, reproduced = st.columns(2)
        with original:
            st.image(str(extract_reference_image("model_a_forward")), caption="Paper Figure 3")
        with reproduced:
            gather = result.exact_gather if show_exact else result.weak_gather
            st.plotly_chart(_gather_figure(gather, result, "Exact Zoeppritz" if show_exact else "Weak contrast"), use_container_width=True)

    with wells_tab:
        st.subheader(f"Synthetic Well {well_name}")
        original, reproduction = st.columns([1.05, 1])
        with original:
            st.image(str(extract_reference_image(f"well_{well_name.lower()}")), caption=f"Paper Figure {'1' if well_name == 'A' else '2'}")
        with reproduction:
            st.plotly_chart(_well_figure(result.well), use_container_width=True)

    with posterior_tab:
        top_left, top_right = st.columns([1.1, 1])
        with top_left:
            st.image(
                str(
                    extract_reference_image(
                        "posterior_a_snr_1e5"
                        if well_name == "A" and noise_label == "1e5"
                        else "posterior_a_snr_5"
                        if well_name == "A"
                        else "posterior_b_snr_5_realisations"
                    )
                ),
                caption="Closest paper figure for this scenario",
            )
        with top_right:
            st.plotly_chart(
                _posterior_figure(result, true_curves, ["vp", "vs", "rho", "zp", "ratio"]),
                use_container_width=True,
            )

        table = reduction_dataframe(
            result.interval_reduction,
            PAPER_TABLES[well_name][noise_label],
        )
        table["paper_percent"] = table["paper_percent"].map(lambda value: f"{value:.0f}")
        table["reproduced_percent"] = table["reproduced_percent"].map(lambda value: f"{value:.1f}")
        table["difference_percent"] = table["difference_percent"].map(lambda value: f"{value:+.1f}")
        st.subheader("Uncertainty reduction")
        st.dataframe(table, use_container_width=True, hide_index=True)

    with field_tab:
        st.subheader("Field-data section")
        st.markdown(
            """
The publication also applies the inversion to a 3-D Sleipner dataset. That part is not reproducible in this workspace because the paper PDF is present but the seismic cube, angle gathers, and well data are not.

The app therefore reproduces the synthetic study and the Bayesian mechanics exactly where the publication provides enough information.

Published field-data conclusions:

- Acoustic impedance is the best constrained field parameter.
- Density remains weakly resolved.
- The field result agrees qualitatively with the available well logs, but the posterior uncertainty stays high.
            """
        )


@st.cache_resource(show_spinner=False)
def _cached_result(well_name: str, noise_label: str):
    well = load_well_log(well_name)
    noise = default_noise_specs()[noise_label]
    return run_synthetic_inversion(well, CORRELATIONS[well_name], noise, default_settings())


def _well_figure(well) -> go.Figure:
    figure = make_subplots(1, 3, subplot_titles=["Vp", "Vs", "Density"])
    for column, (name, values) in enumerate(
        [("Vp", well.vp), ("Vs", well.vs), ("Density", well.rho)],
        start=1,
    ):
        figure.add_scatter(
            x=values,
            y=well.time_ms,
            mode="lines",
            line=dict(color="#111111", width=2),
            showlegend=False,
            row=1,
            col=column,
        )
        figure.update_yaxes(autorange="reversed", title_text="Time (ms)", row=1, col=column)
    figure.update_layout(template="plotly_white", height=420, margin=dict(l=20, r=20, t=40, b=20))
    return figure


def _gather_figure(gather: np.ndarray, result, title: str) -> go.Figure:
    figure = go.Figure(
        data=go.Heatmap(
            z=gather,
            x=result.settings.time_ms,
            y=result.settings.angle_deg,
            colorscale="Greys",
            reversescale=True,
            showscale=False,
        )
    )
    figure.update_layout(
        title=title,
        template="plotly_white",
        height=420,
        margin=dict(l=20, r=20, t=40, b=20),
        xaxis_title="Time (ms)",
        yaxis_title="Angle (deg.)",
        yaxis_autorange="reversed",
    )
    return figure


def _posterior_figure(result, true_curves: dict[str, np.ndarray], parameters: list[str]) -> go.Figure:
    figure = make_subplots(rows=1, cols=len(parameters), subplot_titles=[PARAMETER_LABELS[param] for param in parameters])
    for column, parameter in enumerate(parameters, start=1):
        posterior = result.posterior_estimates[parameter]
        prior = result.prior_estimates[parameter]
        figure.add_scatter(
            x=prior.lower_95,
            y=result.well.time_ms,
            mode="lines",
            line=dict(color="#cf4b3c", width=1, dash="dot"),
            showlegend=False,
            row=1,
            col=column,
        )
        figure.add_scatter(
            x=prior.upper_95,
            y=result.well.time_ms,
            mode="lines",
            line=dict(color="#cf4b3c", width=1, dash="dot"),
            showlegend=False,
            row=1,
            col=column,
        )
        figure.add_scatter(
            x=posterior.lower_95,
            y=result.well.time_ms,
            mode="lines",
            line=dict(color="#61a5ff", width=0.5),
            fill=None,
            showlegend=False,
            row=1,
            col=column,
        )
        figure.add_scatter(
            x=posterior.upper_95,
            y=result.well.time_ms,
            mode="lines",
            line=dict(color="#61a5ff", width=0.5),
            fill="tonextx",
            fillcolor="rgba(97,165,255,0.18)",
            showlegend=False,
            row=1,
            col=column,
        )
        figure.add_scatter(
            x=true_curves[parameter],
            y=result.well.time_ms,
            mode="lines",
            line=dict(color="#111111", width=1.6),
            showlegend=False,
            row=1,
            col=column,
        )
        figure.add_scatter(
            x=posterior.map_values,
            y=result.well.time_ms,
            mode="lines",
            line=dict(color="#0b5ea8", width=2.2),
            showlegend=False,
            row=1,
            col=column,
        )
        figure.update_yaxes(autorange="reversed", title_text="Time (ms)", row=1, col=column)
    figure.update_layout(template="plotly_white", height=460, margin=dict(l=20, r=20, t=40, b=20))
    return figure


def _inject_style() -> None:
    st.markdown(
        """
<style>
:root {
  --paper-bg: #f3ede2;
  --panel-bg: rgba(255, 252, 246, 0.88);
  --ink: #1d1a16;
  --accent: #0b5ea8;
  --warm: #cf4b3c;
}
.stApp {
  background:
    radial-gradient(circle at top left, rgba(11, 94, 168, 0.12), transparent 28%),
    radial-gradient(circle at bottom right, rgba(207, 75, 60, 0.10), transparent 24%),
    linear-gradient(180deg, #f6f0e6 0%, #efe6d7 100%);
  color: var(--ink);
}
[data-testid="stSidebar"] {
  background: rgba(255, 250, 242, 0.9);
}
[data-testid="stVerticalBlock"] > div:has(> .element-container) {
  border-radius: 18px;
}
h1, h2, h3 {
  font-family: "Iowan Old Style", "Palatino Linotype", "Book Antiqua", serif;
  letter-spacing: 0.01em;
}
</style>
        """,
        unsafe_allow_html=True,
    )
