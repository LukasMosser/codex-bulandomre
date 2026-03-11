from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.linalg import block_diag, cho_factor, cho_solve

from .paper import WellLog


PAPER_TABLE_A: dict[str, dict[str, float]] = {
    "1e5": {"vp": 71.0, "vs": 66.0, "rho": 58.0, "zp": 79.0, "zs": 75.0, "ratio": 78.0},
    "15": {"vp": 37.0, "vs": 20.0, "rho": 12.0, "zp": 46.0, "zs": 26.0, "ratio": 39.0},
    "5": {"vp": 33.0, "vs": 11.0, "rho": 8.0, "zp": 40.0, "zs": 11.0, "ratio": 30.0},
    "1": {"vp": 21.0, "vs": 3.0, "rho": 4.0, "zp": 25.0, "zs": 3.0, "ratio": 17.0},
}

PAPER_TABLE_B: dict[str, dict[str, float]] = {
    "1e5": {"vp": 77.0, "vs": 73.0, "rho": 69.0, "zp": 81.0, "zs": 78.0, "ratio": 75.0},
    "15": {"vp": 45.0, "vs": 29.0, "rho": 33.0, "zp": 49.0, "zs": 36.0, "ratio": 22.0},
    "5": {"vp": 39.0, "vs": 21.0, "rho": 28.0, "zp": 41.0, "zs": 26.0, "ratio": 16.0},
    "1": {"vp": 25.0, "vs": 12.0, "rho": 20.0, "zp": 27.0, "zs": 17.0, "ratio": 7.0},
}


@dataclass(frozen=True)
class SyntheticSettings:
    time_ms: np.ndarray
    angle_deg: np.ndarray
    wavelet_hz: float = 25.0
    temporal_range_ms: float = 5.0
    angle_noise_range_deg: float = 20.0
    prior_mean_logs: tuple[float, float, float] = (
        float(np.log(3000.0)),
        float(np.log(1500.0)),
        float(np.log(2250.0)),
    )
    prior_variances: tuple[float, float, float] = (0.0074, 0.0074, 0.0024)

    @property
    def dt_s(self) -> float:
        return float(np.mean(np.diff(self.time_ms)) / 1000.0)


@dataclass(frozen=True)
class NoiseSpec:
    label: str
    sigma_white: float
    sigma_colored: float


@dataclass(frozen=True)
class ParameterEstimate:
    map_values: np.ndarray
    lower_95: np.ndarray
    upper_95: np.ndarray
    log_mean: np.ndarray
    log_variance: np.ndarray

    @property
    def width_95(self) -> np.ndarray:
        return self.upper_95 - self.lower_95


@dataclass(frozen=True)
class SyntheticResult:
    well: WellLog
    settings: SyntheticSettings
    noise: NoiseSpec
    weak_gather: np.ndarray
    exact_gather: np.ndarray
    observed_gather: np.ndarray
    prior_estimates: dict[str, ParameterEstimate]
    posterior_estimates: dict[str, ParameterEstimate]
    prior_mean_vector: np.ndarray
    prior_covariance: np.ndarray
    posterior_mean_vector: np.ndarray
    posterior_covariance: np.ndarray
    interval_reduction: dict[str, float]
    modeling_error: float


def default_settings() -> SyntheticSettings:
    return SyntheticSettings(
        time_ms=np.arange(2100.0, 2300.0 + 1.0, 2.0),
        angle_deg=np.arange(0.0, 33.0, 4.0),
    )


def default_noise_specs() -> dict[str, NoiseSpec]:
    specs = {
        "1e5": 0.00005,
        "15": 0.008,
        "5": 0.015,
        "1": 0.03,
    }
    return {
        label: NoiseSpec(label=label, sigma_white=value, sigma_colored=value)
        for label, value in specs.items()
    }


def run_synthetic_inversion(
    well: WellLog,
    correlation: float,
    noise: NoiseSpec,
    settings: SyntheticSettings | None = None,
    seed: int = 7,
) -> SyntheticResult:
    settings = settings or default_settings()
    n_samples = settings.time_ms.size
    n_angles = settings.angle_deg.size

    prior_mean_vector = build_prior_mean(settings, n_samples)
    prior_covariance = build_prior_covariance(settings, n_samples, correlation)

    wavelet = ricker_wavelet(settings.wavelet_hz, settings.dt_s)
    wavelet_matrix = convolution_matrix(wavelet, n_samples)
    forward_operator = build_forward_operator(settings, n_samples, wavelet_matrix)

    weak_gather = forward_operator @ stack_logs(well)
    weak_gather = weak_gather.reshape(n_angles, n_samples)
    exact_gather = exact_zoeppritz_gather(well, settings, wavelet_matrix)
    modeling_error = float(
        np.sum((weak_gather - exact_gather) ** 2) / np.sum(exact_gather**2)
    )

    noise_cov = build_noise_covariance(settings, wavelet_matrix, noise)
    observed_gather = sample_observed_gather(exact_gather, wavelet_matrix, settings, noise, seed)

    posterior_mean_vector, posterior_covariance = linear_gaussian_posterior(
        prior_mean_vector,
        prior_covariance,
        forward_operator,
        noise_cov,
        observed_gather.reshape(-1),
    )

    prior_estimates = parameter_estimates(prior_mean_vector, prior_covariance)
    posterior_estimates = parameter_estimates(
        posterior_mean_vector,
        posterior_covariance,
    )
    interval_reduction = summarize_interval_reduction(
        prior_estimates,
        posterior_estimates,
    )

    return SyntheticResult(
        well=well,
        settings=settings,
        noise=noise,
        weak_gather=weak_gather,
        exact_gather=exact_gather,
        observed_gather=observed_gather,
        prior_estimates=prior_estimates,
        posterior_estimates=posterior_estimates,
        prior_mean_vector=prior_mean_vector,
        prior_covariance=prior_covariance,
        posterior_mean_vector=posterior_mean_vector,
        posterior_covariance=posterior_covariance,
        interval_reduction=interval_reduction,
        modeling_error=modeling_error,
    )


def build_prior_mean(settings: SyntheticSettings, n_samples: int) -> np.ndarray:
    return np.concatenate(
        [np.full(n_samples, mean_value) for mean_value in settings.prior_mean_logs]
    )


def build_prior_covariance(
    settings: SyntheticSettings,
    n_samples: int,
    correlation: float,
) -> np.ndarray:
    sigma_vp, sigma_vs, sigma_rho = settings.prior_variances
    sigma0 = np.array(
        [
            [sigma_vp, correlation * np.sqrt(sigma_vp * sigma_vs), correlation * np.sqrt(sigma_vp * sigma_rho)],
            [correlation * np.sqrt(sigma_vp * sigma_vs), sigma_vs, correlation * np.sqrt(sigma_vs * sigma_rho)],
            [correlation * np.sqrt(sigma_vp * sigma_rho), correlation * np.sqrt(sigma_vs * sigma_rho), sigma_rho],
        ]
    )
    tau = np.abs(np.subtract.outer(settings.time_ms, settings.time_ms))
    temporal = np.exp(-((tau / settings.temporal_range_ms) ** 2))
    return np.kron(sigma0, temporal)


def ricker_wavelet(frequency_hz: float, dt_s: float, half_width_s: float = 0.04) -> np.ndarray:
    time = np.arange(-half_width_s, half_width_s + 0.5 * dt_s, dt_s)
    squared = (np.pi * frequency_hz * time) ** 2
    wavelet = (1.0 - 2.0 * squared) * np.exp(-squared)
    return wavelet / np.max(np.abs(wavelet))


def convolution_matrix(wavelet: np.ndarray, n_samples: int) -> np.ndarray:
    matrix = np.zeros((n_samples, n_samples))
    center = len(wavelet) // 2
    for row in range(n_samples):
        for wavelet_index, coefficient in enumerate(wavelet):
            column = row - (wavelet_index - center)
            if 0 <= column < n_samples:
                matrix[row, column] += coefficient
    return matrix


def difference_matrix(n_samples: int) -> np.ndarray:
    matrix = np.zeros((n_samples, n_samples))
    for row in range(1, n_samples):
        matrix[row, row] = 1.0
        matrix[row, row - 1] = -1.0
    return matrix


def build_forward_operator(
    settings: SyntheticSettings,
    n_samples: int,
    wavelet_matrix: np.ndarray,
) -> np.ndarray:
    mean_vp = float(np.exp(settings.prior_mean_logs[0]))
    mean_vs = float(np.exp(settings.prior_mean_logs[1]))
    a_vp, a_vs, a_rho = angle_coefficients(settings.angle_deg, mean_vp, mean_vs)
    reflectivity_rows = []
    for coefficient_vp, coefficient_vs, coefficient_rho in zip(a_vp, a_vs, a_rho):
        reflectivity_rows.append(
            np.hstack(
                [
                    np.eye(n_samples) * coefficient_vp,
                    np.eye(n_samples) * coefficient_vs,
                    np.eye(n_samples) * coefficient_rho,
                ]
            )
        )
    reflectivity_matrix = np.vstack(reflectivity_rows)
    stacked_wavelet = np.kron(np.eye(settings.angle_deg.size), wavelet_matrix)
    derivative = block_diag(
        difference_matrix(n_samples),
        difference_matrix(n_samples),
        difference_matrix(n_samples),
    )
    return stacked_wavelet @ reflectivity_matrix @ derivative


def angle_coefficients(
    angles_deg: np.ndarray,
    mean_vp: float,
    mean_vs: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    theta = np.deg2rad(angles_deg)
    ratio = (mean_vs / mean_vp) ** 2
    a_vp = 0.5 * (1.0 + np.tan(theta) ** 2)
    a_vs = -4.0 * ratio * np.sin(theta) ** 2
    a_rho = 0.5 * (1.0 - 4.0 * ratio * np.sin(theta) ** 2)
    return a_vp, a_vs, a_rho


def exact_zoeppritz_gather(
    well: WellLog,
    settings: SyntheticSettings,
    wavelet_matrix: np.ndarray,
) -> np.ndarray:
    traces = []
    for angle in settings.angle_deg:
        reflection = np.zeros_like(well.vp)
        reflection[1:] = zoeppritz_pp(
            well.vp[:-1],
            well.vs[:-1],
            well.rho[:-1],
            well.vp[1:],
            well.vs[1:],
            well.rho[1:],
            angle,
        )
        traces.append(wavelet_matrix @ reflection)
    return np.vstack(traces)


def zoeppritz_pp(
    vp1: np.ndarray,
    vs1: np.ndarray,
    rho1: np.ndarray,
    vp2: np.ndarray,
    vs2: np.ndarray,
    rho2: np.ndarray,
    angle_deg: float,
) -> np.ndarray:
    theta1 = np.deg2rad(angle_deg)
    sin_theta1 = np.sin(theta1)
    ray_parameter = sin_theta1 / vp1

    theta2 = np.arcsin(np.clip(ray_parameter * vp2, -0.999999, 0.999999))
    phi1 = np.arcsin(np.clip(ray_parameter * vs1, -0.999999, 0.999999))
    phi2 = np.arcsin(np.clip(ray_parameter * vs2, -0.999999, 0.999999))

    sin_phi1 = np.sin(phi1)
    sin_phi2 = np.sin(phi2)
    cos_theta1 = np.cos(theta1)
    cos_theta2 = np.cos(theta2)
    cos_phi1 = np.cos(phi1)
    cos_phi2 = np.cos(phi2)

    a = rho2 * (1.0 - 2.0 * sin_phi2**2) - rho1 * (1.0 - 2.0 * sin_phi1**2)
    b = rho2 * (1.0 - 2.0 * sin_phi2**2) + 2.0 * rho1 * sin_phi1**2
    c = rho1 * (1.0 - 2.0 * sin_phi1**2) + 2.0 * rho2 * sin_phi2**2
    d = 2.0 * (rho2 * vs2**2 - rho1 * vs1**2)

    e = b * cos_theta1 / vp1 + c * cos_theta2 / vp2
    f = b * cos_phi1 / vs1 + c * cos_phi2 / vs2
    g = a - d * cos_theta1 / vp1 * cos_phi2 / vs2
    h = a - d * cos_theta2 / vp2 * cos_phi1 / vs1
    denominator = e * f + g * h * ray_parameter**2
    numerator = (
        f * (b * cos_theta1 / vp1 - c * cos_theta2 / vp2)
        - h * ray_parameter**2 * (a + d * cos_theta1 / vp1 * cos_phi2 / vs2)
    )
    return numerator / denominator


def build_noise_covariance(
    settings: SyntheticSettings,
    wavelet_matrix: np.ndarray,
    noise: NoiseSpec,
) -> np.ndarray:
    angle_lag = np.abs(np.subtract.outer(settings.angle_deg, settings.angle_deg))
    angle_covariance = np.exp(-(angle_lag / settings.angle_noise_range_deg))
    white = noise.sigma_white**2 * np.eye(settings.time_ms.size * settings.angle_deg.size)
    colored = noise.sigma_colored**2 * np.kron(angle_covariance, wavelet_matrix @ wavelet_matrix.T)
    return white + colored


def sample_observed_gather(
    exact_gather: np.ndarray,
    wavelet_matrix: np.ndarray,
    settings: SyntheticSettings,
    noise: NoiseSpec,
    seed: int,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    white = rng.normal(
        0.0,
        noise.sigma_white,
        size=exact_gather.shape,
    )
    angle_lag = np.abs(np.subtract.outer(settings.angle_deg, settings.angle_deg))
    angle_covariance = np.exp(-(angle_lag / settings.angle_noise_range_deg))
    correlated = rng.multivariate_normal(
        mean=np.zeros(settings.angle_deg.size),
        cov=noise.sigma_colored**2 * angle_covariance,
        size=settings.time_ms.size,
    ).T
    colored = correlated @ wavelet_matrix.T
    return exact_gather + white + colored


def linear_gaussian_posterior(
    prior_mean: np.ndarray,
    prior_covariance: np.ndarray,
    forward_operator: np.ndarray,
    noise_covariance: np.ndarray,
    observed_data: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    predicted_data = forward_operator @ prior_mean
    data_covariance = (
        forward_operator @ prior_covariance @ forward_operator.T + noise_covariance
    )
    jitter = 1e-8 * np.eye(data_covariance.shape[0])
    factor = cho_factor(data_covariance + jitter, lower=True, check_finite=False)
    gain = cho_solve(factor, forward_operator @ prior_covariance, check_finite=False).T
    posterior_mean = prior_mean + gain @ (observed_data - predicted_data)
    posterior_covariance = prior_covariance - gain @ forward_operator @ prior_covariance
    posterior_covariance = 0.5 * (posterior_covariance + posterior_covariance.T)
    return posterior_mean, posterior_covariance


def stack_logs(well: WellLog) -> np.ndarray:
    return np.concatenate([np.log(well.vp), np.log(well.vs), np.log(well.rho)])


def parameter_estimates(
    mean_vector: np.ndarray,
    covariance: np.ndarray,
) -> dict[str, ParameterEstimate]:
    n_samples = mean_vector.size // 3
    vp_mean = mean_vector[:n_samples]
    vs_mean = mean_vector[n_samples : 2 * n_samples]
    rho_mean = mean_vector[2 * n_samples :]

    vp_var = np.diag(covariance[:n_samples, :n_samples])
    vs_var = np.diag(covariance[n_samples : 2 * n_samples, n_samples : 2 * n_samples])
    rho_var = np.diag(covariance[2 * n_samples :, 2 * n_samples :])
    vp_rho_cov = np.diag(covariance[:n_samples, 2 * n_samples :])
    vs_rho_cov = np.diag(covariance[n_samples : 2 * n_samples, 2 * n_samples :])
    vp_vs_cov = np.diag(covariance[:n_samples, n_samples : 2 * n_samples])

    estimates = {
        "vp": lognormal_estimate(vp_mean, vp_var),
        "vs": lognormal_estimate(vs_mean, vs_var),
        "rho": lognormal_estimate(rho_mean, rho_var),
        "zp": lognormal_estimate(vp_mean + rho_mean, vp_var + rho_var + 2.0 * vp_rho_cov),
        "zs": lognormal_estimate(vs_mean + rho_mean, vs_var + rho_var + 2.0 * vs_rho_cov),
        "ratio": lognormal_estimate(vp_mean - vs_mean, vp_var + vs_var - 2.0 * vp_vs_cov),
    }
    return estimates


def lognormal_estimate(log_mean: np.ndarray, log_variance: np.ndarray) -> ParameterEstimate:
    log_std = np.sqrt(np.maximum(log_variance, 0.0))
    return ParameterEstimate(
        map_values=np.exp(log_mean - log_variance),
        lower_95=np.exp(log_mean - 1.96 * log_std),
        upper_95=np.exp(log_mean + 1.96 * log_std),
        log_mean=log_mean,
        log_variance=log_variance,
    )


def summarize_interval_reduction(
    prior: dict[str, ParameterEstimate],
    posterior: dict[str, ParameterEstimate],
) -> dict[str, float]:
    summary: dict[str, float] = {}
    for parameter in prior:
        prior_width = float(np.mean(prior[parameter].width_95))
        posterior_width = float(np.mean(posterior[parameter].width_95))
        summary[parameter] = 100.0 * (1.0 - posterior_width / prior_width)
    return summary


def true_parameter_curves(well: WellLog) -> dict[str, np.ndarray]:
    return {
        "vp": well.vp,
        "vs": well.vs,
        "rho": well.rho,
        "zp": well.vp * well.rho,
        "zs": well.vs * well.rho,
        "ratio": well.vp / well.vs,
    }


def posterior_samples(
    mean_vector: np.ndarray,
    covariance: np.ndarray,
    sample_count: int,
    seed: int,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.multivariate_normal(
        mean=mean_vector,
        cov=covariance + 1e-10 * np.eye(mean_vector.size),
        size=sample_count,
    )


def reduction_dataframe(
    reproduced: dict[str, float],
    paper_values: dict[str, float],
) -> pd.DataFrame:
    rows = []
    labels = {
        "vp": "P-wave velocity",
        "vs": "S-wave velocity",
        "rho": "Density",
        "zp": "Acoustic impedance",
        "zs": "Shear impedance",
        "ratio": "Vp/Vs ratio",
    }
    for key, label in labels.items():
        rows.append(
            {
                "parameter": label,
                "paper_percent": paper_values[key],
                "reproduced_percent": round(reproduced[key], 1),
                "difference_percent": round(reproduced[key] - paper_values[key], 1),
            }
        )
    return pd.DataFrame(rows)
