from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import fitz
import numpy as np
from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parents[2]
PDF_PATH = PROJECT_ROOT / "buomgeophy2003a.pdf"
EXTRACT_DIR = PROJECT_ROOT / "outputs" / "paper_extract"


@dataclass(frozen=True)
class FigureReference:
    name: str
    page: int
    image_index: int


@dataclass(frozen=True)
class PanelDigitizer:
    axis_x: int
    background_x: int
    value_min: float
    value_max: float
    background_value: float


@dataclass(frozen=True)
class WellDigitizer:
    name: str
    page: int
    image_index: int
    y_min: int
    y_max: int
    time_min_ms: float
    time_max_ms: float
    sample_step_ms: float
    vp: PanelDigitizer
    vs: PanelDigitizer
    rho: PanelDigitizer


FIGURE_REFERENCES: dict[str, FigureReference] = {
    "well_a": FigureReference("well_a", page=2, image_index=0),
    "well_b": FigureReference("well_b", page=3, image_index=0),
    "model_a_forward": FigureReference("model_a_forward", page=3, image_index=1),
    "model_b_forward": FigureReference("model_b_forward", page=3, image_index=2),
    "model_a_noise": FigureReference("model_a_noise", page=3, image_index=3),
    "posterior_a_snr_1e5": FigureReference("posterior_a_snr_1e5", page=4, image_index=0),
    "posterior_a_snr_5": FigureReference("posterior_a_snr_5", page=5, image_index=0),
    "posterior_b_snr_5_realisations": FigureReference(
        "posterior_b_snr_5_realisations", page=6, image_index=0
    ),
}


WELL_DIGITIZERS: dict[str, WellDigitizer] = {
    "A": WellDigitizer(
        name="A",
        page=2,
        image_index=0,
        y_min=61,
        y_max=987,
        time_min_ms=2100.0,
        time_max_ms=2300.0,
        sample_step_ms=2.0,
        vp=PanelDigitizer(149, 394, 2000.0, 4000.0, 3000.0),
        vs=PanelDigitizer(798, 961, 1000.0, 2500.0, 1500.0),
        rho=PanelDigitizer(1445, 1691, 1500.0, 3000.0, 2250.0),
    ),
    "B": WellDigitizer(
        name="B",
        page=3,
        image_index=0,
        y_min=61,
        y_max=987,
        time_min_ms=2100.0,
        time_max_ms=2300.0,
        sample_step_ms=2.0,
        vp=PanelDigitizer(149, 394, 2000.0, 4000.0, 3000.0),
        vs=PanelDigitizer(798, 961, 1000.0, 2500.0, 1500.0),
        rho=PanelDigitizer(1445, 1691, 1500.0, 3000.0, 2250.0),
    ),
}


@dataclass(frozen=True)
class WellLog:
    name: str
    time_ms: np.ndarray
    vp: np.ndarray
    vs: np.ndarray
    rho: np.ndarray


def extract_reference_image(name: str, output_dir: Path | None = None) -> Path:
    if name not in FIGURE_REFERENCES:
        raise KeyError(f"Unknown figure reference: {name}")

    ref = FIGURE_REFERENCES[name]
    output_dir = output_dir or EXTRACT_DIR
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{ref.name}.png"
    if output_path.exists():
        return output_path

    document = fitz.open(PDF_PATH)
    page = document[ref.page - 1]
    image_info = page.get_image_info(xrefs=True)[ref.image_index]
    pixmap = fitz.Pixmap(document, image_info["xref"])
    if pixmap.alpha:
        pixmap = fitz.Pixmap(fitz.csRGB, pixmap)
    pixmap.save(output_path)
    return output_path


@lru_cache(maxsize=4)
def load_well_log(name: str) -> WellLog:
    if name not in WELL_DIGITIZERS:
        raise KeyError(f"Unknown well name: {name}")

    config = WELL_DIGITIZERS[name]
    image_path = extract_reference_image(f"well_{name.lower()}")
    image = Image.open(image_path).convert("L")
    grayscale = np.array(image)
    black = grayscale < 120

    time_ms = np.arange(
        config.time_min_ms,
        config.time_max_ms + 0.5 * config.sample_step_ms,
        config.sample_step_ms,
    )

    vp = _digitize_panel(black, config, config.vp)
    vs = _digitize_panel(black, config, config.vs)
    rho = _digitize_panel(black, config, config.rho)
    return WellLog(name=name, time_ms=time_ms, vp=vp, vs=vs, rho=rho)


def _digitize_panel(
    black_pixels: np.ndarray,
    well_config: WellDigitizer,
    panel: PanelDigitizer,
) -> np.ndarray:
    x_scale = (panel.background_x - panel.axis_x) / (
        panel.background_value - panel.value_min
    )
    x_max = int(round(panel.axis_x + x_scale * (panel.value_max - panel.value_min)))

    tracked_x: list[float] = []
    previous_x: float | None = None
    for y in range(well_config.y_min, well_config.y_max + 1):
        x_positions = np.where(black_pixels[y, panel.axis_x + 5 : x_max + 1])[0]
        x_positions = x_positions + panel.axis_x + 5
        x_positions = x_positions[
            (x_positions < panel.background_x - 3)
            | (x_positions > panel.background_x + 3)
        ]
        x_positions = x_positions[x_positions > panel.axis_x + 15]
        if x_positions.size == 0:
            tracked_x.append(np.nan if previous_x is None else previous_x)
            continue

        split_points = np.where(np.diff(x_positions) > 1)[0] + 1
        groups = np.split(x_positions, split_points)
        centers = np.array([int(np.median(group)) for group in groups])
        if previous_x is None:
            chosen = float(centers[len(centers) // 2])
        else:
            chosen = float(centers[np.argmin(np.abs(centers - previous_x))])
        previous_x = chosen
        tracked_x.append(chosen)

    row_indices = np.arange(well_config.y_min, well_config.y_max + 1)
    time_by_row = np.interp(
        row_indices,
        [well_config.y_min, well_config.y_max],
        [well_config.time_min_ms, well_config.time_max_ms],
    )
    values_by_row = panel.value_min + (np.array(tracked_x) - panel.axis_x) / x_scale
    return np.interp(
        np.arange(
            well_config.time_min_ms,
            well_config.time_max_ms + 0.5 * well_config.sample_step_ms,
            well_config.sample_step_ms,
        ),
        time_by_row,
        values_by_row,
    )
