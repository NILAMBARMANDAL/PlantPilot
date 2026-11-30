"""Process-calculation tools the agent can call directly, instead of (or in
addition to) retrieving text - for the class of questions that are actually
arithmetic once the relevant threshold/value has been retrieved from a
document (e.g. "we're reading 210 ppm, how far is that from the Tier-1
threshold?").
"""
from __future__ import annotations

from dataclasses import dataclass

_UNIT_TO_BAR = {"bar": 1.0, "psi": 0.0689476, "kpa": 0.01, "mpa": 10.0}


@dataclass
class ExposureMargin:
    current: float
    threshold: float
    unit: str
    margin_absolute: float
    margin_pct: float
    exceeds_threshold: bool


def exposure_margin(current: float, threshold: float, unit: str = "ppm") -> ExposureMargin:
    """How far a current reading is from a regulatory/alarm threshold."""
    margin_absolute = threshold - current
    margin_pct = (margin_absolute / threshold * 100.0) if threshold != 0 else float("nan")
    return ExposureMargin(
        current=current,
        threshold=threshold,
        unit=unit,
        margin_absolute=margin_absolute,
        margin_pct=margin_pct,
        exceeds_threshold=current > threshold,
    )


def convert_pressure(value: float, from_unit: str, to_unit: str) -> float:
    """Convert a pressure value between bar / psi / kPa / MPa."""
    from_unit, to_unit = from_unit.lower(), to_unit.lower()
    if from_unit not in _UNIT_TO_BAR or to_unit not in _UNIT_TO_BAR:
        raise ValueError(f"Unsupported pressure unit (supported: {list(_UNIT_TO_BAR)})")
    bar_value = value * _UNIT_TO_BAR[from_unit]
    return bar_value / _UNIT_TO_BAR[to_unit]


def relief_valve_overpressure_check(set_pressure: float, design_pressure: float, max_allowed_pct: float = 110.0) -> dict:
    """API 520/521-style check: relieving pressure must not exceed
    `max_allowed_pct` of the vessel's design pressure."""
    allowed_pressure = design_pressure * max_allowed_pct / 100.0
    return {
        "set_pressure": set_pressure,
        "design_pressure": design_pressure,
        "allowed_pressure": allowed_pressure,
        "within_limit": set_pressure <= allowed_pressure,
        "headroom_pct": (allowed_pressure - set_pressure) / design_pressure * 100.0,
    }


TOOLS = {
    "exposure_margin": exposure_margin,
    "convert_pressure": convert_pressure,
    "relief_valve_overpressure_check": relief_valve_overpressure_check,
}
