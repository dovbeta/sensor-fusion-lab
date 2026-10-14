"""Tracker parameter suggestions shared by the Phase 3 and Phase 4 pages."""

from __future__ import annotations


def suggested_parameters(sensor: dict) -> dict:
    """Starting values derived from the sensor's *published* characteristics
    (rate and reported σ) - metadata an algorithm may legitimately use."""
    period = 1.0 / sensor["rate_hz"]
    reported = sensor["reported_std"] or sensor["noise_std"]
    sigma = max(reported)
    return {
        "q": 1.0,
        "gate": round(max(10.0, 5.0 * sigma), 1),
        "gate_p": 0.99,
        "v_std": 20.0,
        "confirm": 3,
        "tentative_timeout": round(2.5 * period, 2),
        "confirmed_timeout": round(5.5 * period, 2),
    }
