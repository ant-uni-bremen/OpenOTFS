"""
NMSE regression tests against the pre-migration implementation.

Compares mean channel reconstruction errors while accounting
for statistical variation between computational backends.
"""

import json
from pathlib import Path

import numpy as np
import pytest

from tests.regression.capture_nmse import capture_nmse


REFERENCE_PATH = (
    Path(__file__).parent / "references" / "nmse_v1.json"
)

SIGMA_MULTIPLIER = 4
REL_TOLERANCE = 0.05
ABS_TOLERANCE = 1e-8


def result_key(result):
    """Uniquely identify an NMSE benchmark configuration."""

    return (
        result["waveform"],
        result["channel"],
        result["ebno_db"],
    )


def calculate_tolerance(reference, current):
    """Estimate the uncertainty of the difference between NMSE means."""

    # Combined standard error of two independent sample means.
    standard_error = np.sqrt(
        reference["nmse_std"]**2 / reference["num_frames"]
        + current["nmse_std"]**2 / current["num_frames"]
    )

    return max(
        SIGMA_MULTIPLIER * standard_error,
        REL_TOLERANCE * reference["nmse_mean"],
        ABS_TOLERANCE,
    )


@pytest.mark.slow
def test_nmse_regression():
    """Compare current channel estimation accuracy with the baseline."""

    with REFERENCE_PATH.open() as file:
        baseline = json.load(file)

    references = {
        result_key(r): r for r in baseline["results"]
    }

    current = {
        result_key(r): r for r in capture_nmse()
    }

    assert references.keys() == current.keys(), (
        "NMSE benchmark configurations differ from the baseline."
    )

    failures = []

    for key, reference in references.items():

        result = current[key]

        tolerance = calculate_tolerance(reference, result)

        difference = abs(
            result["nmse_mean"] - reference["nmse_mean"]
        )

        # Report all discrepancies in a single test execution.
        if not np.isfinite(difference) or difference > tolerance:
            failures.append(
                f"{key}: "
                f"reference={reference['nmse_mean']:.4e}, "
                f"current={result['nmse_mean']:.4e}, "
                f"difference={difference:.4e}, "
                f"tolerance={tolerance:.4e}"
            )

    assert not failures, (
        "NMSE regression detected:\n" + "\n".join(failures)
    )