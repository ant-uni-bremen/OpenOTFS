"""
BER regression tests against the pre-migration implementation.

Uses statistical tolerances rather than exact equality because
random sequences may differ across computational backends.
"""

import json
from pathlib import Path

import numpy as np
import pytest

from tests.regression.capture_baseline import capture_ber


REFERENCE_PATH = (
    Path(__file__).parent / "references" / "ber_v1.json"
)

SIGMA_MULTIPLIER = 4
ABS_TOLERANCE = 0.002


def result_key(result):
    """Uniquely identify a benchmark configuration."""

    return (
        result["waveform"],
        result["channel"],
        result["csi"],
        result["ebno_db"],
    )


def calculate_tolerance(reference, current):
    """Estimate the combined statistical uncertainty of two BERs."""

    n_ref = reference["total_bits"]
    n_new = current["total_bits"]

    # Pooled estimate of the underlying bit error probability.
    p = (
        reference["bit_errors"] + current["bit_errors"]
    ) / (n_ref + n_new)

    variance = p * (1 - p) * (1 / n_ref + 1 / n_new)

    return max(
        SIGMA_MULTIPLIER * np.sqrt(variance),
        ABS_TOLERANCE,
    )


@pytest.mark.slow
def test_ber_regression():
    """Compare current BER performance against the frozen baseline."""

    with REFERENCE_PATH.open() as file:
        baseline = json.load(file)

    references = {
        result_key(r): r for r in baseline["results"]
    }

    current = {
        result_key(r): r for r in capture_ber()
    }

    assert references.keys() == current.keys(), (
        "Benchmark configurations differ from the baseline."
    )

    failures = []

    for key, reference in references.items():

        result = current[key]

        tolerance = calculate_tolerance(reference, result)
        difference = abs(result["ber"] - reference["ber"])

        # Collect all discrepancies rather than stopping at the first.
        if difference > tolerance:
            failures.append(
                f"{key}: "
                f"reference={reference['ber']:.4e}, "
                f"current={result['ber']:.4e}, "
                f"difference={difference:.4e}, "
                f"tolerance={tolerance:.4e}"
            )

    assert not failures, (
        "BER regression detected:\n" + "\n".join(failures)
    )