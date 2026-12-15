"""
Unit and smoke tests for channel CIR generators.

Preserves predefined channel configurations and verifies
custom path generation and basic OpenNTN compatibility.
"""

import numpy as np
import pytest

from otfs_sim.phy.channel.generate_channel_cir import (
    DDPathCIRGenerator,
    NTNHardcodedCIRGenerator,
    NTNIntegerDDCIRGenerator,
)


BANDWIDTH = 1e6
NUM_TIME_STEPS = 64

RTOL = 1e-5
ATOL = 1e-6


# Preserve the channel definitions from the pre-migration version.
CHANNEL_CASES = [
    (
        "single",
        [1.0],
        [0],
        [0.0],
    ),
    (
        "static_multipath",
        [1.0, 0.6 + 0.2j],
        [0, 3],
        [0.0, 0.0],
    ),
    (
        "low_doppler",
        [1.0, 0.6 + 0.2j],
        [0, 3],
        [0.0, 2.0],
    ),
    (
        "high_doppler",
        [1.0, 0.6 + 0.2j],
        [0, 3],
        [0.0, 5.0],
    ),
    (
        "fractional_doppler",
        [1.0, 0.6 + 0.2j],
        [0, 3],
        [0.0, 3.5],
    ),
    (
        "ntn_like",
        [1.0, 0.5 + 0.3j, 0.3 + 0.1j, 0.2 + 0.15j],
        [0, 1, 3, 5],
        [2.0, 2.0, 3.0, 2.0],
    ),
]


@pytest.mark.parametrize(
    "case, gains, delays, dopplers",
    CHANNEL_CASES,
    ids=[case[0] for case in CHANNEL_CASES],
)
def test_predefined_channel_paths(case, gains, delays, dopplers):
    """Verify that predefined channel parameters remain unchanged."""

    generator = DDPathCIRGenerator(channel_case=case)

    np.testing.assert_allclose(
        generator.g_i.detach().cpu().numpy(),
        gains,
        rtol=RTOL,
        atol=ATOL,
    )

    np.testing.assert_array_equal(
        generator.l_i.detach().cpu().numpy(),
        delays,
    )

    np.testing.assert_allclose(
        generator.k_i.detach().cpu().numpy(),
        dopplers,
        rtol=RTOL,
        atol=ATOL,
    )


def test_custom_channel_generation():
    """Compare a custom generated CIR against a NumPy reference."""

    gains = np.array([0.8, 0.3j])
    delays = np.array([0, 3])
    dopplers = np.array([1.0, -2.5])

    generator = DDPathCIRGenerator(
        g_i=gains.tolist(),
        l_i=delays.tolist(),
        k_i=dopplers.tolist(),
    )

    a, tau = generator(
        batch_size=1,
        num_time_steps=NUM_TIME_STEPS,
        bandwidth=BANDWIDTH,
    )

    # Expected Sionna CIR tensor dimensions.
    assert tuple(a.shape) == (
        1, 1, 1, 1, 1, 2, NUM_TIME_STEPS
    )

    assert tuple(tau.shape) == (1, 1, 1, 2)

    q = np.arange(NUM_TIME_STEPS)

    # Reconstruct each path using the existing Doppler convention.
    a_ref = gains[:, None] * np.exp(
        2j * np.pi
        * dopplers[:, None]
        * (q[None, :] - delays[:, None])
        / NUM_TIME_STEPS
    )

    np.testing.assert_allclose(
        a.detach().cpu().numpy()[0, 0, 0, 0, 0],
        a_ref,
        rtol=RTOL,
        atol=ATOL,
    )

    np.testing.assert_allclose(
        tau.detach().cpu().numpy().flatten(),
        delays / BANDWIDTH,
        rtol=RTOL,
        atol=1e-12,
    )


@pytest.mark.parametrize(
    "generator_class",
    [NTNHardcodedCIRGenerator, NTNIntegerDDCIRGenerator],
    ids=["ntn", "integer_dd_ntn"],
)
def test_ntn_channel_generation(generator_class):
    """Verify that OpenNTN generators produce valid SISO CIRs."""

    generator = generator_class(scenario="dur")

    a, tau = generator(
        batch_size=1,
        num_time_steps=NUM_TIME_STEPS,
        bandwidth=BANDWIDTH,
    )

    a = a.detach().cpu().numpy()
    tau = tau.detach().cpu().numpy()

    # The number of propagation paths is scenario-dependent.
    num_paths = a.shape[-2]

    assert num_paths > 0

    assert a.shape == (
        1, 1, 1, 1, 1, num_paths, NUM_TIME_STEPS
    )

    assert tau.shape == (1, 1, 1, num_paths)

    assert np.all(np.isfinite(a))
    assert np.all(np.isfinite(tau))
    assert np.all(tau >= 0)
    assert np.any(np.abs(a) > 0)