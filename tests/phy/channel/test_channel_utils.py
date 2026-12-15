"""
Unit tests for channel representation conversions.

Validates channel dimensions, delay conversion, Doppler
phase evolution and consistency between representations.
"""

import numpy as np
import torch
import pytest

from otfs_sim.phy.channel.channel_utils import (
    get_l_tot,
    get_required_num_cir_time_steps,
    dd_paths_to_gs,
    dd_paths_to_cir,
    dd_paths_to_h_time,
    h_time_to_gs,
)


BANDWIDTH = 1e6
NUM_SAMPLES = 64

RTOL = 1e-5
ATOL = 1e-6

# Deterministic paths, including two paths sharing a delay.
GAINS = np.array([0.8, 0.3j, 0.2], dtype=np.complex64)
DELAYS = np.array([0, 3, 3], dtype=np.int32)
DOPPLERS = np.array([0, 2, -1.5], dtype=np.float32)


@pytest.mark.parametrize(
    "l_min, l_max, expected",
    [
        (0, 0, 1),
        (0, 3, 4),
        (-6, 10, 17),
    ],
)
def test_channel_dimensions(l_min, l_max, expected):
    """Verify delay-tap count and required CIR duration."""

    assert get_l_tot(l_min, l_max) == expected

    assert get_required_num_cir_time_steps(
        NUM_SAMPLES, l_min, l_max
    ) == NUM_SAMPLES + expected - 1


def test_dd_paths_to_gs():
    """Compare the textbook DT channel against a NumPy reference."""

    gs = dd_paths_to_gs(
        num_time_samples=NUM_SAMPLES,
        g_i=GAINS,
        l_i=DELAYS,
        k_i=DOPPLERS,
    ).detach().cpu().numpy()

    q = np.arange(NUM_SAMPLES)

    gs_ref = np.zeros(
        (max(DELAYS) + 1, NUM_SAMPLES),
        dtype=np.complex128,
    )

    # Accumulate contributions from paths sharing a delay.
    for g, l, k in zip(GAINS, DELAYS, DOPPLERS):
        gs_ref[l, :] += g * np.exp(
            2j * np.pi * k * (q - l) / NUM_SAMPLES
        )

    np.testing.assert_allclose(
        gs,
        gs_ref,
        rtol=RTOL,
        atol=ATOL,
    )


def test_dd_paths_to_cir():
    """Verify CIR dimensions, delays and complex path coefficients."""

    a, tau = dd_paths_to_cir(
        num_time_steps=NUM_SAMPLES,
        bandwidth=BANDWIDTH,
        g_i=GAINS,
        l_i=DELAYS,
        k_i=DOPPLERS,
        batch_size=1,
    )

    num_paths = len(GAINS)

    assert tuple(a.shape) == (
        1, 1, 1, 1, 1, num_paths, NUM_SAMPLES
    )

    assert tuple(tau.shape) == (1, 1, 1, num_paths)

    # Convert delays from samples to seconds.
    tau_ref = DELAYS / BANDWIDTH

    np.testing.assert_allclose(
        tau.detach().cpu().numpy().flatten(),
        tau_ref,
        rtol=RTOL,
        atol=1e-12,
    )

    q = np.arange(NUM_SAMPLES)

    # Independent reference for the time evolution of each path.
    a_ref = GAINS[:, None] * np.exp(
        2j * np.pi
        * DOPPLERS[:, None]
        * (q[None, :] - DELAYS[:, None])
        / NUM_SAMPLES
    )

    np.testing.assert_allclose(
        a.detach().cpu().numpy()[0, 0, 0, 0, 0],
        a_ref,
        rtol=RTOL,
        atol=ATOL,
    )


def test_dd_paths_to_h_time():
    """Verify CIR discretization for integer-delay paths."""

    h_time, a, tau, l_min, l_max = dd_paths_to_h_time(
        g_i=GAINS,
        l_i=DELAYS,
        k_i=DOPPLERS,
        bandwidth=BANDWIDTH,
        num_time_samples=NUM_SAMPLES,
        batch_size=1,
        normalize=False,
    )

    assert l_min == 0
    assert l_max == max(DELAYS)

    num_steps = NUM_SAMPLES + l_max

    assert tuple(h_time.shape) == (
        1, 1, 1, 1, 1, num_steps, l_max + 1
    )

    h_ref = np.zeros(
        (num_steps, l_max + 1),
        dtype=np.complex128,
    )

    # Integer delays require no fractional-delay interpolation.
    # Paths at the same delay contribute to the same tap.
    a_paths = a.detach().cpu().numpy()[0, 0, 0, 0, 0]

    for p, l in enumerate(DELAYS):
        h_ref[:, l] += a_paths[p, :]

    np.testing.assert_allclose(
        h_time.detach().cpu().numpy()[0, 0, 0, 0, 0],
        h_ref,
        rtol=RTOL,
        atol=ATOL,
    )


def test_h_time_to_gs():
    """Verify extraction and axis ordering of the delay-time channel."""

    rng = np.random.default_rng(42)

    shape = (1, 1, 1, 1, 1, NUM_SAMPLES + 3, 4)

    h_time = (
        rng.standard_normal(shape)
        + 1j * rng.standard_normal(shape)
    ).astype(np.complex64)

    gs = h_time_to_gs(
        h_time=torch.as_tensor(h_time),
        num_time_samples=NUM_SAMPLES,
    ).detach().cpu().numpy()

    # Extract the SISO link, truncate time and transpose
    # from [time, delay] to [delay, time].
    gs_ref = h_time[
        0, 0, 0, 0, 0, :NUM_SAMPLES, :
    ].T

    np.testing.assert_array_equal(gs, gs_ref)