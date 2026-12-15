"""
Unit tests for embedded-pilot OTFS channel estimation.

Validates path detection, delay and Doppler estimation,
complex gain reconstruction and fallback behavior.

Uses deterministic DD observations with integer delay
and Doppler indices to isolate the estimator from the
transmitter and physical channel.
"""

import numpy as np
import tensorflow as tf
import pytest

from otfs_sim.phy.estimators import (
    EmbeddedPilotChannelEstimator,
)


N = 8
M = 16

PILOT_INFO = {
    "pilot_delay_idx": 4,
    "pilot_doppler_idx": 4,
    "pilot_symbol": 2 + 1j,
    "lmax": 3,
    "kmax": 2,
}

NOISE_VARIANCE = 1e-4

RTOL = 1e-5
ATOL = 1e-6


def generate_pilot_observation(paths):
    """Construct a DD observation for known channel paths.

    Each path is represented by (gain, delay, Doppler).

    Returns:
        y_dd: Received grid with shape [1, 1, 1, N, M].
        h_ref: Expected reconstructed channel grid.
    """

    y_dd = np.zeros((N, M), dtype=np.complex64)
    h_ref = np.zeros_like(y_dd)

    mp = PILOT_INFO["pilot_delay_idx"]
    np_ = PILOT_INFO["pilot_doppler_idx"]
    pilot = PILOT_INFO["pilot_symbol"]

    for gain, delay, doppler in paths:

        # Received pilot position after delay and Doppler shifts.
        row = np_ + doppler
        col = mp + delay

        # Phase correction according to the current estimator model.
        phase = np.exp(
            2j * np.pi * (
                doppler * mp / (N * M)
                - np_ * delay / N
            )
        )

        y_dd[row, col] += pilot * gain * phase
        h_ref[row, col] += gain

    return y_dd.reshape(1, 1, 1, N, M), h_ref


@pytest.mark.parametrize(
    "paths",
    [
        [(1.0, 0, 0)],
        [(0.8 + 0.3j, 2, 0)],
        [(0.5 - 0.4j, 0, -2)],
        [
            (0.8, 0, 0),
            (0.3j, 1, 2),
            (0.2 - 0.1j, 3, -1),
        ],
    ],
    ids=[
        "identity",
        "single_delay",
        "single_doppler",
        "multipath",
    ],
)
def test_embedded_pilot_channel_estimation(paths):
    """Verify reconstruction of known channel parameters."""

    y_dd, h_ref = generate_pilot_observation(paths)

    estimator = EmbeddedPilotChannelEstimator(
        num_ofdm_symbols=N,
        fft_size=M,
        pilot_info=PILOT_INFO,
        detection_mode="threshold",
    )

    g_hat, l_hat, k_hat, h_dd_hat = estimator(
        tf.constant(y_dd),
        tf.constant(NOISE_VARIANCE, dtype=tf.float32),
    )

    assert len(g_hat) == len(paths)

    # Sort paths by delay and Doppler so that detection
    # order does not affect the comparison.
    estimated = sorted(
        zip(g_hat.numpy(), l_hat.numpy(), k_hat.numpy()),
        key=lambda p: (p[1], p[2]),
    )

    expected = sorted(
        paths,
        key=lambda p: (p[1], p[2]),
    )

    for actual, reference in zip(estimated, expected):

        g_est, l_est, k_est = actual
        g_ref, l_ref, k_ref = reference

        assert l_est == l_ref
        assert k_est == k_ref

        np.testing.assert_allclose(
            g_est, g_ref, rtol=RTOL, atol=ATOL
        )

    np.testing.assert_allclose(
        h_dd_hat.numpy(),
        h_ref,
        rtol=RTOL,
        atol=ATOL,
    )


def test_embedded_pilot_no_detection_fallback():
    """Verify the current LOS fallback when no paths are detected."""

    y_dd, _ = generate_pilot_observation([])

    estimator = EmbeddedPilotChannelEstimator(
        num_ofdm_symbols=N,
        fft_size=M,
        pilot_info=PILOT_INFO,
        detection_mode="threshold",
    )

    g_hat, l_hat, k_hat, h_dd_hat = estimator(
        tf.constant(y_dd),
        tf.constant(NOISE_VARIANCE, dtype=tf.float32),
    )

    # Current implementation assumes a unit-gain LOS path
    # when the detector finds no valid peaks.
    np.testing.assert_array_equal(g_hat.numpy(), [1 + 0j])
    np.testing.assert_array_equal(l_hat.numpy(), [0])
    np.testing.assert_array_equal(k_hat.numpy(), [0])

    h_ref = np.zeros((N, M), dtype=np.complex64)

    h_ref[
        PILOT_INFO["pilot_doppler_idx"],
        PILOT_INFO["pilot_delay_idx"],
    ] = 1

    np.testing.assert_array_equal(h_dd_hat.numpy(), h_ref)