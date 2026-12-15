"""
Unit tests for CIR-based time-domain channel application.

Validates delay, Doppler, complex path gains and multipath
superposition using deterministic SISO channels.
"""

import numpy as np
import torch
import pytest

from otfs_sim.phy.channel.apply_channel import (
    ApplyCIRTimeChannel,
)


BANDWIDTH = 1e6
NUM_SAMPLES = 64

RTOL = 1e-5
ATOL = 1e-6


def generate_test_signal():
    """Generate a reproducible complex-valued transmit signal."""

    rng = np.random.default_rng(42)

    return (
        rng.standard_normal(NUM_SAMPLES)
        + 1j * rng.standard_normal(NUM_SAMPLES)
    ).astype(np.complex64)


@pytest.mark.parametrize(
    "gains, delays, dopplers",
    [
        ([1.0], [0], [0.0]),
        ([1.0], [3], [0.0]),
        ([1.0], [0], [5000.0]),
        ([0.8, 0.3j], [0, 3], [2000.0, -5000.0]),
    ],
    ids=[
        "identity",
        "single_delay",
        "single_doppler",
        "multipath",
    ],
)
def test_apply_cir_time_channel(gains, delays, dopplers):
    """Compare channel application against the discrete-time equation."""

    x = generate_test_signal()

    num_paths = len(gains)
    l_max = max(delays)

    # Linear convolution includes additional delayed samples.
    num_output_samples = NUM_SAMPLES + l_max

    # Physical time at each receiver sample.
    t = np.arange(num_output_samples) / BANDWIDTH

    # Construct time-varying CIR coefficients.
    a = (
        np.asarray(gains)[:, None]
        * np.exp(
            2j * np.pi * np.asarray(dopplers)[:, None] * t
        )
    )

    # [batch, rx, rx_ant, tx, tx_ant, paths, time]
    a = a.reshape(
        1, 1, 1, 1, 1, num_paths, num_output_samples
    ).astype(np.complex64)

    # Convert integer sample delays to seconds.
    # Shape: [batch, rx, tx, paths].
    tau = (
        np.asarray(delays, dtype=np.float32) / BANDWIDTH
    ).reshape(1, 1, 1, num_paths)

    channel = ApplyCIRTimeChannel(
        bandwidth=BANDWIDTH,
        l_min=0,
        l_max=l_max,
        normalize=False,
    )

    # Transmit shape: [batch, tx, tx_ant, time].
    y, h_time = channel(
        torch.as_tensor(x.reshape(1, 1, 1, -1)),
        torch.as_tensor(a),
        torch.as_tensor(tau),
    )

    # Independent reference: sum delayed, Doppler-shifted paths.
    y_ref = np.zeros(
        num_output_samples, dtype=np.complex64
    )

    for gain, delay, doppler in zip(
        gains, delays, dopplers
    ):
        indices = np.arange(
            delay, delay + NUM_SAMPLES
        )

        phase = np.exp(
            2j * np.pi * doppler * t[indices]
        )

        y_ref[indices] += gain * phase * x

    assert tuple(y.shape) == (
        1, 1, 1, num_output_samples
    )

    np.testing.assert_allclose(
        y.detach().cpu().numpy()[0, 0, 0],
        y_ref,
        rtol=RTOL,
        atol=ATOL,
    )