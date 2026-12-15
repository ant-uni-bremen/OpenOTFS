"""
Unit tests for OTFS modulation and demodulation.

Validates transform invertibility, mathematical correctness,
and energy conservation.

Tensor convention:
    [..., N, M]
    N: Doppler bins / OFDM symbols
    M: Delay bins / subcarriers
"""

import numpy as np
import torch
import pytest

from otfs_sim.phy.otfs import (
    OTFSModulator,
    OTFSDemodulator,
)


# Non-square grids help expose incorrect transform axes.
GRID_SIZES = [(4, 8), (8, 16), (16, 64)]

# Numerical tolerances for single-precision complex operations.
RTOL = 1e-5
ATOL = 1e-6


def generate_test_symbols(N, M):
    """Generate reproducible complex-valued symbols with batch size 1."""
    rng = np.random.default_rng(42)

    shape = (1, N, M)

    return (
        rng.standard_normal(shape)
        + 1j * rng.standard_normal(shape)
    ).astype(np.complex64)


@pytest.mark.parametrize("N, M", GRID_SIZES)
def test_otfs_roundtrip(N, M):
    """Verify that demodulation recovers the transmitted DD symbols."""

    x_dd = generate_test_symbols(N, M)

    x_tf = OTFSModulator()(torch.as_tensor(x_dd))
    x_dd_hat = OTFSDemodulator()(x_tf)

    np.testing.assert_allclose(
        x_dd_hat.numpy(),
        x_dd,
        rtol=RTOL,
        atol=ATOL,
    )


@pytest.mark.parametrize("N, M", GRID_SIZES)
def test_otfs_modulator_numpy_reference(N, M):
    """Compare ISFFT output against an independent NumPy implementation."""

    x_dd = generate_test_symbols(N, M)

    # ISFFT: FFT along delay, IFFT along Doppler.
    # Orthonormal normalization makes both transforms unitary.
    x_tf_ref = np.fft.fft(x_dd, axis=-1, norm="ortho")
    x_tf_ref = np.fft.ifft(x_tf_ref, axis=-2, norm="ortho")

    x_tf = OTFSModulator()(torch.as_tensor(x_dd))

    np.testing.assert_allclose(
        x_tf.numpy(),
        x_tf_ref,
        rtol=RTOL,
        atol=ATOL,
    )


@pytest.mark.parametrize("N, M", GRID_SIZES)
def test_otfs_demodulator_numpy_reference(N, M):
    """Compare SFFT output against an independent NumPy implementation."""

    x_tf = generate_test_symbols(N, M)

    # SFFT: FFT along Doppler, IFFT along delay.
    x_dd_ref = np.fft.fft(x_tf, axis=-2, norm="ortho")
    x_dd_ref = np.fft.ifft(x_dd_ref, axis=-1, norm="ortho")

    x_dd = OTFSDemodulator()(torch.as_tensor(x_tf))

    np.testing.assert_allclose(
        x_dd.numpy(),
        x_dd_ref,
        rtol=RTOL,
        atol=ATOL,
    )


@pytest.mark.parametrize("N, M", GRID_SIZES)
@pytest.mark.parametrize(
    "transform",
    [OTFSModulator, OTFSDemodulator],
    ids=["modulator", "demodulator"],
)
def test_otfs_energy_conservation(N, M, transform):
    """Verify that both unitary transforms preserve signal energy."""

    x = generate_test_symbols(N, M)
    y = transform()(torch.as_tensor(x)).numpy()

    # Total signal energy according to Parseval's theorem.
    energy_in = np.sum(np.abs(x)**2)
    energy_out = np.sum(np.abs(y)**2)

    np.testing.assert_allclose(
        energy_out,
        energy_in,
        rtol=RTOL,
        atol=ATOL,
    )