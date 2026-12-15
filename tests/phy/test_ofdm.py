"""
Unit tests for custom OFDM modulation and demodulation.

Validates transform correctness, cyclic prefix handling,
serialization and energy conservation.

Tensor conventions:
    Frequency domain: [..., N, M]
    Time domain:      [..., N * (M + CP)]

    N: Number of OFDM symbols
    M: FFT size
    CP: Cyclic prefix length in samples
"""

import numpy as np
import torch
import pytest

from otfs_sim.phy.ofdm import (
    OFDMModulatorCustom,
    OFDMDemodulatorCustom,
)


GRID_SIZES = [(4, 8), (8, 16), (16, 64)]

# Include configurations with and without a cyclic prefix.
CP_LENGTHS = [0, 2, 4]

RTOL = 1e-5
ATOL = 1e-6


def generate_test_symbols(shape):
    """Generate reproducible complex-valued test inputs."""
    rng = np.random.default_rng(42)

    return (
        rng.standard_normal(shape)
        + 1j * rng.standard_normal(shape)
    ).astype(np.complex64)


@pytest.mark.parametrize("N, M", GRID_SIZES)
@pytest.mark.parametrize("cp_length", CP_LENGTHS)
def test_ofdm_roundtrip(N, M, cp_length):
    """Verify symbol recovery with and without a cyclic prefix."""

    x_freq = generate_test_symbols((1, N, M))

    modulator = OFDMModulatorCustom(
        cyclic_prefix_length=cp_length
    )

    demodulator = OFDMDemodulatorCustom(
        fft_size=M,
        cyclic_prefix_length=cp_length,
    )

    x_time = modulator(torch.as_tensor(x_freq))
    x_freq_hat = demodulator(x_time)

    assert tuple(x_time.shape) == (1, N * (M + cp_length))
    assert tuple(x_freq_hat.shape) == (1, N, M)

    np.testing.assert_allclose(
        x_freq_hat.numpy(),
        x_freq,
        rtol=RTOL,
        atol=ATOL,
    )


@pytest.mark.parametrize("N, M", GRID_SIZES)
@pytest.mark.parametrize("cp_length", CP_LENGTHS)
def test_ofdm_modulator_numpy_reference(N, M, cp_length):
    """Compare OFDM modulation against an independent NumPy reference."""

    x_freq = generate_test_symbols((1, N, M))

    # Convert centered subcarrier ordering to standard FFT ordering.
    x_shifted = np.fft.ifftshift(x_freq, axes=-1)

    # Unitary IFFT along the subcarrier dimension.
    x_time_ref = np.fft.ifft(
        x_shifted, axis=-1, norm="ortho"
    )

    # Prepend the last CP samples to each OFDM symbol.
    if cp_length > 0:
        cp = x_time_ref[..., -cp_length:]
        x_time_ref = np.concatenate(
            [cp, x_time_ref], axis=-1
        )

    # Serialize consecutive OFDM symbols.
    x_time_ref = x_time_ref.reshape(1, -1)

    modulator = OFDMModulatorCustom(
        cyclic_prefix_length=cp_length
    )

    x_time = modulator(torch.as_tensor(x_freq)).numpy()

    np.testing.assert_allclose(
        x_time,
        x_time_ref,
        rtol=RTOL,
        atol=ATOL,
    )


@pytest.mark.parametrize("N, M", GRID_SIZES)
@pytest.mark.parametrize("cp_length", CP_LENGTHS)
def test_ofdm_demodulator_numpy_reference(N, M, cp_length):
    """Validate demodulation independently of the modulator."""

    y_time = generate_test_symbols(
        (1, N * (M + cp_length))
    )

    # Separate individual OFDM symbols and discard their CP.
    y_symbols = y_time.reshape(1, N, M + cp_length)
    y_symbols = y_symbols[..., cp_length:]

    # Transform to frequency domain and restore centered ordering.
    y_freq_ref = np.fft.fft(
        y_symbols, axis=-1, norm="ortho"
    )
    y_freq_ref = np.fft.fftshift(y_freq_ref, axes=-1)

    demodulator = OFDMDemodulatorCustom(
        fft_size=M,
        cyclic_prefix_length=cp_length,
    )

    y_freq = demodulator(torch.as_tensor(y_time)).numpy()

    np.testing.assert_allclose(
        y_freq,
        y_freq_ref,
        rtol=RTOL,
        atol=ATOL,
    )


@pytest.mark.parametrize("N, M", GRID_SIZES)
@pytest.mark.parametrize("cp_length", [2, 4])
def test_ofdm_cp_insertion(N, M, cp_length):
    """Verify that each CP duplicates its symbol's final samples."""

    x_freq = generate_test_symbols((1, N, M))

    modulator = OFDMModulatorCustom(
        cyclic_prefix_length=cp_length
    )

    x_time = modulator(torch.as_tensor(x_freq)).numpy()
    x_time = x_time.reshape(1, N, M + cp_length)

    cp = x_time[..., :cp_length]
    symbol_tail = x_time[..., -cp_length:]

    np.testing.assert_array_equal(cp, symbol_tail)


@pytest.mark.parametrize("N, M", GRID_SIZES)
@pytest.mark.parametrize("cp_length", [2, 4])
def test_ofdm_cp_removal(N, M, cp_length):
    """Verify that changing CP samples does not affect demodulation."""

    y_time = generate_test_symbols(
        (1, N, M + cp_length)
    )

    y_modified = y_time.copy()

    # Corrupt only the CP samples.
    y_modified[..., :cp_length] = 100 + 100j

    demodulator = OFDMDemodulatorCustom(
        fft_size=M,
        cyclic_prefix_length=cp_length,
    )

    y_freq = demodulator(
        torch.as_tensor(y_time.reshape(1, -1))
    )

    y_freq_modified = demodulator(
        torch.as_tensor(y_modified.reshape(1, -1))
    )

    np.testing.assert_allclose(
        y_freq.numpy(),
        y_freq_modified.numpy(),
        rtol=RTOL,
        atol=ATOL,
    )


@pytest.mark.parametrize("N, M", GRID_SIZES)
def test_ofdm_energy_conservation(N, M):
    """Verify that the unitary IFFT preserves energy without CP."""

    x_freq = generate_test_symbols((1, N, M))

    # Exclude CP because it introduces additional transmitted energy.
    modulator = OFDMModulatorCustom(
        cyclic_prefix_length=0
    )

    x_time = modulator(torch.as_tensor(x_freq)).numpy()

    energy_in = np.sum(np.abs(x_freq)**2)
    energy_out = np.sum(np.abs(x_time)**2)

    np.testing.assert_allclose(
        energy_out,
        energy_in,
        rtol=RTOL,
        atol=ATOL,
    )