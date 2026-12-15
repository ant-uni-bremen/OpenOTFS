"""Mathematical validation of synthetic channel generation."""

import math

import pytest
import torch

from otfs_sim.phy.channel.synthetic_channel import (
    PhysicalPathChannel,
    GridPathChannel,
)


FS = 240e3
Q = 160


def make_channel():
    """Create a deterministic multipath channel."""

    return PhysicalPathChannel(
        gains=[1, 0.6 + 0.2j],
        delays_s=[0, 2e-6],
        dopplers_hz=[1500, -3000],
    )


def test_siso_dimensions():
    channel = make_channel()

    cir = channel.generate(1, Q, FS)

    assert cir.a.shape == (1, 1, 1, 1, 1, 2, Q)
    assert cir.tau.shape == (1, 1, 1, 1, 1, 2)


def test_static_channel():
    """Zero Doppler must produce constant coefficients."""

    channel = PhysicalPathChannel(
        gains=[1, 0.3 + 0.4j],
        delays_s=[0, 2e-6],
        dopplers_hz=[0, 0],
    )

    cir = channel.generate(1, Q, FS)

    expected = torch.tensor(
        [1, 0.3 + 0.4j],
        dtype=torch.complex64,
    )[:, None].expand(2, Q)

    torch.testing.assert_close(
        cir.a[0, 0, 0, 0, 0],
        expected,
    )


@pytest.mark.parametrize("doppler", [1500, -3000, 1750.5])
def test_doppler_phase_increment(doppler):
    """Verify physical phase evolution between adjacent samples."""

    channel = PhysicalPathChannel(
        gains=[0.6 + 0.2j],
        delays_s=[0],
        dopplers_hz=[doppler],
    )

    cir = channel.generate(1, Q, FS)

    a = cir.a.flatten()

    phase_increment = torch.angle(a[1:] / a[:-1])

    expected = torch.full(
        (Q - 1,),
        2 * math.pi * doppler / FS,
    )

    torch.testing.assert_close(
        phase_increment,
        expected,
        atol=1e-6,
        rtol=1e-5,
    )


def test_initial_gain_independent_of_delay():
    """At t=0, coefficients must equal the specified path gains."""

    channel = PhysicalPathChannel(
        gains=[1, 0.3j],
        delays_s=[2e-6, 8e-6],
        dopplers_hz=[1500, -3000],
    )

    cir = channel.generate(1, Q, FS)

    expected = torch.tensor(
        [1, 0.3j],
        dtype=torch.complex64,
    )

    torch.testing.assert_close(
        cir.a[0, 0, 0, 0, 0, :, 0],
        expected,
    )


def test_independent_of_observation_length():
    """Additional snapshots must not change the existing CIR."""

    channel = make_channel()

    short_cir = channel.generate(1, Q, FS)
    long_cir = channel.generate(1, Q + 20, FS)

    torch.testing.assert_close(
        short_cir.a,
        long_cir.a[..., :Q],
    )


def test_continuous_time_evolution():
    """Adjacent observation intervals must describe the same channel."""

    channel = make_channel()

    full = channel.generate(1, 2 * Q, FS)

    first = channel.generate(
        1, Q, FS, time_origin=0
    )

    second = channel.generate(
        1, Q, FS, time_origin=Q / FS
    )

    combined = torch.cat(
        [first.a, second.a],
        dim=-1,
    )

    torch.testing.assert_close(full.a, combined)


def test_sampling_frequency_independence():
    """Equal physical observation times must give equal coefficients."""

    channel = make_channel()

    low_rate = channel.generate(1, Q, FS)
    high_rate = channel.generate(1, 2 * Q, 2 * FS)

    torch.testing.assert_close(
        low_rate.a,
        high_rate.a[..., ::2],
    )

    torch.testing.assert_close(
        low_rate.tau,
        high_rate.tau,
    )


def test_grid_conversion():
    """Grid-defined and physical channels must be equivalent."""

    grid_channel = GridPathChannel(
        gains=[1, 0.5j],
        delay_indices=[0, 3.5],
        doppler_indices=[1, -2.5],
        delay_resolution_s=1e-6,
        doppler_resolution_hz=1500,
    )

    physical_channel = PhysicalPathChannel(
        gains=[1, 0.5j],
        delays_s=[0, 3.5e-6],
        dopplers_hz=[1500, -3750],
    )

    grid_cir = grid_channel.generate(1, Q, FS)
    physical_cir = physical_channel.generate(1, Q, FS)

    torch.testing.assert_close(
        grid_cir.a, physical_cir.a
    )

    torch.testing.assert_close(
        grid_cir.tau, physical_cir.tau
    )


def test_shared_batch():
    """One deterministic channel may be shared across the batch."""

    channel = make_channel()

    cir = channel.generate(8, Q, FS)

    assert cir.batch_size == 8

    for b in range(1, 8):
        torch.testing.assert_close(
            cir.a[b], cir.a[0]
        )


def test_explicit_batch_parameters():
    """Different batch elements may have different physical paths."""

    channel = PhysicalPathChannel(
        gains=[[1], [0.5j]],
        delays_s=[[0], [3e-6]],
        dopplers_hz=[[1000], [-2000]],
    )

    cir = channel.generate(2, Q, FS)

    torch.testing.assert_close(
        cir.a[:, 0, 0, 0, 0, 0, 0],
        torch.tensor([1, 0.5j], dtype=torch.complex64),
    )

    torch.testing.assert_close(
        cir.tau.flatten(),
        torch.tensor([0, 3e-6]),
    )

    phase_increment = torch.angle(
        cir.a[:, 0, 0, 0, 0, 0, 1]
        / cir.a[:, 0, 0, 0, 0, 0, 0]
    )

    expected = (
        2 * math.pi * torch.tensor([1000, -2000]) / FS
    )

    torch.testing.assert_close(
        phase_increment, expected
    )


def test_incompatible_batch_size():
    channel = PhysicalPathChannel(
        gains=[[1], [0.5]],
        delays_s=[0],
        dopplers_hz=[1000],
    )

    with pytest.raises(ValueError):
        channel.generate(3, Q, FS)


def test_mimo_and_multiuser_dimensions():
    """Verify different antenna and device links with shared delays."""

    shape = (2, 1, 4, 3, 2, 5)

    gains = torch.ones(
        shape, dtype=torch.complex64
    )

    # Different gains for individual antenna links.
    gains[:, :, 1, :, :, :] = 0.5j

    channel = PhysicalPathChannel(
        gains=gains,
        delays_s=[0, 1e-6, 2e-6, 3e-6, 4e-6],
        dopplers_hz=[0, 100, -200, 300, -400],
    )

    cir = channel.generate(2, Q, FS)

    assert cir.a.shape == (*shape, Q)
    assert cir.tau.shape == shape

    torch.testing.assert_close(
        cir.a[..., 0], gains
    )


def test_no_implicit_normalization():
    """Specified path amplitudes must be preserved."""

    channel = PhysicalPathChannel(
        gains=[0.1],
        delays_s=[0],
        dopplers_hz=[1500],
    )

    cir = channel.generate(1, Q, FS)

    torch.testing.assert_close(
        torch.abs(cir.a),
        torch.full_like(cir.a.real, 0.1),
    )


@pytest.mark.parametrize(
    "dtype", [torch.complex64, torch.complex128]
)
def test_precision(dtype):
    channel = PhysicalPathChannel(
        gains=[1],
        delays_s=[0],
        dopplers_hz=[1500],
        dtype=dtype,
    )

    cir = channel.generate(1, Q, FS)

    assert cir.a.dtype == dtype

    expected_real_dtype = (
        torch.float32
        if dtype == torch.complex64
        else torch.float64
    )

    assert cir.tau.dtype == expected_real_dtype


def test_negative_physical_delay():
    with pytest.raises(ValueError):
        PhysicalPathChannel(
            gains=[1],
            delays_s=[-1e-6],
            dopplers_hz=[0],
        )


def test_mismatched_path_counts():
    with pytest.raises(ValueError):
        PhysicalPathChannel(
            gains=[1, 0.5],
            delays_s=[0],
            dopplers_hz=[1000, 2000],
        )


@pytest.mark.parametrize(
    "delay_resolution,doppler_resolution",
    [
        (0, 1500),
        (1e-6, 0),
        (-1e-6, 1500),
        (1e-6, -1500),
    ],
)
def test_invalid_grid_resolutions(
    delay_resolution,
    doppler_resolution,
):
    with pytest.raises(ValueError):
        GridPathChannel(
            gains=[1],
            delay_indices=[0],
            doppler_indices=[1],
            delay_resolution_s=delay_resolution,
            doppler_resolution_hz=doppler_resolution,
        )