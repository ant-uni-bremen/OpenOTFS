"""Tests for delay support and channel discretization."""

import math

import pytest
import torch

from otfs_sim.phy.channel.synthetic_channel import (
    PhysicalPathChannel,
    GridPathChannel,
)

from otfs_sim.phy.channel.channel_discretization import (
    DelaySupport,
    TimeDomainChannel,
    discretize_channel,
)


FS = 1e6
Q = 64


def make_grid_channel(
    gains,
    delay_indices,
    doppler_indices,
):
    """Construct a channel on the simulation's sampling grid."""

    return GridPathChannel(
        gains=gains,
        delay_indices=delay_indices,
        doppler_indices=doppler_indices,
        delay_resolution_s=1 / FS,
        doppler_resolution_hz=1000,
    )


# ============================================================
# Delay support
# ============================================================


@pytest.mark.parametrize(
    "delays, expected",
    [
        ([0, 1, 3], (0, 3)),
        ([0, 1.5, 3.2], (-6, 10)),
        ([0, 5, 10], (0, 10)),
        ([0, 5.2, 10.7], (-6, 17)),
        ([5], (0, 5)),
    ],
)
def test_automatic_delay_support(delays, expected):

    support = DelaySupport.from_delays(
        delays_s=torch.tensor(
            delays, dtype=torch.float64
        ) / FS,
        sampling_frequency=FS,
    )

    assert (support.l_min, support.l_max) == expected


def test_integer_delay_tolerance():

    support = DelaySupport.from_delays(
        delays_s=[3.0000001 / FS],
        sampling_frequency=FS,
    )

    assert support.l_min == 0
    assert support.l_max == 3


@pytest.mark.parametrize("margin", [0, 2, 6, 12])
def test_explicit_interpolation_margin(margin):

    support = DelaySupport.from_delays(
        delays_s=[0, 3.5 / FS],
        sampling_frequency=FS,
        interpolation_margin=margin,
    )

    assert support.l_min == -margin
    assert support.l_max == 4 + margin


def test_support_from_maximum_delay():

    support = DelaySupport.from_max_delay(
        max_delay_s=5e-6,
        sampling_frequency=FS,
    )

    assert support.l_min == -6
    assert support.l_max == 11


@pytest.mark.parametrize(
    "l_min,l_max,expected",
    [
        (0, 0, Q),
        (0, 3, Q + 3),
        (-6, 10, Q + 16),
        (5, 5, Q),
    ],
)
def test_required_num_time_steps(l_min, l_max, expected):

    support = DelaySupport(l_min, l_max)

    assert support.required_num_time_steps(Q) == expected


def test_invalid_delay_support():

    with pytest.raises(ValueError):
        DelaySupport(3, 0)


def test_invalid_interpolation_margin():

    with pytest.raises(ValueError):
        DelaySupport.from_delays(
            delays_s=[0],
            sampling_frequency=FS,
            interpolation_margin=-1,
        )


# ============================================================
# Channel discretization
# ============================================================


def test_identity_channel():

    channel = make_grid_channel(
        gains=[1],
        delay_indices=[0],
        doppler_indices=[0],
    )

    cir = channel.generate(1, Q, FS)

    discrete = discretize_channel(cir)

    assert discrete.taps.shape == (
        1, 1, 1, 1, 1, Q, 1
    )

    torch.testing.assert_close(
        discrete.taps,
        torch.ones_like(discrete.taps),
    )


def test_integer_delay_multipath():

    channel = make_grid_channel(
        gains=[0.8, 0.3j],
        delay_indices=[0, 3],
        doppler_indices=[0, 0],
    )

    cir = channel.generate(1, Q, FS)

    discrete = discretize_channel(cir)

    expected = torch.zeros(
        Q, 4, dtype=torch.complex64
    )

    expected[:, 0] = 0.8
    expected[:, 3] = 0.3j

    torch.testing.assert_close(
        discrete.taps[0, 0, 0, 0, 0],
        expected,
        atol=1e-6,
        rtol=1e-5,
    )


def test_fractional_delay_sinc_response():
    """Compare discretization against the analytical sinc response."""

    delay = 3.5
    gain = 0.8 + 0.3j

    channel = make_grid_channel(
        gains=[gain],
        delay_indices=[delay],
        doppler_indices=[0],
    )

    cir = channel.generate(1, Q, FS)

    support = DelaySupport(-6, 10)

    discrete = discretize_channel(
        cir, support=support
    )

    indices = torch.arange(
        -6, 11, dtype=torch.float64
    )

    expected = (
        gain * torch.sinc(indices - delay)
    ).to(torch.complex64)

    torch.testing.assert_close(
        discrete.taps[0, 0, 0, 0, 0, 0],
        expected,
        atol=1e-6,
        rtol=1e-5,
    )


def test_time_varying_fractional_delay():
    """Validate simultaneous delay interpolation and Doppler evolution."""

    delay = 2.5
    doppler = 1750
    gain = 0.5 + 0.2j

    channel = PhysicalPathChannel(
        gains=[gain],
        delays_s=[delay / FS],
        dopplers_hz=[doppler],
    )

    cir = channel.generate(1, Q, FS)

    support = DelaySupport(-6, 9)

    discrete = discretize_channel(
        cir,
        support=support,
    )

    time = torch.arange(
        Q, dtype=torch.float64
    ) / FS

    delay_indices = torch.arange(
        -6, 10, dtype=torch.float64
    )

    coefficients = gain * torch.exp(
        2j * math.pi * doppler * time
    )

    expected = (
        coefficients[:, None]
        * torch.sinc(delay_indices[None, :] - delay)
    ).to(torch.complex64)

    torch.testing.assert_close(
        discrete.taps[0, 0, 0, 0, 0],
        expected,
        atol=1e-6,
        rtol=1e-5,
    )


def test_paths_with_identical_delays():
    """Paths sharing a delay must add coherently."""

    channel = make_grid_channel(
        gains=[0.8, 0.3j],
        delay_indices=[2, 2],
        doppler_indices=[0, 0],
    )

    cir = channel.generate(1, Q, FS)

    discrete = discretize_channel(cir)

    expected = torch.full(
        (Q,),
        0.8 + 0.3j,
        dtype=torch.complex64,
    )

    torch.testing.assert_close(
        discrete.taps[0, 0, 0, 0, 0, :, 2],
        expected,
    )


def test_inactive_paths_do_not_extend_support():

    channel = make_grid_channel(
        gains=[1, 0],
        delay_indices=[0, 100],
        doppler_indices=[0, 0],
    )

    cir = channel.generate(1, Q, FS)

    discrete = discretize_channel(cir)

    assert discrete.l_min == 0
    assert discrete.l_max == 0


def test_zero_channel():

    channel = make_grid_channel(
        gains=[0],
        delay_indices=[10],
        doppler_indices=[0],
    )

    cir = channel.generate(1, Q, FS)

    discrete = discretize_channel(cir)

    assert discrete.num_taps == 1

    torch.testing.assert_close(
        discrete.taps,
        torch.zeros_like(discrete.taps),
    )


def test_insufficient_support_raises_error():

    channel = make_grid_channel(
        gains=[1],
        delay_indices=[5],
        doppler_indices=[0],
    )

    cir = channel.generate(1, Q, FS)

    with pytest.raises(ValueError, match="exceed"):
        discretize_channel(
            cir,
            support=DelaySupport(0, 3),
        )


def test_explicit_truncation():

    channel = make_grid_channel(
        gains=[1],
        delay_indices=[5],
        doppler_indices=[0],
    )

    cir = channel.generate(1, Q, FS)

    discrete = discretize_channel(
        cir,
        support=DelaySupport(0, 3),
        allow_truncation=True,
    )

    torch.testing.assert_close(
        discrete.taps,
        torch.zeros_like(discrete.taps),
        atol=1e-6,
        rtol=0,
    )


def test_conflicting_support_arguments():

    channel = make_grid_channel(
        gains=[1],
        delay_indices=[0],
        doppler_indices=[0],
    )

    cir = channel.generate(1, Q, FS)

    with pytest.raises(ValueError):
        discretize_channel(
            cir,
            support=DelaySupport(0, 3),
            interpolation_margin=6,
        )


# ============================================================
# Normalization
# ============================================================


def test_no_implicit_normalization():

    channel = make_grid_channel(
        gains=[0.1],
        delay_indices=[0],
        doppler_indices=[1],
    )

    cir = channel.generate(1, Q, FS)

    discrete = discretize_channel(cir)

    torch.testing.assert_close(
        discrete.taps.abs(),
        torch.full_like(discrete.taps.real, 0.1),
    )

    assert not discrete.normalized


def test_explicit_normalization():

    channel = make_grid_channel(
        gains=[0.1, 0.2j],
        delay_indices=[0, 2],
        doppler_indices=[1, -2],
    )

    cir = channel.generate(1, Q, FS)

    discrete = discretize_channel(
        cir, normalize=True
    )

    average_energy = (
        discrete.taps.abs()
        .square()
        .sum(dim=-1)
        .mean()
    )

    assert average_energy.item() == pytest.approx(
        1.0, abs=1e-6
    )

    assert discrete.normalized


# ============================================================
# Batch and spatial dimensions
# ============================================================


def test_independent_batch_discretization():

    channel = PhysicalPathChannel(
        gains=[[1], [0.5j]],
        delays_s=[[0], [3 / FS]],
        dopplers_hz=[[0], [0]],
    )

    cir = channel.generate(2, Q, FS)

    discrete = discretize_channel(cir)

    assert discrete.taps.shape == (
        2, 1, 1, 1, 1, Q, 4
    )

    expected = torch.zeros(
        2, Q, 4, dtype=torch.complex64
    )

    expected[0, :, 0] = 1
    expected[1, :, 3] = 0.5j

    torch.testing.assert_close(
        discrete.taps[:, 0, 0, 0, 0],
        expected,
        atol=1e-6,
        rtol=1e-5,
    )


def test_mimo_multiuser_dimensions():

    shape = (2, 1, 4, 3, 2, 2)

    gains = torch.ones(
        shape, dtype=torch.complex64
    )

    channel = PhysicalPathChannel(
        gains=gains,
        delays_s=[0, 2 / FS],
        dopplers_hz=[0, 1000],
    )

    cir = channel.generate(2, Q, FS)

    discrete = discretize_channel(cir)

    assert discrete.taps.shape == (
        2, 1, 4, 3, 2, Q, 3
    )

    torch.testing.assert_close(
        discrete.taps[..., 0],
        cir.a[..., 0, :],
        atol=1e-6,
        rtol=1e-5,
    )

    torch.testing.assert_close(
        discrete.taps[..., 2],
        cir.a[..., 1, :],
        atol=1e-6,
        rtol=1e-5,
    )


# ============================================================
# Metadata
# ============================================================


def test_time_and_delay_metadata():

    channel = make_grid_channel(
        gains=[1],
        delay_indices=[0.5],
        doppler_indices=[1],
    )

    cir = channel.generate(
        1, Q, FS, time_origin=-6 / FS
    )

    discrete = discretize_channel(
        cir,
        support=DelaySupport(-6, 7),
    )

    assert discrete.time_origin == cir.time_origin

    assert discrete.sampling_frequency == FS

    assert discrete.num_time_steps == Q

    torch.testing.assert_close(
        discrete.time_samples,
        cir.time_samples,
    )

    torch.testing.assert_close(
        discrete.delay_indices,
        torch.arange(-6, 8),
    )


def test_invalid_tap_dimensions():

    with pytest.raises(ValueError):
        TimeDomainChannel(
            taps=torch.ones(
                Q, 3, dtype=torch.complex64
            ),
            support=DelaySupport(0, 2),
            sampling_frequency=FS,
        )