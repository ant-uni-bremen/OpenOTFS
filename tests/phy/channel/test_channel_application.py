"""Mathematical validation of time-domain channel application."""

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

from otfs_sim.phy.channel.channel_application import (
    required_channel_interval,
    apply_channel,
)


FS = 1e6
Q = 32


def generate_signal(shape, dtype=torch.complex64):
    """Generate reproducible complex transmitted samples."""

    rng = torch.Generator().manual_seed(42)

    return torch.randn(
        shape,
        dtype=dtype,
        generator=rng,
    )


def prepare_channel(
    generator,
    support,
    num_time_samples=Q,
    batch_size=1,
    tx_time_origin=0.0,
):
    """Generate a discrete channel over the correct time interval."""

    num_time_steps, time_origin = required_channel_interval(
        support=support,
        num_time_samples=num_time_samples,
        sampling_frequency=FS,
        tx_time_origin=tx_time_origin,
    )

    cir = generator.generate(
        batch_size=batch_size,
        num_time_steps=num_time_steps,
        sampling_frequency=FS,
        time_origin=time_origin,
    )

    return discretize_channel(
        cir,
        support=support,
    )


def reference_convolution(x, channel):
    """Independent convolution using physical delay indices.

    Implements:

        y[q] = sum_l h[q,l] * x[q-l]

    Also sums over transmitting devices and antennas.
    """

    B, R, Ra, T, Ta, Q_rx, L = channel.taps.shape
    Q_tx = x.shape[-1]

    y = torch.zeros(
        B, R, Ra, Q_rx,
        dtype=x.dtype,
        device=x.device,
    )

    for j in range(Q_rx):

        # Physical output sample index relative to the
        # beginning of the transmitted signal.
        q = j + channel.l_min

        for ell in range(
            channel.l_min,
            channel.l_max + 1,
        ):

            input_idx = q - ell

            if 0 <= input_idx < Q_tx:

                tap_idx = ell - channel.l_min

                y[..., j] += torch.einsum(
                    "bruts,bts->bru",
                    channel.taps[..., j, tap_idx],
                    x[..., input_idx],
                )

    return y


# ============================================================
# Observation interval
# ============================================================


@pytest.mark.parametrize(
    "l_min,l_max,expected_length,expected_start",
    [
        (0, 0, Q, 0),
        (0, 3, Q + 3, 0),
        (-6, 10, Q + 16, -6 / FS),
        (5, 5, Q, 5 / FS),
    ],
)
def test_required_channel_interval(
    l_min,
    l_max,
    expected_length,
    expected_start,
):

    length, start = required_channel_interval(
        support=DelaySupport(l_min, l_max),
        num_time_samples=Q,
        sampling_frequency=FS,
    )

    assert length == expected_length
    assert start == pytest.approx(expected_start)


# ============================================================
# Physical channel application
# ============================================================


def test_identity_channel():

    generator = PhysicalPathChannel(
        gains=[1],
        delays_s=[0],
        dopplers_hz=[0],
    )

    channel = prepare_channel(
        generator, DelaySupport(0, 0)
    )

    x = generate_signal((1, 1, 1, Q))

    received = apply_channel(x, channel)

    torch.testing.assert_close(
        received.samples, x
    )

    assert received.time_origin == 0


def test_integer_delay():

    generator = PhysicalPathChannel(
        gains=[1],
        delays_s=[3 / FS],
        dopplers_hz=[0],
    )

    channel = prepare_channel(
        generator, DelaySupport(0, 3)
    )

    x = generate_signal((1, 1, 1, Q))

    received = apply_channel(x, channel)

    expected = torch.zeros(
        1, 1, 1, Q + 3,
        dtype=x.dtype,
    )

    expected[..., 3:] = x

    torch.testing.assert_close(
        received.samples,
        expected,
        atol=1e-6,
        rtol=1e-5,
    )


def test_positive_minimum_delay():
    """A positive l_min shifts the output observation interval."""

    generator = PhysicalPathChannel(
        gains=[1],
        delays_s=[5 / FS],
        dopplers_hz=[0],
    )

    channel = prepare_channel(
        generator, DelaySupport(5, 5)
    )

    x = generate_signal((1, 1, 1, Q))

    received = apply_channel(x, channel)

    # The received tensor has no leading zero padding,
    # but begins five samples later in physical time.
    torch.testing.assert_close(
        received.samples, x
    )

    assert received.time_origin == pytest.approx(
        5 / FS
    )


@pytest.mark.parametrize(
    "doppler", [5000, -5000, 1750.5]
)
def test_doppler_only(doppler):

    generator = PhysicalPathChannel(
        gains=[0.8 + 0.2j],
        delays_s=[0],
        dopplers_hz=[doppler],
    )

    channel = prepare_channel(
        generator, DelaySupport(0, 0)
    )

    x = generate_signal((1, 1, 1, Q))

    received = apply_channel(x, channel)

    time = torch.arange(
        Q, dtype=torch.float64
    ) / FS

    expected = x * (
        (0.8 + 0.2j)
        * torch.exp(2j * math.pi * doppler * time)
    ).to(x.dtype)

    torch.testing.assert_close(
        received.samples, expected
    )


def test_combined_integer_delay_and_doppler():
    """Verify that Doppler uses the physical output sample time."""

    delay = 3
    doppler = 5000
    gain = 0.8 + 0.2j

    generator = PhysicalPathChannel(
        gains=[gain],
        delays_s=[delay / FS],
        dopplers_hz=[doppler],
    )

    channel = prepare_channel(
        generator, DelaySupport(0, delay)
    )

    x = generate_signal((1, 1, 1, Q))

    received = apply_channel(x, channel)

    expected = torch.zeros(
        1, 1, 1, Q + delay,
        dtype=x.dtype,
    )

    # Nonzero received samples occur at physical
    # sample indices delay, ..., delay + Q - 1.
    time = torch.arange(
        delay,
        delay + Q,
        dtype=torch.float64,
    ) / FS

    expected[..., delay:] = x * (
        gain * torch.exp(
            2j * math.pi * doppler * time
        )
    ).to(x.dtype)

    torch.testing.assert_close(
        received.samples,
        expected,
        atol=1e-6,
        rtol=1e-5,
    )


def test_fractional_delay_and_doppler():
    """Validate negative tap indices and physical observation times."""

    delay = 0.5
    doppler = 5000
    gain = 0.8 + 0.2j

    support = DelaySupport(-6, 7)

    generator = PhysicalPathChannel(
        gains=[gain],
        delays_s=[delay / FS],
        dopplers_hz=[doppler],
    )

    channel = prepare_channel(generator, support)

    # An impulse exposes the complete channel response.
    x = torch.zeros(
        1, 1, 1, Q,
        dtype=torch.complex64,
    )

    x[..., 0] = 1

    received = apply_channel(x, channel)

    indices = torch.arange(
        support.l_min,
        support.l_max + 1,
        dtype=torch.float64,
    )

    time = indices / FS

    expected_response = (
        gain
        * torch.exp(2j * math.pi * doppler * time)
        * torch.sinc(indices - delay)
    ).to(x.dtype)

    expected = torch.zeros_like(received.samples)

    expected[..., :support.num_taps] = expected_response

    torch.testing.assert_close(
        received.samples,
        expected,
        atol=1e-6,
        rtol=1e-5,
    )

    assert received.time_origin == pytest.approx(
        -6 / FS
    )


def test_multipath_reference_convolution():

    generator = GridPathChannel(
        gains=[0.8, 0.3j, 0.2 - 0.1j],
        delay_indices=[0, 1.5, 3],
        doppler_indices=[0, 2, -3],
        delay_resolution_s=1 / FS,
        doppler_resolution_hz=1000,
    )

    channel = prepare_channel(
        generator, DelaySupport(-6, 9)
    )

    x = generate_signal((1, 1, 1, Q))

    received = apply_channel(x, channel)

    expected = reference_convolution(x, channel)

    torch.testing.assert_close(
        received.samples,
        expected,
        atol=1e-6,
        rtol=1e-5,
    )


def test_nonzero_transmission_time():

    tx_time_origin = 0.015
    doppler = 5000

    generator = PhysicalPathChannel(
        gains=[1],
        delays_s=[0],
        dopplers_hz=[doppler],
    )

    channel = prepare_channel(
        generator,
        DelaySupport(0, 0),
        tx_time_origin=tx_time_origin,
    )

    x = generate_signal((1, 1, 1, Q))

    received = apply_channel(
        x,
        channel,
        tx_time_origin=tx_time_origin,
    )

    time = tx_time_origin + (
        torch.arange(Q, dtype=torch.float64) / FS
    )

    expected = x * torch.exp(
        2j * math.pi * doppler * time
    ).to(x.dtype)

    torch.testing.assert_close(
        received.samples, expected
    )

    torch.testing.assert_close(
        received.time_samples, time
    )


# ============================================================
# Batch and spatial processing
# ============================================================


def test_independent_batch_application():

    generator = PhysicalPathChannel(
        gains=[[1], [0.5j]],
        delays_s=[[0], [3 / FS]],
        dopplers_hz=[[1000], [-2000]],
    )

    channel = prepare_channel(
        generator,
        DelaySupport(0, 3),
        batch_size=2,
    )

    x = generate_signal((2, 1, 1, Q))

    received = apply_channel(x, channel)

    expected = reference_convolution(x, channel)

    torch.testing.assert_close(
        received.samples,
        expected,
        atol=1e-6,
        rtol=1e-5,
    )


def test_mimo_multiuser_application():
    """Verify spatial summation for multiple devices and antennas."""

    # B=2, R=2, Ra=2, T=3, Ta=2, P=2
    shape = (2, 2, 2, 3, 2, 2)

    gains = generate_signal(shape)

    generator = PhysicalPathChannel(
        gains=gains,
        delays_s=[0, 2 / FS],
        dopplers_hz=[1000, -2000],
    )

    channel = prepare_channel(
        generator,
        DelaySupport(0, 2),
        batch_size=2,
    )

    x = generate_signal((2, 3, 2, Q))

    received = apply_channel(x, channel)

    assert received.samples.shape == (
        2, 2, 2, Q + 2
    )

    expected = reference_convolution(x, channel)

    torch.testing.assert_close(
        received.samples,
        expected,
        atol=2e-6,
        rtol=1e-5,
    )


# ============================================================
# Input validation
# ============================================================


def test_incorrect_snapshot_count():

    generator = PhysicalPathChannel(
        gains=[1],
        delays_s=[0],
        dopplers_hz=[0],
    )

    channel = prepare_channel(
        generator,
        DelaySupport(0, 0),
        num_time_samples=Q - 1,
    )

    x = generate_signal((1, 1, 1, Q))

    with pytest.raises(ValueError, match="snapshots"):
        apply_channel(x, channel)


def test_incorrect_channel_time_origin():

    generator = PhysicalPathChannel(
        gains=[1],
        delays_s=[0],
        dopplers_hz=[5000],
    )

    support = DelaySupport(-6, 6)

    # Deliberately generate the channel from t=0 instead
    # of the required observation time -6/Fs.
    cir = generator.generate(
        batch_size=1,
        num_time_steps=support.required_num_time_steps(Q),
        sampling_frequency=FS,
        time_origin=0,
    )

    channel = discretize_channel(
        cir,
        support=support,
    )

    x = generate_signal((1, 1, 1, Q))

    with pytest.raises(ValueError, match="observation times"):
        apply_channel(x, channel)


def test_incompatible_batch_dimensions():

    generator = PhysicalPathChannel(
        gains=[1],
        delays_s=[0],
        dopplers_hz=[0],
    )

    channel = prepare_channel(
        generator,
        DelaySupport(0, 0),
        batch_size=1,
    )

    x = generate_signal((2, 1, 1, Q))

    with pytest.raises(ValueError, match="dimensions"):
        apply_channel(x, channel)


def test_incompatible_precision():

    generator = PhysicalPathChannel(
        gains=[1],
        delays_s=[0],
        dopplers_hz=[0],
        dtype=torch.complex64,
    )

    channel = prepare_channel(
        generator, DelaySupport(0, 0)
    )

    x = generate_signal(
        (1, 1, 1, Q),
        dtype=torch.complex128,
    )

    with pytest.raises(TypeError, match="precision"):
        apply_channel(x, channel)


def test_double_precision():

    generator = PhysicalPathChannel(
        gains=[1],
        delays_s=[0],
        dopplers_hz=[1000],
        dtype=torch.complex128,
    )

    channel = prepare_channel(
        generator, DelaySupport(0, 0)
    )

    x = generate_signal(
        (1, 1, 1, Q),
        dtype=torch.complex128,
    )

    received = apply_channel(x, channel)

    assert received.samples.dtype == torch.complex128

    expected = reference_convolution(x, channel)

    torch.testing.assert_close(
        received.samples,
        expected,
        atol=1e-12,
        rtol=1e-10,
    )