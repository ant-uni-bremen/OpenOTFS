"""Mathematical validation of channel representation conversions."""

import math

import pytest
import torch

from otfs_sim.phy.channel.synthetic_channel import (
    PhysicalPathChannel,
)

from otfs_sim.phy.channel.channel_discretization import (
    DelaySupport,
    discretize_channel,
)

from otfs_sim.phy.channel.channel_application import (
    required_channel_interval,
    apply_channel,
)

from otfs_sim.phy.channel.channel_representations import (
    delay_time_to_time_frequency,
    delay_time_to_delay_doppler,
    time_domain_channel_matrix,
)


FS = 1e6
Q = 64
M = 16


def make_channel(
    gains,
    delays,
    dopplers,
    support=None,
    num_time_steps=Q,
    time_origin=0.0,
    batch_size=1,
):
    """Generate a discrete channel using delays in sample units."""

    generator = PhysicalPathChannel(
        gains=gains,
        delays_s=torch.as_tensor(delays) / FS,
        dopplers_hz=dopplers,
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


# ============================================================
# Time-frequency representation
# ============================================================


def test_identity_frequency_response():

    channel = make_channel(
        gains=[1],
        delays=[0],
        dopplers=[0],
    )

    h_freq, frequencies = delay_time_to_time_frequency(
        channel, M
    )

    assert h_freq.shape == (1, 1, 1, 1, 1, Q, M)

    torch.testing.assert_close(
        h_freq,
        torch.ones_like(h_freq),
    )

    assert frequencies[M // 2] == 0


def test_integer_delay_frequency_response():
    """A pure delay produces a linear frequency-dependent phase."""

    gain = 0.8 + 0.2j
    delay = 3

    channel = make_channel(
        gains=[gain],
        delays=[delay],
        dopplers=[0],
    )

    h_freq, frequencies = delay_time_to_time_frequency(
        channel, M
    )

    expected = (
        gain
        * torch.exp(
            -2j * math.pi * frequencies * delay / FS
        )
    ).to(torch.complex64)

    torch.testing.assert_close(
        h_freq[0, 0, 0, 0, 0, 0],
        expected,
        atol=1e-6,
        rtol=1e-5,
    )


@pytest.mark.parametrize("fft_size", [8, 16, 32])
def test_frequency_response_against_direct_sum(fft_size):
    """Validate the FFT implementation with signed delay indices."""

    channel = make_channel(
        gains=[1, 0.3j],
        delays=[0.5, 3.5],
        dopplers=[1000, -2000],
        support=DelaySupport(-6, 10),
    )

    h_freq, frequencies = delay_time_to_time_frequency(
        channel,
        fft_size,
    )

    delays = channel.delay_indices.to(torch.float64)

    phase = torch.exp(
        -2j * math.pi
        * delays[:, None]
        * frequencies[None, :]
        / FS
    ).to(channel.taps.dtype)

    expected = torch.einsum(
        "...ql,lm->...qm",
        channel.taps,
        phase,
    )

    torch.testing.assert_close(
        h_freq,
        expected,
        atol=2e-6,
        rtol=1e-5,
    )


def test_frequency_response_doppler_only():

    channel = make_channel(
        gains=[1],
        delays=[0],
        dopplers=[5000],
    )

    h_freq, _ = delay_time_to_time_frequency(
        channel, M
    )

    expected = channel.taps.expand(
        *channel.taps.shape[:-1],
        M,
    )

    torch.testing.assert_close(
        h_freq,
        expected,
    )


# ============================================================
# Delay-Doppler representation
# ============================================================


def test_static_channel_zero_doppler():

    channel = make_channel(
        gains=[1, 0.5j],
        delays=[0, 3],
        dopplers=[0, 0],
    )

    h_dd, dopplers = delay_time_to_delay_doppler(
        channel
    )

    expected = torch.zeros_like(h_dd)

    expected[..., Q // 2, :] = channel.taps[..., 0, :]

    torch.testing.assert_close(
        h_dd,
        expected,
        atol=1e-6,
        rtol=1e-5,
    )

    assert dopplers[Q // 2] == 0


@pytest.mark.parametrize("doppler_bin", [-3, 0, 5])
def test_integer_doppler_location(doppler_bin):
    """A grid-aligned Doppler must occupy the correct bin."""

    gain = 0.8 + 0.3j

    channel = make_channel(
        gains=[gain],
        delays=[2],
        dopplers=[doppler_bin * FS / Q],
    )

    h_dd, _ = delay_time_to_delay_doppler(
        channel
    )

    expected = torch.zeros_like(h_dd)

    expected[..., Q // 2 + doppler_bin, 2] = gain

    torch.testing.assert_close(
        h_dd,
        expected,
        atol=1e-6,
        rtol=1e-5,
    )


def test_fractional_doppler_leakage():

    channel = make_channel(
        gains=[1],
        delays=[0],
        dopplers=[2.5 * FS / Q],
    )

    h_dd, _ = delay_time_to_delay_doppler(
        channel
    )

    spectrum = h_dd.flatten().abs()

    # A fractional Doppler cannot be represented by
    # a single nonzero DFT coefficient.
    assert torch.count_nonzero(spectrum > 0.01) > 1

    # Parseval's relation for the chosen 1/Q normalization.
    energy = spectrum.square().sum()

    assert energy.item() == pytest.approx(
        1.0, abs=1e-6
    )


def test_delay_doppler_round_trip():

    channel = make_channel(
        gains=[1, 0.3j],
        delays=[0.5, 2],
        dopplers=[1500, -2700],
    )

    h_dd, _ = delay_time_to_delay_doppler(
        channel
    )

    reconstructed = torch.fft.ifft(
        torch.fft.ifftshift(h_dd, dim=-2),
        dim=-2,
        norm="forward",
    )

    torch.testing.assert_close(
        reconstructed,
        channel.taps,
        atol=1e-6,
        rtol=1e-5,
    )


def test_doppler_reference_time():

    doppler = 3 * FS / Q
    time_origin = 0.001

    channel = make_channel(
        gains=[1],
        delays=[0],
        dopplers=[doppler],
        time_origin=time_origin,
    )

    h_dd, _ = delay_time_to_delay_doppler(
        channel
    )

    expected = torch.exp(
        torch.tensor(
            2j * math.pi * doppler * time_origin,
            dtype=torch.complex128,
        )
    ).to(torch.complex64)

    torch.testing.assert_close(
        h_dd[0, 0, 0, 0, 0, Q // 2 + 3, 0],
        expected,
        atol=1e-6,
        rtol=1e-5,
    )


# ============================================================
# Time-domain channel matrix
# ============================================================


@pytest.mark.parametrize(
    "support",
    [
        DelaySupport(0, 3),
        DelaySupport(-6, 10),
        DelaySupport(5, 5),
    ],
)
def test_matrix_against_channel_application(support):

    if support.l_min == 5:
        delays = [5]
        gains = [0.8]
        dopplers = [1000]

    elif support.l_min < 0:
        delays = [0.5, 3.5]
        gains = [1, 0.3j]
        dopplers = [1000, -2000]

    else:
        delays = [0, 3]
        gains = [1, 0.3j]
        dopplers = [1000, -2000]

    num_steps, start = required_channel_interval(
        support,
        Q,
        FS,
    )

    channel = make_channel(
        gains=gains,
        delays=delays,
        dopplers=dopplers,
        support=support,
        num_time_steps=num_steps,
        time_origin=start,
    )

    x = torch.randn(
        1, 1, 1, Q,
        dtype=torch.complex64,
        generator=torch.Generator().manual_seed(42),
    )

    received = apply_channel(x, channel)

    matrix = time_domain_channel_matrix(channel, Q)

    expected = torch.einsum(
        "brutsjn,btsn->bruj",
        matrix,
        x,
    )

    torch.testing.assert_close(
        received.samples,
        expected,
        atol=2e-6,
        rtol=1e-5,
    )


def test_matrix_mimo_multiuser():

    shape = (2, 2, 2, 3, 2, 2)

    gains = torch.randn(
        shape,
        dtype=torch.complex64,
        generator=torch.Generator().manual_seed(42),
    )

    support = DelaySupport(0, 3)

    channel = make_channel(
        gains=gains,
        delays=[0, 3],
        dopplers=[1000, -2000],
        support=support,
        num_time_steps=Q + 3,
        batch_size=2,
    )

    matrix = time_domain_channel_matrix(channel, Q)

    assert matrix.shape == (
        2, 2, 2, 3, 2, Q + 3, Q
    )

    x = torch.randn(
        2, 3, 2, Q,
        dtype=torch.complex64,
        generator=torch.Generator().manual_seed(43),
    )

    received = apply_channel(x, channel)

    expected = torch.einsum(
        "brutsjn,btsn->bruj",
        matrix,
        x,
    )

    torch.testing.assert_close(
        received.samples,
        expected,
        atol=3e-6,
        rtol=1e-5,
    )


def test_matrix_incorrect_snapshot_count():

    channel = make_channel(
        gains=[1],
        delays=[3],
        dopplers=[0],
        support=DelaySupport(0, 3),
    )

    with pytest.raises(ValueError, match="snapshot"):
        time_domain_channel_matrix(channel, Q)