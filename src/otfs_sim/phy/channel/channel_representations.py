"""Alternative representations of discrete time-varying channels.

Provides:
    - Instantaneous time-frequency responses.
    - Delay-Doppler spectra over finite observation intervals.
    - Explicit time-domain channel matrices.

All representations preserve the physical channel's batch,
device and antenna dimensions.

Waveform-specific effective channel matrices are intentionally
excluded from this module.
"""

import torch

from .channel_discretization import TimeDomainChannel


def delay_time_to_time_frequency(
    channel: TimeDomainChannel,
    fft_size: int,
    centered: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Calculate the instantaneous channel frequency response.

    Implements:

        H[q,m] = sum_l h[q,l] * exp(-j*2*pi*f[m]*l/Fs)

    Parameters
    ----------
    channel : TimeDomainChannel
        Discrete channel taps.
        Shape: [B, R, Ra, T, Ta, Q, L].

    fft_size : int
        Number of uniformly spaced frequency samples.

        Determines the frequency resolution Fs / fft_size.

    centered : bool, optional
        If True, arrange frequencies in ascending order,
        with zero frequency near the center.

        If False, use standard FFT frequency ordering.

    Returns
    -------
    h_freq : torch.Tensor
        Instantaneous frequency responses.
        Shape: [B, R, Ra, T, Ta, Q, fft_size].

    frequencies_hz : torch.Tensor
        Corresponding frequency coordinates in Hz.

    Notes
    -----
    Negative physical delay indices are explicitly accounted for.

    This representation does not assume that the channel is
    constant during an OFDM symbol and should not be confused
    with a diagonal effective OFDM channel.
    """

    if type(fft_size) is not int or fft_size <= 0:
        raise ValueError("fft_size must be a positive integer.")

    taps = channel.taps
    device = taps.device

    # Physical delay indices, including negative delays.
    delays = channel.delay_indices

    # At FFT frequencies, delay indices separated by fft_size
    # produce identical complex exponentials.
    #
    # Folding the taps modulo fft_size allows us to evaluate
    # the frequency response efficiently using an FFT.
    indices = delays.remainder(fft_size)

    folded_taps = torch.zeros(
        (*taps.shape[:-1], fft_size),
        dtype=taps.dtype,
        device=device,
    )

    indices = indices.expand(taps.shape)

    folded_taps.scatter_add_(
        dim=-1,
        index=indices,
        src=taps,
    )

    # No unitary normalization: the frequency response
    # must preserve the physical channel gain.
    h_freq = torch.fft.fft(
        folded_taps,
        dim=-1,
    )

    frequencies_hz = torch.fft.fftfreq(
        fft_size,
        d=1 / channel.sampling_frequency,
        dtype=torch.float64,
        device=device,
    )

    if centered:
        h_freq = torch.fft.fftshift(h_freq, dim=-1)
        frequencies_hz = torch.fft.fftshift(frequencies_hz)

    return h_freq, frequencies_hz


def delay_time_to_delay_doppler(
    channel: TimeDomainChannel,
    centered: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Calculate the finite-observation delay-Doppler spectrum.

    Implements:

        S[k,l] = (1/Q) * sum_q h[q,l] * exp(-j*2*pi*k*q/Q)

    Parameters
    ----------
    channel : TimeDomainChannel
        Discrete channel taps.
        Shape: [B, R, Ra, T, Ta, Q, L].

    centered : bool, optional
        If True, center the zero-Doppler bin.

    Returns
    -------
    h_dd : torch.Tensor
        Delay-Doppler spectrum.
        Shape: [B, R, Ra, T, Ta, Q, L].

        The final two axes represent Doppler and delay.

    dopplers_hz : torch.Tensor
        Doppler frequency coordinates in Hz.

    Notes
    -----
    Doppler resolution is determined by the observation interval:

        delta_nu = Fs / Q

    The normalization preserves the amplitude of an
    exactly grid-aligned Doppler component.

    Complex amplitudes are referenced to the first channel
    observation time, not necessarily physical time t = 0.

    This is not a waveform-specific OTFS effective channel.
    """

    h_dd = torch.fft.fft(
        channel.taps,
        dim=-2,
        norm="forward",
    )

    dopplers_hz = torch.fft.fftfreq(
        channel.num_time_steps,
        d=1 / channel.sampling_frequency,
        dtype=torch.float64,
        device=channel.taps.device,
    )

    if centered:
        h_dd = torch.fft.fftshift(
            h_dd,
            dim=-2,
        )

        dopplers_hz = torch.fft.fftshift(dopplers_hz)

    return h_dd, dopplers_hz


def time_domain_channel_matrix(
    channel: TimeDomainChannel,
    num_time_samples: int,
) -> torch.Tensor:
    """Construct the explicit time-domain channel matrix.

    Represents the full convolution:

        y = H @ x

    Parameters
    ----------
    channel : TimeDomainChannel
        Discrete channel taps.
        Shape: [B, R, Ra, T, Ta, Q_rx, L].

    num_time_samples : int
        Number of transmitted time-domain samples, Q_tx.

    Returns
    -------
    matrix : torch.Tensor
        Channel matrices for individual antenna links.

        Shape: [B, R, Ra, T, Ta, Q_rx, Q_tx].

    Notes
    -----
    Received sample j corresponds to the physical sample
    index j + l_min relative to the transmitted signal.

    The matrix coefficient at position (j,n) is therefore
    the channel tap corresponding to delay j + l_min - n.

    For multiple transmitters and antennas, their individual
    matrix-vector products must be summed at each receiver.

    Explicit matrices can require substantial memory.
    Prefer direct channel application for large simulations.
    """

    expected_length = (
        channel.support.required_num_time_steps(
            num_time_samples
        )
    )

    if channel.num_time_steps != expected_length:
        raise ValueError(
            "Channel snapshot count does not match the "
            "requested transmitted signal length."
        )

    taps = channel.taps
    device = taps.device

    Q_rx = channel.num_time_steps
    Q_tx = num_time_samples

    # Received and transmitted tensor indices.
    j = torch.arange(Q_rx, device=device)
    n = torch.arange(Q_tx, device=device)

    # Convert physical delays into zero-based tap indices:
    #
    # ell = j + l_min - n
    # tap_index = ell - l_min = j - n
    tap_indices = j[:, None] - n[None, :]

    valid = (
        (tap_indices >= 0)
        & (tap_indices < channel.num_taps)
    )

    # Clamp invalid indices temporarily so gather can operate.
    # Their matrix entries are explicitly zeroed afterward.
    safe_indices = tap_indices.clamp(
        0,
        channel.num_taps - 1,
    )

    safe_indices = safe_indices.expand(
        *taps.shape[:-2],
        Q_rx,
        Q_tx,
    )

    matrix = torch.gather(
        taps,
        dim=-1,
        index=safe_indices,
    )

    return matrix.masked_fill(~valid, 0)