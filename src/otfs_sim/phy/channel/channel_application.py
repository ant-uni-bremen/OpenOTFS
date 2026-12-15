"""Application of discrete time-varying channels.

Applies a previously discretized channel to a transmitted signal
using Sionna's time-domain channel application block.

The full convolution output is retained, together with its
physical time reference.

No noise, normalization or synchronization is performed.
"""

import math

from dataclasses import dataclass

import torch

from sionna.phy.channel import ApplyTimeChannel

from .channel_discretization import (
    DelaySupport,
    TimeDomainChannel,
)


@dataclass
class ReceivedSignal:
    """Received time-domain signal and its physical time reference.

    Parameters
    ----------
    samples : torch.Tensor
        Complex received samples.
        Shape: [B, R, Ra, Q].

    sampling_frequency : float
        Signal sampling frequency in Hz.

    time_origin : float
        Physical time corresponding to the first received sample,
        expressed in seconds.

    Notes
    -----
    The first sample does not necessarily correspond to the
    beginning of the transmitted frame.
    """

    samples: torch.Tensor
    sampling_frequency: float
    time_origin: float

    @property
    def num_time_samples(self) -> int:
        """Number of received time-domain samples."""

        return self.samples.shape[-1]

    @property
    def time_samples(self) -> torch.Tensor:
        """Physical observation times in seconds."""

        return (
            self.time_origin
            + torch.arange(
                self.num_time_samples,
                dtype=torch.float64,
                device=self.samples.device,
            ) / self.sampling_frequency
        )


def required_channel_interval(
    support: DelaySupport,
    num_time_samples: int,
    sampling_frequency: float,
    tx_time_origin: float = 0.0,
) -> tuple[int, float]:
    """Determine the channel observation interval for full convolution.

    Parameters
    ----------
    support : DelaySupport
        Discrete delay interval of the channel.

    num_time_samples : int
        Number of transmitted time-domain samples.

    sampling_frequency : float
        Signal sampling frequency in Hz.

    tx_time_origin : float, optional
        Physical time corresponding to the first transmitted
        sample, in seconds.

    Returns
    -------
    num_time_steps : int
        Number of required channel coefficient snapshots.

    time_origin : float
        Physical time corresponding to the first required
        channel coefficient snapshot.

    Notes
    -----
    For an input containing Q samples and a channel with
    delay support [l_min, l_max]:

        num_time_steps = Q + l_max - l_min

        time_origin = tx_time_origin + l_min / Fs

    These quantities ensure that time-varying channel coefficients
    are evaluated at the correct physical observation times.
    """

    if not (
        math.isfinite(sampling_frequency)
        and sampling_frequency > 0
    ):
        raise ValueError(
            "Sampling frequency must be finite and positive."
        )

    if not math.isfinite(tx_time_origin):
        raise ValueError(
            "Transmitted signal time origin must be finite."
        )

    num_time_steps = support.required_num_time_steps(
        num_time_samples
    )

    time_origin = (
        tx_time_origin
        + support.l_min / sampling_frequency
    )

    return num_time_steps, time_origin


def apply_channel(
    x: torch.Tensor,
    channel: TimeDomainChannel,
    tx_time_origin: float = 0.0,
) -> ReceivedSignal:
    """Apply a discrete time-varying channel to a transmitted signal.

    Parameters
    ----------
    x : torch.Tensor
        Complex transmitted time-domain samples.

        Shape: [B, T, Ta, Q_tx].

    channel : TimeDomainChannel
        Discrete channel taps.

        Shape: [B, R, Ra, T, Ta, Q_rx, L].

        The channel must contain coefficients covering the
        complete received signal observation interval.

    tx_time_origin : float, optional
        Physical time of the first transmitted sample in seconds.

    Returns
    -------
    ReceivedSignal
        Noiseless received samples of shape [B, R, Ra, Q_rx],
        where Q_rx = Q_tx + L - 1.

    Notes
    -----
    The transmitted signal is assumed to be zero outside its
    supplied sample interval.

    The signal and channel must use the same sampling frequency.

    No receiver window selection or timing compensation
    is performed.
    """

    if x.ndim != 4:
        raise ValueError(
            "Transmitted signal must have shape "
            "[B, T, Ta, Q_tx]."
        )

    if any(size == 0 for size in x.shape):
        raise ValueError(
            "Transmitted signal dimensions must be nonempty."
        )

    if x.dtype not in (
        torch.complex64,
        torch.complex128,
    ):
        raise TypeError(
            "Transmitted signal must use complex64 or complex128."
        )

    if x.device != channel.taps.device:
        raise ValueError(
            "Signal and channel must be on the same device."
        )

    if x.dtype != channel.taps.dtype:
        raise TypeError(
            "Signal and channel must use the same precision."
        )

    B, T, Ta, Q_tx = x.shape

    (
        B_h,
        R,
        Ra,
        T_h,
        Ta_h,
        Q_h,
        L,
    ) = channel.taps.shape

    # Broadcasting across physical links is deliberately
    # not performed during channel application.
    if (B, T, Ta) != (B_h, T_h, Ta_h):
        raise ValueError(
            "Signal and channel batch/transmitter dimensions "
            "must match."
        )

    Q_rx, expected_time_origin = required_channel_interval(
        support=channel.support,
        num_time_samples=Q_tx,
        sampling_frequency=channel.sampling_frequency,
        tx_time_origin=tx_time_origin,
    )

    if Q_h != Q_rx:
        raise ValueError(
            f"Expected {Q_rx} channel snapshots for full "
            f"convolution, received {Q_h}."
        )

    # Compare timing errors in units of samples rather than
    # using a relative tolerance on absolute time values.
    timing_error_samples = abs(
        channel.time_origin - expected_time_origin
    ) * channel.sampling_frequency

    if timing_error_samples > 1e-6:
        raise ValueError(
            "Channel observation times do not match the "
            "required received signal interval. "
            f"Expected time_origin={expected_time_origin}, "
            f"received {channel.time_origin}."
        )

    precision = (
        "single"
        if x.dtype == torch.complex64
        else "double"
    )

    # Native Sionna time-varying convolution.
    apply_time_channel = ApplyTimeChannel(
        num_time_samples=Q_tx,
        l_tot=L,
        precision=precision,
        device=str(x.device),
    )

    # No noise is added at this stage.
    y = apply_time_channel(x, channel.taps)

    return ReceivedSignal(
        samples=y,
        sampling_frequency=channel.sampling_frequency,
        time_origin=expected_time_origin,
    )