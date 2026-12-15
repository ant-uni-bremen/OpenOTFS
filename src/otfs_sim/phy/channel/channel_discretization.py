"""Discretization of continuous-delay multipath channels.

Converts sampled CIRs into discrete time-varying channel taps
using Sionna's sinc interpolation.

Physical delays are expressed in seconds.
Discrete delay indices are expressed in samples.

The interpolation margin controls how much of the sinc response
is retained when representing fractional-delay paths.
"""

import math

from dataclasses import dataclass

import torch

from sionna.phy.channel import cir_to_time_channel

from .channel_types import ChannelRealization


DEFAULT_INTERPOLATION_MARGIN = 6

# Tolerance in samples for identifying integer-grid delays.
INTEGER_DELAY_TOLERANCE = 1e-6


def _validate_sampling_frequency(sampling_frequency):
    """Validate a sampling frequency expressed in Hz."""

    if not (
        math.isfinite(sampling_frequency)
        and sampling_frequency > 0
    ):
        raise ValueError(
            "Sampling frequency must be finite and positive."
        )


def _validate_margin(interpolation_margin):
    """Validate an optional interpolation margin."""

    if interpolation_margin is not None:
        if (
            type(interpolation_margin) is not int
            or interpolation_margin < 0
        ):
            raise ValueError(
                "Interpolation margin must be a nonnegative "
                "integer or None."
            )


def _delay_indices(delays_s, sampling_frequency):
    """Convert physical delays to continuous sample indices.

    Values sufficiently close to integer indices are treated
    as integers for support selection only.

    The physical delays used for interpolation are not modified.
    """

    delays = torch.as_tensor(
        delays_s,
        dtype=torch.float64,
    )

    if delays.numel() == 0:
        raise ValueError("At least one delay is required.")

    if not torch.isfinite(delays).all():
        raise ValueError("Delays must be finite.")

    indices = delays * sampling_frequency

    nearest_integer = torch.round(indices)

    integer_mask = (
        torch.abs(indices - nearest_integer)
        <= INTEGER_DELAY_TOLERANCE
    )

    indices = torch.where(
        integer_mask,
        nearest_integer,
        indices,
    )

    return indices, integer_mask


@dataclass(frozen=True)
class DelaySupport:
    """Retained discrete channel delay interval.

    Parameters
    ----------
    l_min : int
        Smallest retained delay index in samples.
        May be negative due to fractional-delay interpolation
        or the definition of the receiver's timing reference.

    l_max : int
        Largest retained delay index in samples.

    Notes
    -----
    Both endpoints are included.

    The number of channel taps is:

        L_tot = l_max - l_min + 1

    The tap at tensor index j corresponds to the physical
    discrete delay l_min + j.
    """

    l_min: int
    l_max: int

    def __post_init__(self):
        if (
            type(self.l_min) is not int
            or type(self.l_max) is not int
        ):
            raise TypeError("Delay bounds must be integers.")

        if self.l_max < self.l_min:
            raise ValueError("l_max must be greater than or equal to l_min.")

    @property
    def num_taps(self) -> int:
        """Number of retained discrete delay taps."""

        return self.l_max - self.l_min + 1

    def required_num_time_steps(self, num_time_samples: int) -> int:
        """Calculate the number of CIR snapshots for full convolution.

        Parameters
        ----------
        num_time_samples : int
            Number of transmitted time-domain samples.

        Returns
        -------
        int
            Required number of CIR snapshots, equal to

                Q_rx = Q_tx + L_tot - 1
        """

        if (
            type(num_time_samples) is not int
            or num_time_samples <= 0
        ):
            raise ValueError(
                "Number of transmitted samples must be positive."
            )

        return num_time_samples + self.num_taps - 1

    @classmethod
    def from_delays(
        cls,
        delays_s,
        sampling_frequency,
        interpolation_margin=None,
    ):
        """Infer discrete support from known physical delays.

        Parameters
        ----------
        delays_s : array-like
            Physical path delays in seconds.

        sampling_frequency : float
            Signal sampling frequency in Hz.

        interpolation_margin : int or None, optional
            Additional delay taps retained on each side.

            None:
                Automatically select zero for integer-grid delays
                and six samples for fractional delays.

            0:
                Retain only the interval containing the path delays.

            Positive integer:
                Extend the delay interval by the specified number
                of samples on each side.

        Notes
        -----
        A larger margin captures more of the fractional-delay
        sinc response but increases channel memory and computational
        complexity.

        Automatic support includes delay index zero to preserve
        the nominal transmission time reference.
        """

        _validate_sampling_frequency(sampling_frequency)
        _validate_margin(interpolation_margin)

        indices, integer_mask = _delay_indices(
            delays_s,
            sampling_frequency,
        )

        if interpolation_margin is None:

            if integer_mask.all():
                interpolation_margin = 0

            else:
                interpolation_margin = (
                    DEFAULT_INTERPOLATION_MARGIN
                )

        l_min = min(
            0,
            math.floor(indices.min().item()),
        ) - interpolation_margin

        l_max = max(
            0,
            math.ceil(indices.max().item()),
        ) + interpolation_margin

        return cls(l_min=l_min, l_max=l_max)

    @classmethod
    def from_max_delay(
        cls,
        max_delay_s,
        sampling_frequency,
        interpolation_margin=None,
    ):
        """Reserve support before generating a stochastic channel.

        Parameters
        ----------
        max_delay_s : float
            Maximum expected nonnegative path delay in seconds,
            relative to the channel's existing delay reference.

        sampling_frequency : float
            Signal sampling frequency in Hz.

        interpolation_margin : int or None, optional
            Number of additional taps retained on each side.

            Defaults to six samples because the realized delays
            are not yet known and may be fractional.

        Notes
        -----
        The specified maximum delay is an assumed upper bound,
        not a guarantee provided by the stochastic channel model.

        Realized path delays must subsequently be checked against
        the selected support.
        """

        _validate_sampling_frequency(sampling_frequency)
        _validate_margin(interpolation_margin)

        if not (
            math.isfinite(max_delay_s)
            and max_delay_s >= 0
        ):
            raise ValueError(
                "Maximum delay must be finite and nonnegative."
            )

        if interpolation_margin is None:
            interpolation_margin = DEFAULT_INTERPOLATION_MARGIN

        return cls.from_delays(
            delays_s=[0.0, max_delay_s],
            sampling_frequency=sampling_frequency,
            interpolation_margin=interpolation_margin,
        )


@dataclass
class TimeDomainChannel:
    """Discrete time-varying multipath channel.

    Represents the channel:

        y[q] = sum_l h[q,l] * x[q-l]

    Parameters
    ----------
    taps : torch.Tensor
        Complex time-varying channel taps.
        Shape: [B, R, Ra, T, Ta, Q, L].

    support : DelaySupport
        Physical discrete delay indices represented by the taps.

    sampling_frequency : float
        Sampling frequency in Hz.

    time_origin : float
        Physical time corresponding to the first channel snapshot.

    normalized : bool, optional
        Whether Sionna's per-link channel normalization was applied.

    Notes
    -----
    The time origin describes the channel coefficients.
    It does not imply that the transmitted signal starts at
    the same physical time.
    """

    taps: torch.Tensor
    support: DelaySupport
    sampling_frequency: float
    time_origin: float = 0.0
    normalized: bool = False

    def __post_init__(self):

        if self.taps.ndim != 7:
            raise ValueError(
                "Channel taps must have shape "
                "[B, R, Ra, T, Ta, Q, L]."
            )

        if any(size == 0 for size in self.taps.shape):
            raise ValueError("Channel dimensions must be nonempty.")

        if not self.taps.is_complex():
            raise TypeError("Channel taps must be complex-valued.")

        if self.taps.shape[-1] != self.support.num_taps:
            raise ValueError(
                "Number of taps does not match the delay support."
            )

        if not torch.isfinite(self.taps).all():
            raise ValueError("Channel taps must be finite.")

        _validate_sampling_frequency(self.sampling_frequency)

        if not math.isfinite(self.time_origin):
            raise ValueError("Time origin must be finite.")

    @property
    def l_min(self) -> int:
        return self.support.l_min

    @property
    def l_max(self) -> int:
        return self.support.l_max

    @property
    def num_taps(self) -> int:
        return self.support.num_taps

    @property
    def num_time_steps(self) -> int:
        return self.taps.shape[-2]

    @property
    def batch_size(self) -> int:
        return self.taps.shape[0]

    @property
    def delay_indices(self) -> torch.Tensor:
        """Physical discrete delay indices represented by the taps."""

        return torch.arange(
            self.l_min,
            self.l_max + 1,
            device=self.taps.device,
        )

    @property
    def time_samples(self) -> torch.Tensor:
        """Physical observation times of the channel coefficients."""

        return (
            self.time_origin
            + torch.arange(
                self.num_time_steps,
                dtype=torch.float64,
                device=self.taps.device,
            ) / self.sampling_frequency
        )


def discretize_channel(
    cir: ChannelRealization,
    support: DelaySupport | None = None,
    interpolation_margin: int | None = None,
    normalize: bool = False,
    allow_truncation: bool = False,
) -> TimeDomainChannel:
    """Convert a sampled CIR into discrete time-domain channel taps.

    Uses Sionna's sinc interpolation:

        h[q,l] = sum_p a_p[q] * sinc(l - Fs*tau_p)

    Parameters
    ----------
    cir : ChannelRealization
        Sampled continuous-delay channel.

    support : DelaySupport or None, optional
        Explicit retained delay interval.

        If None, support is inferred from the active path delays.

    interpolation_margin : int or None, optional
        Additional taps used during automatic support selection.
        Cannot be supplied together with explicit support.

    normalize : bool, optional
        Apply Sionna's per-link unit-energy normalization.
        Disabled by default to preserve physical channel power.

    allow_truncation : bool, optional
        Allow explicit support that excludes active path centers.

        Disabled by default to prevent accidental loss of paths.
        Even when disabled, sinc tails outside the retained
        interval are necessarily truncated.

    Returns
    -------
    TimeDomainChannel
        Discrete channel taps and their physical delay/time metadata.

    Notes
    -----
    This function does not change the number of time snapshots.
    It does not apply the channel or perform timing compensation.
    """

    _validate_margin(interpolation_margin)

    if support is not None and interpolation_margin is not None:
        raise ValueError(
            "Specify explicit support or an interpolation margin, "
            "not both."
        )

    # Ignore inactive path slots when determining delay support.
    # An inactive path has zero coefficients at every time step.
    active_paths = torch.any(cir.a != 0, dim=-1)

    active_delays = cir.tau[active_paths]

    if support is None:

        if active_delays.numel() == 0:
            # Represent a completely zero channel with a zero-delay tap.
            active_delays = torch.zeros(
                1,
                dtype=cir.tau.dtype,
                device=cir.tau.device,
            )

        support = DelaySupport.from_delays(
            delays_s=active_delays,
            sampling_frequency=cir.sampling_frequency,
            interpolation_margin=interpolation_margin,
        )

    if not allow_truncation and active_delays.numel() > 0:

        indices, _ = _delay_indices(
            active_delays,
            cir.sampling_frequency,
        )

        if (
            indices.min().item() < support.l_min
            or indices.max().item() > support.l_max
        ):
            raise ValueError(
                "Active path delays exceed the selected delay support. "
                "Increase the support or explicitly enable truncation."
            )

    # Replace inactive delay placeholders with a safe value.
    tau = torch.where(
        active_paths,
        cir.tau,
        torch.zeros_like(cir.tau),
    )

    # Sionna performs fractional-delay interpolation and sums
    # the contributions of all physical paths.
    taps = cir_to_time_channel(
        bandwidth=cir.sampling_frequency,
        a=cir.a,
        tau=tau,
        l_min=support.l_min,
        l_max=support.l_max,
        normalize=normalize,
    )

    return TimeDomainChannel(
        taps=taps,
        support=support,
        sampling_frequency=cir.sampling_frequency,
        time_origin=cir.time_origin,
        normalized=normalize,
    )