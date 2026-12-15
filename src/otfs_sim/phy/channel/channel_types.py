"""Common channel data structures and generation interface.

All channel representations follow Sionna's tensor conventions.

Dimension notation:
    B  : Batch size
    R  : Number of receiving devices
    Ra : Number of receiving antennas per device
    T  : Number of transmitting devices
    Ta : Number of transmitting antennas per device
    P  : Number of propagation paths
    Q  : Number of time snapshots

Physical units:
    Delay             : seconds
    Doppler           : Hz
    Sampling frequency: Hz
    Time              : seconds
"""

import math

from abc import ABC, abstractmethod
from dataclasses import dataclass

import torch


@dataclass
class PathParameters:
    """Physical parameters of a multipath channel.

    Represents paths with constant delays and Doppler frequencies.

    The time-varying coefficient of path p is defined as:

        a_p(t) = g_p * exp(j * 2*pi * nu_p * t)

    Consequently, the complex gain g_p corresponds to the
    channel coefficient at the reference time t = 0.

    Parameters
    ----------
    gains : torch.Tensor
        Complex path gains.
        Shape: [B, R, Ra, T, Ta, P].

    delays_s : torch.Tensor
        Path delays in seconds.
        Shape: [B, R, Ra, T, Ta, P].

    dopplers_hz : torch.Tensor
        Path Doppler frequencies in Hz.
        Shape: [B, R, Ra, T, Ta, P].
    """

    gains: torch.Tensor
    delays_s: torch.Tensor
    dopplers_hz: torch.Tensor

    def __post_init__(self):
        """Validate tensor dimensions, types and numerical values."""

        if self.gains.ndim != 6:
            raise ValueError(
                "Path parameters must have shape "
                "[B, R, Ra, T, Ta, P]."
            )

        if any(size == 0 for size in self.gains.shape):
            raise ValueError("Path dimensions must be nonempty.")

        if (
            self.delays_s.shape != self.gains.shape
            or self.dopplers_hz.shape != self.gains.shape
        ):
            raise ValueError(
                "Gains, delays and Dopplers must have identical shapes."
            )

        if not self.gains.is_complex():
            raise TypeError("Path gains must be complex-valued.")

        if not self.delays_s.is_floating_point():
            raise TypeError("Path delays must be real floating-point tensors.")

        if not self.dopplers_hz.is_floating_point():
            raise TypeError("Dopplers must be real floating-point tensors.")

        for tensor in (
            self.gains,
            self.delays_s,
            self.dopplers_hz,
        ):
            if tensor.device != self.gains.device:
                raise ValueError(
                    "All path parameters must be on the same device."
                )

            if not torch.isfinite(tensor).all():
                raise ValueError("Path parameters must be finite.")


@dataclass
class ChannelRealization:
    """Sampled continuous-delay channel impulse response.

    Represents the channel:

        h(t, tau) = sum_p a_p(t) * delta(tau - tau_p)

    The channel coefficients are sampled at:

        t_q = time_origin + q / sampling_frequency

    Delays remain continuous-valued until channel discretization.

    Parameters
    ----------
    a : torch.Tensor
        Complex time-varying path coefficients.
        Shape: [B, R, Ra, T, Ta, P, Q].

    tau : torch.Tensor
        Path delays in seconds.

        Supported input shapes:
            [B, R, T, P]
            [B, R, Ra, T, Ta, P]

        Shared antenna delays are expanded to the full shape.

    sampling_frequency : float
        Sampling frequency of the channel coefficients in Hz.

    time_origin : float, optional
        Physical time of the first channel snapshot in seconds.
        Defaults to zero.

    paths : PathParameters or None, optional
        Exact physical path parameters, when available.

        Stochastic or measured channels do not necessarily admit
        a single constant Doppler frequency per path.
    """

    a: torch.Tensor
    tau: torch.Tensor
    sampling_frequency: float
    time_origin: float = 0.0
    paths: PathParameters | None = None

    def __post_init__(self):
        """Validate the realization and standardize delay dimensions."""

        if self.a.ndim != 7:
            raise ValueError(
                "Channel coefficients must have shape "
                "[B, R, Ra, T, Ta, P, Q]."
            )

        if any(size == 0 for size in self.a.shape):
            raise ValueError("Channel dimensions must be nonempty.")

        if not self.a.is_complex():
            raise TypeError(
                "Channel coefficients must be complex-valued."
            )

        if not self.tau.is_floating_point():
            raise TypeError(
                "Channel delays must be real floating-point tensors."
            )

        if self.a.device != self.tau.device:
            raise ValueError(
                "Channel coefficients and delays must be "
                "on the same device."
            )

        if not (
            math.isfinite(self.sampling_frequency)
            and self.sampling_frequency > 0
        ):
            raise ValueError(
                "Sampling frequency must be finite and positive."
            )

        if not math.isfinite(self.time_origin):
            raise ValueError("Time origin must be finite.")

        # Expand shared antenna delays to the full tensor shape.
        B, R, Ra, T, Ta, P, _ = self.a.shape

        if self.tau.ndim == 4:

            expected_shape = (B, R, T, P)

            if self.tau.shape != expected_shape:
                raise ValueError(
                    f"Expected shared delay shape {expected_shape}, "
                    f"received {tuple(self.tau.shape)}."
                )

            self.tau = self.tau[
                :, :, None, :, None, :
            ].expand(B, R, Ra, T, Ta, P)

        elif self.tau.ndim == 6:

            expected_shape = self.a.shape[:-1]

            if self.tau.shape != expected_shape:
                raise ValueError(
                    f"Expected delay shape {expected_shape}, "
                    f"received {tuple(self.tau.shape)}."
                )

        else:
            raise ValueError(
                "Channel delays must have either four or six dimensions."
            )

        if not torch.isfinite(self.a).all():
            raise ValueError("Channel coefficients must be finite.")

        if not torch.isfinite(self.tau).all():
            raise ValueError("Channel delays must be finite.")

        # Validate optional ground-truth path parameters.
        if self.paths is not None:

            if self.paths.gains.shape != self.a.shape[:-1]:
                raise ValueError(
                    "Path parameters must match the CIR dimensions."
                )

            if self.paths.gains.device != self.a.device:
                raise ValueError(
                    "Path parameters and CIR must be on the same device."
                )

            if not torch.equal(self.paths.delays_s, self.tau):
                raise ValueError(
                    "Ground-truth path delays must match CIR delays."
                )

    @property
    def batch_size(self) -> int:
        """Number of channel realizations in the batch."""
        return self.a.shape[0]

    @property
    def num_paths(self) -> int:
        """Number of path slots, including inactive paths."""
        return self.a.shape[-2]

    @property
    def num_time_steps(self) -> int:
        """Number of sampled channel coefficients per path."""
        return self.a.shape[-1]

    @property
    def sampling_period(self) -> float:
        """Time interval between consecutive snapshots in seconds."""
        return 1.0 / self.sampling_frequency

    @property
    def time_samples(self) -> torch.Tensor:
        """Physical observation times in seconds."""

        # Double precision avoids unnecessary loss of time resolution
        # when the time origin is large relative to the sampling period.
        return (
            self.time_origin
            + torch.arange(
                self.num_time_steps,
                dtype=torch.float64,
                device=self.a.device,
            ) / self.sampling_frequency
        )


class ChannelGenerator(ABC):
    """Common interface for deterministic and stochastic channels."""

    @abstractmethod
    def generate(
        self,
        batch_size: int,
        num_time_steps: int,
        sampling_frequency: float,
        time_origin: float = 0.0,
    ) -> ChannelRealization:
        """Generate a sampled channel impulse response.

        Parameters
        ----------
        batch_size : int
            Number of requested channel realizations.

        num_time_steps : int
            Number of time snapshots to generate.

        sampling_frequency : float
            Channel sampling frequency in Hz.

        time_origin : float, optional
            Time of the first channel snapshot in seconds.

            Generators that do not support arbitrary time origins
            must explicitly reject unsupported values.

        Returns
        -------
        ChannelRealization
            Sampled channel impulse response and associated metadata.
        """
        raise NotImplementedError