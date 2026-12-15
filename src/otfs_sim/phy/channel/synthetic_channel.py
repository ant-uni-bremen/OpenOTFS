"""Synthetic multipath channel generation.

Channels can be defined using physical path parameters or
delay-Doppler grid coordinates.

Both definitions generate the same continuous-delay, sampled-time
CIR representation, independently of the transmission waveform.
"""

import math

import torch

from .channel_types import (
    PathParameters,
    ChannelRealization,
    ChannelGenerator,
)


def _expand_dimensions(tensor):
    """Convert supported input formats to the standard path shape.

    Supported formats:
        [P]                     : SISO
        [B, P]                  : Batched SISO
        [B, R, Ra, T, Ta, P]    : General spatial channel
    """

    if tensor.ndim == 1:
        return tensor.reshape(1, 1, 1, 1, 1, -1)

    if tensor.ndim == 2:
        return tensor[:, None, None, None, None, :]

    if tensor.ndim == 6:
        return tensor

    raise ValueError(
        "Path parameters must have shape [P], [B, P], "
        "or [B, R, Ra, T, Ta, P]."
    )


def _real_tensor(value, dtype, device):
    """Convert real-valued parameters without discarding imaginary parts."""

    tensor = torch.as_tensor(value, device=device)

    if tensor.is_complex():
        raise TypeError("Delays and Dopplers must be real-valued.")

    return tensor.to(dtype=dtype)


class PhysicalPathChannel(ChannelGenerator):
    """Synthetic channel with explicitly defined physical paths.

    The coefficient of path p at time t is:

        a_p(t) = g_p * exp(j * 2*pi * nu_p * t)

    Path delays and Doppler frequencies remain constant over
    the observation interval.

    Parameters
    ----------
    gains : array-like
        Complex path gains at reference time t = 0.

    delays_s : array-like
        Physical propagation delays in seconds.
        Fractional sample delays are supported.

    dopplers_hz : array-like
        Physical Doppler frequencies in Hz.
        Positive values produce positive phase rotation.

    dtype : torch.dtype, optional
        Complex coefficient precision.
        Either torch.complex64 or torch.complex128.

    device : str or torch.device, optional
        Device on which the channel is generated.
        Defaults to CPU.

    Notes
    -----
    Input parameters support the following shapes:

        [P]
        [B, P]
        [B, R, Ra, T, Ta, P]

    Singleton batch and spatial dimensions can be broadcast.
    All parameters must specify the same number of paths.

    No channel normalization or delay quantization is performed.
    """

    def __init__(
        self,
        gains,
        delays_s,
        dopplers_hz,
        dtype=torch.complex64,
        device="cpu",
    ):
        if dtype not in (torch.complex64, torch.complex128):
            raise TypeError(
                "dtype must be torch.complex64 or torch.complex128."
            )

        self.dtype = dtype
        self.device = torch.device(device)

        # Match the real-valued parameter precision to the
        # requested complex coefficient precision.
        real_dtype = (
            torch.float32
            if dtype == torch.complex64
            else torch.float64
        )

        gains = torch.as_tensor(
            gains,
            dtype=dtype,
            device=self.device,
        )

        delays_s = _real_tensor(
            delays_s, real_dtype, self.device
        )

        dopplers_hz = _real_tensor(
            dopplers_hz, real_dtype, self.device
        )

        gains = _expand_dimensions(gains)
        delays_s = _expand_dimensions(delays_s)
        dopplers_hz = _expand_dimensions(dopplers_hz)

        # Spatial dimensions may broadcast, but each path
        # must have an explicitly associated gain, delay and Doppler.
        if not (
            gains.shape[-1]
            == delays_s.shape[-1]
            == dopplers_hz.shape[-1]
        ):
            raise ValueError(
                "Gains, delays and Dopplers must contain "
                "the same number of paths."
            )

        try:
            gains, delays_s, dopplers_hz = torch.broadcast_tensors(
                gains,
                delays_s,
                dopplers_hz,
            )
        except RuntimeError as exc:
            raise ValueError(
                "Path parameter dimensions are incompatible."
            ) from exc

        # Physical propagation delays cannot be negative.
        # Negative effective delays may be introduced by
        # future synchronization transformations.
        if torch.any(delays_s < 0):
            raise ValueError(
                "Physical propagation delays must be nonnegative."
            )

        self.paths = PathParameters(
            gains=gains.clone(),
            delays_s=delays_s.clone(),
            dopplers_hz=dopplers_hz.clone(),
        )

    def generate(
        self,
        batch_size: int,
        num_time_steps: int,
        sampling_frequency: float,
        time_origin: float = 0.0,
    ) -> ChannelRealization:
        """Generate the sampled CIR over the requested time interval.

        A single specified channel can be shared across the batch.
        Alternatively, explicitly batched path parameters are used.

        Returns
        -------
        ChannelRealization
            a   : [B, R, Ra, T, Ta, P, Q]
            tau : [B, R, Ra, T, Ta, P]
        """

        if (
            type(batch_size) is not int
            or batch_size <= 0
        ):
            raise ValueError("batch_size must be a positive integer.")

        if (
            type(num_time_steps) is not int
            or num_time_steps <= 0
        ):
            raise ValueError(
                "num_time_steps must be a positive integer."
            )

        if not (
            math.isfinite(sampling_frequency)
            and sampling_frequency > 0
        ):
            raise ValueError(
                "Sampling frequency must be finite and positive."
            )

        if not math.isfinite(time_origin):
            raise ValueError("Time origin must be finite.")

        defined_batch_size = self.paths.gains.shape[0]

        if defined_batch_size not in (1, batch_size):
            raise ValueError(
                f"Channel defines {defined_batch_size} realizations, "
                f"but batch_size={batch_size} was requested."
            )

        # Expand a single deterministic channel across the batch.
        path_shape = (
            batch_size,
            *self.paths.gains.shape[1:],
        )

        paths = PathParameters(
            gains=self.paths.gains.expand(path_shape),
            delays_s=self.paths.delays_s.expand(path_shape),
            dopplers_hz=self.paths.dopplers_hz.expand(path_shape),
        )

        # Evaluate the physical observation times in double precision
        # to reduce numerical errors during phase calculation.
        time = (
            time_origin
            + torch.arange(
                num_time_steps,
                dtype=torch.float64,
                device=self.device,
            ) / sampling_frequency
        )

        phase = (
            2.0
            * math.pi
            * paths.dopplers_hz.to(torch.float64)[..., None]
            * time
        )

        # Append the time dimension to each physical path.
        rotation = torch.exp(1j * phase).to(self.dtype)

        a = paths.gains[..., None] * rotation

        return ChannelRealization(
            a=a,
            tau=paths.delays_s,
            sampling_frequency=sampling_frequency,
            time_origin=time_origin,
            paths=paths,
        )


class GridPathChannel(PhysicalPathChannel):
    """Synthetic channel defined through delay-Doppler grid points.

    Grid coordinates are converted to physical parameters using:

        tau_p = l_p * delay_resolution_s
        nu_p  = k_p * doppler_resolution_hz

    Parameters
    ----------
    gains : array-like
        Complex path gains at reference time t = 0.

    delay_indices : array-like
        Delay coordinates, including fractional coordinates.
        Must be nonnegative.

    doppler_indices : array-like
        Doppler coordinates, including fractional and negative
        coordinates.

    delay_resolution_s : float
        Delay grid spacing in seconds.

    doppler_resolution_hz : float
        Doppler grid spacing in Hz.

    dtype : torch.dtype, optional
        Complex coefficient precision.

    device : str or torch.device, optional
        Channel generation device.

    Notes
    -----
    The grid resolutions define the physical meaning of the
    supplied coordinates.

    For full-CP OTFS, a typical choice is:

        delay_resolution_s = 1 / Fs
        doppler_resolution_hz = Fs / (N * (M + CP))

    Other grid definitions can be used without modifying the
    channel generation algorithm.

    The grid resolution is independent of the sampling frequency
    subsequently requested when generating the CIR.
    """

    def __init__(
        self,
        gains,
        delay_indices,
        doppler_indices,
        delay_resolution_s,
        doppler_resolution_hz,
        dtype=torch.complex64,
        device="cpu",
    ):
        if not (
            math.isfinite(delay_resolution_s)
            and delay_resolution_s > 0
        ):
            raise ValueError(
                "Delay resolution must be finite and positive."
            )

        if not (
            math.isfinite(doppler_resolution_hz)
            and doppler_resolution_hz > 0
        ):
            raise ValueError(
                "Doppler resolution must be finite and positive."
            )

        self.delay_resolution_s = float(delay_resolution_s)
        self.doppler_resolution_hz = float(doppler_resolution_hz)

        delay_indices = _real_tensor(
            delay_indices,
            torch.float64,
            device,
        )

        doppler_indices = _real_tensor(
            doppler_indices,
            torch.float64,
            device,
        )

        delays_s = delay_indices * self.delay_resolution_s

        dopplers_hz = (
            doppler_indices * self.doppler_resolution_hz
        )

        # Reuse the physical channel implementation.
        super().__init__(
            gains=gains,
            delays_s=delays_s,
            dopplers_hz=dopplers_hz,
            dtype=dtype,
            device=device,
        )