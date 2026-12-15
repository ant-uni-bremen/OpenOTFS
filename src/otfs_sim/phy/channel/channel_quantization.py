"""Delay and Doppler quantization of multipath channels.

This module supports both exact quantization of known physical
path parameters and grid-based approximation of sampled CIRs.

Delay quantization:
    Move physical delays onto a specified delay grid while
    preserving the time evolution of the path coefficients.

Doppler quantization methods:
    exact:
        Round known physical Doppler frequencies.

    single:
        Approximate each original path with its best-fitting
        grid-aligned complex exponential.

    spectral:
        Approximate each original path using least-squares
        projection onto the complete candidate Doppler grid.

    dominant:
        Approximate each original path using a limited number
        of grid-aligned components selected through Orthogonal
        Matching Pursuit (OMP).

Spectral and dominant approximations may introduce multiple
Doppler components sharing the same physical delay.

No implicit channel normalization is performed.
"""

import math

import torch

from .channel_types import (
    ChannelRealization,
    PathParameters,
)

from .channel_discretization import (
    DelaySupport,
    discretize_channel,
)


# ============================================================
# Parameter validation and grid construction
# ============================================================


def _validate_resolution(resolution, name):
    """Validate a positive grid resolution."""

    if not (
        math.isfinite(resolution)
        and resolution > 0
    ):
        raise ValueError(
            f"{name} must be finite and positive."
        )


def _round_indices(indices, rounding):
    """Apply the requested grid quantization rule.

    Nearest-neighbor rounding uses PyTorch's round-to-even
    convention for exact half-integer values.
    """

    if rounding == "round":
        return torch.round(indices)

    if rounding == "floor":
        return torch.floor(indices)

    if rounding == "ceil":
        return torch.ceil(indices)

    raise ValueError(
        "rounding must be 'round', 'floor' or 'ceil'."
    )


def _validate_doppler_bounds(bounds):
    """Validate optional physical Doppler limits."""

    if bounds is None:
        return

    if len(bounds) != 2:
        raise ValueError(
            "Doppler bounds must contain two values."
        )

    lower, upper = bounds

    if not (
        math.isfinite(lower)
        and math.isfinite(upper)
        and lower <= upper
    ):
        raise ValueError(
            "Doppler bounds must be finite and ordered."
        )


def _doppler_grid(
    sampling_frequency,
    resolution,
    bounds,
    device,
):
    """Construct candidate grid-aligned Doppler frequencies.

    The default grid covers the sampled Nyquist interval:

        -Fs/2 <= nu < Fs/2

    User-specified bounds can further restrict this interval.

    Grid frequencies are integer multiples of the requested
    Doppler resolution, with zero as the grid reference.
    """

    _validate_resolution(
        resolution, "Doppler resolution"
    )

    _validate_doppler_bounds(bounds)

    nyquist = sampling_frequency / 2

    # Determine the integer grid coordinates inside the
    # half-open Nyquist interval.
    k_min = math.ceil(-nyquist / resolution)

    k_max = (
        math.ceil(nyquist / resolution) - 1
    )

    if bounds is not None:

        lower, upper = bounds

        k_min = max(
            k_min,
            math.ceil(lower / resolution),
        )

        k_max = min(
            k_max,
            math.floor(upper / resolution),
        )

    if k_max < k_min:
        raise ValueError(
            "No Doppler grid points lie inside the "
            "requested frequency interval."
        )

    indices = torch.arange(
        k_min,
        k_max + 1,
        dtype=torch.float64,
        device=device,
    )

    return indices * resolution


# ============================================================
# CIR reconstruction
# ============================================================


def _reconstruct_cir(
    original,
    gains,
    delays_s,
    dopplers_hz,
):
    """Reconstruct a CIR from explicit physical path parameters.

    Gains are defined at physical time t=0.

    The observation interval, sampling frequency and tensor
    precision of the original realization are preserved.
    """

    real_dtype = original.a.real.dtype

    gains = gains.to(original.a.dtype)

    delays_s = delays_s.to(real_dtype)

    dopplers_hz = dopplers_hz.to(real_dtype)

    paths = PathParameters(
        gains=gains,
        delays_s=delays_s,
        dopplers_hz=dopplers_hz,
    )

    # Double precision reduces phase errors for large
    # Dopplers and nonzero time origins.
    time = original.time_samples

    phase = (
        2.0
        * math.pi
        * dopplers_hz.to(torch.float64)[..., None]
        * time
    )

    rotation = torch.exp(
        1j * phase
    ).to(original.a.dtype)

    a = gains[..., None] * rotation

    return ChannelRealization(
        a=a,
        tau=delays_s,
        sampling_frequency=original.sampling_frequency,
        time_origin=original.time_origin,
        paths=paths,
    )


# ============================================================
# Delay quantization
# ============================================================


def quantize_delays(
    cir: ChannelRealization,
    delay_resolution_s: float,
    rounding: str = "round",
) -> ChannelRealization:
    """Quantize physical propagation delays onto a delay grid.

    Parameters
    ----------
    cir : ChannelRealization
        Original sampled CIR.

    delay_resolution_s : float
        Delay grid spacing in seconds.

        To quantize delays to integer sample positions,
        use 1 / cir.sampling_frequency.

    rounding : {"round", "floor", "ceil"}, optional
        Rule used to move delays onto the grid.

        round:
            Select the nearest grid point.

        floor:
            Select the lower grid point.

        ceil:
            Select the upper grid point.

    Returns
    -------
    ChannelRealization
        Channel with quantized delays and unchanged
        time-varying path coefficients.

    Notes
    -----
    Multiple paths may be mapped onto the same delay.
    They are retained separately because their complex
    gains and Doppler evolution may differ.

    Delay quantization does not perform synchronization,
    merge paths or normalize channel power.
    """

    _validate_resolution(
        delay_resolution_s,
        "Delay resolution",
    )

    # Calculate grid coordinates in double precision.
    indices = (
        cir.tau.to(torch.float64)
        / delay_resolution_s
    )

    quantized_delays = (
        _round_indices(indices, rounding)
        * delay_resolution_s
    ).to(cir.tau.dtype)

    paths = None

    # Preserve exact ground-truth metadata when available.
    if cir.paths is not None:

        paths = PathParameters(
            gains=cir.paths.gains.clone(),
            delays_s=quantized_delays,
            dopplers_hz=cir.paths.dopplers_hz.clone(),
        )

    return ChannelRealization(
        a=cir.a.clone(),
        tau=quantized_delays,
        sampling_frequency=cir.sampling_frequency,
        time_origin=cir.time_origin,
        paths=paths,
    )


# ============================================================
# Exact Doppler quantization
# ============================================================


def _quantize_exact(
    cir,
    resolution,
    rounding,
    bounds,
):
    """Quantize known physical Dopplers without estimation."""

    if cir.paths is None:
        raise ValueError(
            "Exact Doppler quantization requires known "
            "physical path parameters."
        )

    indices = (
        cir.paths.dopplers_hz.to(torch.float64)
        / resolution
    )

    quantized_dopplers = (
        _round_indices(indices, rounding)
        * resolution
    )

    if bounds is not None:

        lower, upper = bounds

        # Ignore inactive paths when checking bounds.
        active = cir.paths.gains != 0

        outside = (
            (quantized_dopplers < lower)
            | (quantized_dopplers > upper)
        )

        if torch.any(active & outside):
            raise ValueError(
                "Quantized physical Dopplers exceed "
                "the requested bounds."
            )

    return _reconstruct_cir(
        original=cir,
        gains=cir.paths.gains,
        delays_s=cir.tau,
        dopplers_hz=quantized_dopplers,
    )


# ============================================================
# Doppler dictionary
# ============================================================


def _build_dictionary(
    num_time_steps,
    sampling_frequency,
    frequencies,
):
    """Construct a dictionary of complex exponentials.

    Shape:
        [Q, K]

    Q:
        Number of channel snapshots.

    K:
        Number of candidate Doppler frequencies.

    Columns use local observation times q/Fs.

    The fitted coefficients consequently represent
    complex gains at the first observation time.
    """

    time = (
        torch.arange(
            num_time_steps,
            dtype=torch.float64,
            device=frequencies.device,
        )
        / sampling_frequency
    )

    phase = (
        2.0
        * math.pi
        * time[:, None]
        * frequencies[None, :]
    )

    return torch.exp(1j * phase)


def _matching_dft_grid(
    num_time_steps,
    sampling_frequency,
    resolution,
):
    """Check whether the requested grid matches the DFT grid."""

    dft_resolution = (
        sampling_frequency / num_time_steps
    )

    return math.isclose(
        resolution,
        dft_resolution,
        rel_tol=1e-12,
        abs_tol=0.0,
    )


def _dft_coefficients(
    samples,
    frequencies,
    resolution,
):
    """Calculate coefficients on an orthogonal DFT grid.

    Parameters
    ----------
    samples : torch.Tensor
        Shape: [A, Q].

        A combines all batch, device, antenna and original
        path dimensions.

    frequencies : torch.Tensor
        Selected DFT-grid frequencies.

    Returns
    -------
    torch.Tensor
        Shape: [A, K].

    Notes
    -----
    The 1/Q normalization preserves the amplitude of an
    exactly grid-aligned complex exponential.
    """

    Q = samples.shape[-1]

    spectrum = torch.fft.fft(
        samples,
        dim=-1,
        norm="forward",
    )

    indices = torch.round(
        frequencies / resolution
    ).to(torch.int64)

    indices = indices.remainder(Q)

    return spectrum.index_select(
        dim=-1,
        index=indices,
    )


# ============================================================
# Single-component projection
# ============================================================


def _single_projection(
    samples,
    dictionary,
    frequencies,
):
    """Find the best-fitting single Doppler per original path.

    All dictionary columns have squared norm Q.

    Therefore, the optimal component is the one with
    the largest absolute inner product with the samples.

    The optimal complex gain follows directly from
    the corresponding least-squares projection.
    """

    Q = samples.shape[-1]

    correlations = (
        samples @ dictionary.conj()
    ) / Q

    selected = correlations.abs().argmax(
        dim=-1,
        keepdim=True,
    )

    coefficients = correlations.gather(
        dim=-1,
        index=selected,
    )

    dopplers = frequencies[selected]

    return coefficients, dopplers


# ============================================================
# Full spectral projection
# ============================================================


def _spectral_projection(
    samples,
    dictionary,
    frequencies,
    rcond=None,
):
    """Project sampled coefficients onto the complete grid.

    Solves:

        min_c ||a - D c||^2

    using the minimum-norm pseudoinverse solution.

    The pseudoinverse is calculated once and reused for
    every original path and spatial link.
    """

    if rcond is None:

        inverse = torch.linalg.pinv(dictionary)

    else:

        inverse = torch.linalg.pinv(
            dictionary,
            rtol=rcond,
        )

    # dictionary: [Q, K]
    # inverse:    [K, Q]
    # samples:    [A, Q]
    #
    # coefficients: [A, K]
    coefficients = samples @ inverse.transpose(-2, -1)

    dopplers = frequencies.expand(
        samples.shape[0],
        -1,
    )

    return coefficients, dopplers


# ============================================================
# Dominant-component projection (OMP)
# ============================================================


def _dominant_projection(
    samples,
    dictionary,
    frequencies,
    num_components,
    residual_tolerance,
    rcond=None,
):
    """Approximate each original path using OMP.

    At each iteration:
        1. Correlate the residual with all candidate Dopplers.
        2. Select the most strongly correlated unused component.
        3. Jointly refit all selected complex coefficients.
        4. Update the residual.

    A separate approximation is performed for every original
    path, antenna pair, device link and batch element.

    Zero-gain components pad paths that converge before the
    requested component limit is reached.
    """

    A, Q = samples.shape

    K = frequencies.numel()

    if num_components > min(Q, K):
        raise ValueError(
            "num_components cannot exceed the number of "
            "snapshots or candidate Doppler frequencies."
        )

    coefficients_out = torch.zeros(
        A,
        num_components,
        dtype=samples.dtype,
        device=samples.device,
    )

    dopplers_out = torch.zeros(
        A,
        num_components,
        dtype=frequencies.dtype,
        device=samples.device,
    )

    dictionary_h = dictionary.conj().transpose(
        -2, -1
    )

    # Each original path may select different Dopplers.
    for row in range(A):

        target = samples[row]

        original_norm = torch.linalg.vector_norm(
            target
        )

        if original_norm == 0:
            continue

        residual = target.clone()

        selected = []

        coefficients = None

        for _ in range(num_components):

            correlations = torch.abs(
                dictionary_h @ residual
            )

            # Never select the same component twice.
            if selected:
                correlations[selected] = -torch.inf

            index = int(
                correlations.argmax().item()
            )

            selected.append(index)

            selected_dictionary = dictionary[
                :, selected
            ]

            # Joint least-squares refit of all selected
            # Doppler components.
            if rcond is None:

                inverse = torch.linalg.pinv(
                    selected_dictionary
                )

            else:

                inverse = torch.linalg.pinv(
                    selected_dictionary,
                    rtol=rcond,
                )

            coefficients = inverse @ target

            residual = (
                target
                - selected_dictionary @ coefficients
            )

            relative_residual = (
                torch.linalg.vector_norm(residual)
                / original_norm
            )

            if relative_residual <= residual_tolerance:
                break

        count = len(selected)

        coefficients_out[row, :count] = coefficients

        dopplers_out[row, :count] = frequencies[selected]

    return coefficients_out, dopplers_out


# ============================================================
# Public Doppler quantization interface
# ============================================================


def quantize_dopplers(
    cir: ChannelRealization,
    doppler_resolution_hz: float,
    method: str = "exact",
    num_components: int | None = None,
    doppler_bounds_hz: tuple[float, float] | None = None,
    rounding: str = "round",
    residual_tolerance: float = 1e-8,
    rcond: float | None = None,
) -> ChannelRealization:
    """Quantize or approximate a channel's Doppler evolution.

    Parameters
    ----------
    cir : ChannelRealization
        Original sampled continuous-delay CIR.

    doppler_resolution_hz : float
        Desired Doppler grid spacing in Hz.

        For full-CP OTFS, a typical choice is:

            Fs / (N * (M + CP))

        Other grid definitions are supported.

    method : {"exact", "single", "spectral", "dominant"}
        exact:
            Quantize known physical Dopplers directly.
            Requires cir.paths.

        single:
            Select the best-fitting grid-aligned complex
            exponential for each original path.

        spectral:
            Fit all permitted Doppler components using
            least-squares spectral projection.

        dominant:
            Select at most num_components Doppler components
            per original path using OMP.

    num_components : int or None, optional
        Maximum number of components per original path
        for the dominant method.

    doppler_bounds_hz : tuple of float or None, optional
        Minimum and maximum permitted Doppler frequencies.

        Approximation methods additionally restrict candidate
        frequencies to the sampled Nyquist interval.

        For exact quantization, bounds are checked against
        the quantized physical Dopplers.

    rounding : {"round", "floor", "ceil"}, optional
        Quantization rule for the exact method.

        Approximation methods select frequencies by minimizing
        approximation error rather than rounding a separately
        estimated Doppler frequency.

    residual_tolerance : float, optional
        Relative residual norm below which OMP stops.

        For example, 1e-3 means that the residual vector norm
        must be at most 0.1 percent of the original norm.

    rcond : float or None, optional
        Relative singular-value threshold for pseudoinverse
        calculations.

        Increasing this threshold can improve numerical
        stability for closely spaced Doppler components,
        but may reduce approximation accuracy.

        None uses PyTorch's default threshold.

    Returns
    -------
    ChannelRealization
        Channel represented by grid-aligned Doppler components.

        Delays are unchanged, although multiple components
        may share an original path delay.

        Exact physical path metadata describes the newly
        constructed channel, not the original stochastic
        propagation mechanism.

    Notes
    -----
    Spectral projection describes the original coefficients
    over a finite observation interval. Even exact fitting
    over that interval does not establish that the original
    physical Dopplers were grid-aligned.

    No channel normalization is applied.
    """

    _validate_resolution(
        doppler_resolution_hz,
        "Doppler resolution",
    )

    _validate_doppler_bounds(
        doppler_bounds_hz
    )

    methods = (
        "exact",
        "single",
        "spectral",
        "dominant",
    )

    if method not in methods:
        raise ValueError(
            f"method must be one of {methods}."
        )

    if method == "dominant":

        if (
            type(num_components) is not int
            or num_components <= 0
        ):
            raise ValueError(
                "The dominant method requires a positive "
                "integer num_components."
            )

    elif num_components is not None:

        raise ValueError(
            "num_components is only used by "
            "the dominant method."
        )

    if not (
        math.isfinite(residual_tolerance)
        and 0 <= residual_tolerance < 1
    ):
        raise ValueError(
            "residual_tolerance must be in [0, 1)."
        )

    if rcond is not None:

        if not (
            math.isfinite(rcond)
            and 0 <= rcond < 1
        ):
            raise ValueError(
                "rcond must be in [0, 1)."
            )

    # Known physical parameters require no estimation.
    if method == "exact":

        return _quantize_exact(
            cir=cir,
            resolution=doppler_resolution_hz,
            rounding=rounding,
            bounds=doppler_bounds_hz,
        )

    if rounding != "round":
        raise ValueError(
            "rounding is only applicable to "
            "exact Doppler quantization."
        )

    # --------------------------------------------------------
    # Construct the approximation grid.
    # --------------------------------------------------------

    frequencies = _doppler_grid(
        sampling_frequency=cir.sampling_frequency,
        resolution=doppler_resolution_hz,
        bounds=doppler_bounds_hz,
        device=cir.a.device,
    )

    Q = cir.num_time_steps

    K = frequencies.numel()

    # With one observation, Doppler cannot be identified.
    if Q < 2:
        raise ValueError(
            "Doppler approximation requires at least "
            "two time snapshots."
        )

    if method == "dominant":

        if num_components > min(Q, K):
            raise ValueError(
                "num_components cannot exceed the number "
                "of snapshots or candidate frequencies."
            )

    # Flatten the leading dimensions to process all original
    # paths independently using a common Doppler dictionary.
    path_shape = cir.a.shape[:-1]

    samples = cir.a.reshape(
        -1, Q
    ).to(torch.complex128)

    # --------------------------------------------------------
    # Efficient projection for an orthogonal DFT grid.
    # --------------------------------------------------------

    if _matching_dft_grid(
        Q,
        cir.sampling_frequency,
        doppler_resolution_hz,
    ):

        spectrum = _dft_coefficients(
            samples=samples,
            frequencies=frequencies,
            resolution=doppler_resolution_hz,
        )

        if method == "spectral":

            coefficients = spectrum

            dopplers = frequencies.expand(
                samples.shape[0],
                -1,
            )

        else:

            count = (
                1
                if method == "single"
                else num_components
            )

            selected = spectrum.abs().topk(
                count,
                dim=-1,
            ).indices

            coefficients = spectrum.gather(
                dim=-1,
                index=selected,
            )

            dopplers = frequencies[selected]

    # --------------------------------------------------------
    # General projection for arbitrary Doppler grids.
    # --------------------------------------------------------

    else:

        dictionary = _build_dictionary(
            num_time_steps=Q,
            sampling_frequency=cir.sampling_frequency,
            frequencies=frequencies,
        )

        if method == "single":

            coefficients, dopplers = _single_projection(
                samples,
                dictionary,
                frequencies,
            )

        elif method == "spectral":

            coefficients, dopplers = _spectral_projection(
                samples,
                dictionary,
                frequencies,
                rcond=rcond,
            )

        else:

            coefficients, dopplers = _dominant_projection(
                samples,
                dictionary,
                frequencies,
                num_components,
                residual_tolerance,
                rcond=rcond,
            )

    # --------------------------------------------------------
    # Convert local fitted coefficients into physical gains.
    # --------------------------------------------------------

    components_per_path = coefficients.shape[-1]

    # Restore the original physical link dimensions and
    # introduce a Doppler-component axis for each path.
    coefficients = coefficients.reshape(
        *path_shape,
        components_per_path,
    )

    dopplers = dopplers.reshape(
        *path_shape,
        components_per_path,
    )

    # Match the frequency precision used by the reconstructed
    # physical path parameters.
    dopplers = dopplers.to(
        cir.a.real.dtype
    ).to(torch.float64)

    # The dictionary uses time relative to the beginning
    # of the observation interval.
    #
    # Convert its local gains to gains at physical t=0.
    gains = coefficients * torch.exp(
        -2j
        * math.pi
        * dopplers
        * cir.time_origin
    )

    # Every Doppler component inherits the physical delay
    # of the original path.
    delays = cir.tau[..., None].expand(
        *path_shape,
        components_per_path,
    )

    # Merge the original path and Doppler-component axes.
    #
    # [B, R, Ra, T, Ta, P, K]
    # becomes
    # [B, R, Ra, T, Ta, P*K]
    gains = gains.flatten(start_dim=-2)

    delays = delays.flatten(start_dim=-2)

    dopplers = dopplers.flatten(start_dim=-2)

    return _reconstruct_cir(
        original=cir,
        gains=gains,
        delays_s=delays,
        dopplers_hz=dopplers,
    )


# ============================================================
# Combined delay and Doppler quantization
# ============================================================


def quantize_channel(
    cir: ChannelRealization,
    delay_resolution_s: float,
    doppler_resolution_hz: float,
    method: str = "exact",
    delay_rounding: str = "round",
    doppler_rounding: str = "round",
    num_components: int | None = None,
    doppler_bounds_hz: tuple[float, float] | None = None,
    residual_tolerance: float = 1e-8,
    rcond: float | None = None,
) -> ChannelRealization:
    """Quantize both delay and Doppler coordinates.

    Delay quantization is performed first, preserving the
    original coefficient evolution.

    The requested Doppler quantization or approximation
    method is then applied.

    This operation does not modify the original realization.
    """

    delay_quantized = quantize_delays(
        cir=cir,
        delay_resolution_s=delay_resolution_s,
        rounding=delay_rounding,
    )

    return quantize_dopplers(
        cir=delay_quantized,
        doppler_resolution_hz=doppler_resolution_hz,
        method=method,
        num_components=num_components,
        doppler_bounds_hz=doppler_bounds_hz,
        rounding=doppler_rounding,
        residual_tolerance=residual_tolerance,
        rcond=rcond,
    )


# ============================================================
# Quantization error
# ============================================================


def channel_quantization_nmse(
    original: ChannelRealization,
    quantized: ChannelRealization,
    support: DelaySupport | None = None,
    interpolation_margin: int | None = None,
) -> torch.Tensor:
    """Measure channel distortion caused by quantization.

    Both realizations are discretized using the same
    delay support, sampling frequency and observation times.

    Computes:

        NMSE = sum |h_original - h_quantized|^2
               / sum |h_original|^2

    Parameters
    ----------
    original : ChannelRealization
        Reference channel.

    quantized : ChannelRealization
        Quantized or approximated channel.

    support : DelaySupport or None, optional
        Common discrete delay support.

        If None, support is inferred from the active delays
        of both realizations.

    interpolation_margin : int or None, optional
        Additional taps used during automatic support selection.

    Returns
    -------
    torch.Tensor
        NMSE for each device-to-device link.

        Shape: [B, R, T].

        Energy is summed across receiving antennas,
        transmitting antennas, time and delay.

    Notes
    -----
    The two channels need not contain the same number
    of physical path slots.

    No normalization is applied before comparison.

    The metric depends on the selected sampling frequency
    and delay support.

    For a zero-energy reference:
        zero approximation error returns zero;
        nonzero approximation error returns infinity.
    """

    if original.a.shape[:5] != quantized.a.shape[:5]:
        raise ValueError(
            "Channel batch and spatial dimensions must match."
        )

    if original.a.device != quantized.a.device:
        raise ValueError(
            "Both channels must be on the same device."
        )

    if original.num_time_steps != quantized.num_time_steps:
        raise ValueError(
            "Channel observation lengths must match."
        )

    if original.sampling_frequency != quantized.sampling_frequency:
        raise ValueError(
            "Channel sampling frequencies must match."
        )

    timing_error_samples = (
        abs(original.time_origin - quantized.time_origin)
        * original.sampling_frequency
    )

    if timing_error_samples > 1e-6:
        raise ValueError(
            "Channel observation times must match."
        )

    if support is not None and interpolation_margin is not None:
        raise ValueError(
            "Specify explicit support or an interpolation "
            "margin, not both."
        )

    # Both channels must use identical discrete delay axes.
    if support is None:

        original_active = torch.any(
            original.a != 0,
            dim=-1,
        )

        quantized_active = torch.any(
            quantized.a != 0,
            dim=-1,
        )

        delays = torch.cat([
            original.tau[original_active].to(torch.float64),
            quantized.tau[quantized_active].to(torch.float64),
        ])

        if delays.numel() == 0:

            delays = torch.zeros(
                1,
                dtype=torch.float64,
                device=original.a.device,
            )

        support = DelaySupport.from_delays(
            delays_s=delays,
            sampling_frequency=original.sampling_frequency,
            interpolation_margin=interpolation_margin,
        )

    h_original = discretize_channel(
        original,
        support=support,
        normalize=False,
    ).taps.to(torch.complex128)

    h_quantized = discretize_channel(
        quantized,
        support=support,
        normalize=False,
    ).taps.to(torch.complex128)

    # Input shape:
    # [B, R, Ra, T, Ta, Q, L]
    #
    # Sum over Ra, Ta, Q and L.
    # Output shape: [B, R, T]
    energy_dimensions = (2, 4, 5, 6)

    error_energy = (
        (h_original - h_quantized)
        .abs()
        .square()
        .sum(dim=energy_dimensions)
    )

    reference_energy = (
        h_original
        .abs()
        .square()
        .sum(dim=energy_dimensions)
    )

    zero_reference = torch.where(
        error_energy == 0,
        torch.zeros_like(error_energy),
        torch.full_like(error_energy, torch.inf),
    )

    safe_energy = torch.where(
        reference_energy > 0,
        reference_energy,
        torch.ones_like(reference_energy),
    )

    return torch.where(
        reference_energy > 0,
        error_energy / safe_energy,
        zero_reference,
    )