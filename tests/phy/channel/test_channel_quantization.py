"""Mathematical validation of delay and Doppler quantization.

Tests exact parameter quantization, single-component fitting,
full spectral projection, Orthogonal Matching Pursuit,
physical time references and channel approximation NMSE.

Controlled multi-component CIRs are used to validate
stochastic-channel approximation independently of OpenNTN.
"""

import math

import pytest
import torch

from otfs_sim.phy.channel.channel_types import (
    ChannelRealization,
)

from otfs_sim.phy.channel.synthetic_channel import (
    PhysicalPathChannel,
)

from otfs_sim.phy.channel.channel_discretization import (
    DelaySupport,
    discretize_channel,
)

from otfs_sim.phy.channel.channel_quantization import (
    quantize_delays,
    quantize_dopplers,
    quantize_channel,
    channel_quantization_nmse,
)


FS = 64e3

Q = 64

# Matches the DFT resolution of the observation.
DOPPLER_RESOLUTION = FS / Q

DELAY_RESOLUTION = 1 / FS

BOUNDS = (-8e3, 8e3)


# ============================================================
# Test helpers
# ============================================================


def make_physical_channel(
    gains,
    delays,
    dopplers,
    time_origin=0.0,
    batch_size=1,
):
    """Generate a channel with known physical path parameters.

    Delays are provided in sample units for convenience.
    """

    generator = PhysicalPathChannel(
        gains=gains,
        delays_s=(
            torch.as_tensor(
                delays,
                dtype=torch.float64,
            ) / FS
        ),
        dopplers_hz=dopplers,
    )

    return generator.generate(
        batch_size=batch_size,
        num_time_steps=Q,
        sampling_frequency=FS,
        time_origin=time_origin,
    )


def make_mixture(
    gains,
    dopplers,
    delay=0,
    time_origin=0.0,
):
    """Create one original CIR path containing several Dopplers.

    This mimics a sampled stochastic path coefficient:

        a(t) = sum_i g_i * exp(j*2*pi*nu_i*t)

    No exact physical path metadata is supplied.

    The individual components therefore have to be
    discovered through Doppler approximation.
    """

    time = (
        time_origin
        + torch.arange(
            Q,
            dtype=torch.float64,
        ) / FS
    )

    a = torch.zeros(
        Q,
        dtype=torch.complex128,
    )

    for gain, doppler in zip(gains, dopplers):

        a += gain * torch.exp(
            2j * math.pi * doppler * time
        )

    return ChannelRealization(
        a=a.to(torch.complex64).reshape(
            1, 1, 1, 1, 1, 1, Q
        ),
        tau=torch.tensor(
            [delay / FS],
            dtype=torch.float32,
        ).reshape(
            1, 1, 1, 1, 1, 1
        ),
        sampling_frequency=FS,
        time_origin=time_origin,
    )


def scalar_nmse(original, quantized):
    """Convenience function for SISO, batch-size-one tests."""

    return channel_quantization_nmse(
        original,
        quantized,
    ).item()


def active_dopplers(cir, threshold=1e-5):
    """Return frequencies associated with non-negligible gains."""

    active = cir.paths.gains.abs() > threshold

    return cir.paths.dopplers_hz[active]


# ============================================================
# Delay quantization
# ============================================================


@pytest.mark.parametrize(
    "rounding,expected",
    [
        ("round", [0, 2, 3]),
        ("floor", [0, 1, 3]),
        ("ceil", [1, 2, 4]),
    ],
)
def test_delay_quantization(rounding, expected):

    original = make_physical_channel(
        gains=[1, 0.5j, 0.3],
        delays=[0.3, 1.7, 3.2],
        dopplers=[0, 1000, -2000],
    )

    quantized = quantize_delays(
        original,
        DELAY_RESOLUTION,
        rounding=rounding,
    )

    expected = torch.tensor(
        expected,
        dtype=torch.float32,
    ) / FS

    torch.testing.assert_close(
        quantized.tau.flatten(),
        expected,
        atol=1e-10,
        rtol=1e-6,
    )

    # Delay quantization must not alter path coefficients.
    torch.testing.assert_close(
        quantized.a,
        original.a,
    )

    torch.testing.assert_close(
        quantized.paths.dopplers_hz,
        original.paths.dopplers_hz,
    )

    torch.testing.assert_close(
        quantized.paths.gains,
        original.paths.gains,
    )


def test_delay_quantization_without_path_metadata():

    original = make_mixture(
        gains=[1, 0.5j],
        dopplers=[1000, -2000],
        delay=2.7,
    )

    quantized = quantize_delays(
        original,
        DELAY_RESOLUTION,
    )

    assert quantized.paths is None

    assert quantized.tau.item() * FS == pytest.approx(
        3,
        abs=1e-6,
    )

    torch.testing.assert_close(
        quantized.a,
        original.a,
    )


def test_paths_quantized_to_identical_delays():

    original = make_physical_channel(
        gains=[1, 0.5j],
        delays=[1.7, 2.3],
        dopplers=[1000, -2000],
    )

    quantized = quantize_delays(
        original,
        DELAY_RESOLUTION,
    )

    # Keep both paths despite their identical delays.
    assert quantized.num_paths == 2

    torch.testing.assert_close(
        quantized.tau.flatten() * FS,
        torch.tensor([2.0, 2.0]),
    )

    discrete = discretize_channel(quantized)

    expected = quantized.a.sum(dim=-2)

    torch.testing.assert_close(
        discrete.taps[..., 2],
        expected,
        atol=1e-6,
        rtol=1e-5,
    )


def test_original_channel_not_modified():

    original = make_physical_channel(
        gains=[1, 0.5j],
        delays=[1.7, 2.3],
        dopplers=[1300, -2700],
    )

    a_before = original.a.clone()

    tau_before = original.tau.clone()

    dopplers_before = (
        original.paths.dopplers_hz.clone()
    )

    quantize_channel(
        original,
        delay_resolution_s=DELAY_RESOLUTION,
        doppler_resolution_hz=DOPPLER_RESOLUTION,
    )

    torch.testing.assert_close(
        original.a, a_before
    )

    torch.testing.assert_close(
        original.tau, tau_before
    )

    torch.testing.assert_close(
        original.paths.dopplers_hz,
        dopplers_before,
    )


# ============================================================
# Exact Doppler quantization
# ============================================================


@pytest.mark.parametrize(
    "rounding,expected",
    [
        ("round", [1000, -3000, 0]),
        ("floor", [1000, -3000, 0]),
        ("ceil", [2000, -2000, 1000]),
    ],
)
def test_exact_doppler_quantization(rounding, expected):

    original = make_physical_channel(
        gains=[1, 0.5j, 0.3],
        delays=[0, 2, 3],
        dopplers=[1300, -2700, 400],
    )

    quantized = quantize_dopplers(
        original,
        DOPPLER_RESOLUTION,
        method="exact",
        rounding=rounding,
    )

    torch.testing.assert_close(
        quantized.paths.dopplers_hz.flatten(),
        torch.tensor(expected, dtype=torch.float32),
    )

    torch.testing.assert_close(
        quantized.paths.gains,
        original.paths.gains,
    )

    torch.testing.assert_close(
        quantized.tau,
        original.tau,
    )


def test_exact_doppler_time_evolution():

    original = make_physical_channel(
        gains=[0.8 + 0.2j],
        delays=[2],
        dopplers=[1700],
        time_origin=0.0013,
    )

    quantized = quantize_dopplers(
        original,
        DOPPLER_RESOLUTION,
        method="exact",
    )

    expected = (
        (0.8 + 0.2j)
        * torch.exp(
            2j
            * math.pi
            * 2000
            * original.time_samples
        )
    ).to(torch.complex64)

    torch.testing.assert_close(
        quantized.a.flatten(),
        expected,
        atol=1e-6,
        rtol=1e-5,
    )


def test_exact_requires_path_parameters():

    original = make_mixture(
        gains=[1],
        dopplers=[1000],
    )

    with pytest.raises(
        ValueError,
        match="physical path parameters",
    ):

        quantize_dopplers(
            original,
            DOPPLER_RESOLUTION,
            method="exact",
        )


def test_exact_preserves_physical_doppler_above_nyquist():
    """Known physical Doppler need not be estimated from samples."""

    original = make_physical_channel(
        gains=[1],
        delays=[0],
        dopplers=[40300],
    )

    quantized = quantize_dopplers(
        original,
        DOPPLER_RESOLUTION,
        method="exact",
    )

    assert quantized.paths.dopplers_hz.item() == 40000


# ============================================================
# Single-component approximation
# ============================================================


@pytest.mark.parametrize(
    "doppler", [-3000, 0, 5000]
)
def test_single_grid_aligned_doppler(doppler):

    original = make_mixture(
        gains=[0.8 + 0.3j],
        dopplers=[doppler],
    )

    quantized = quantize_dopplers(
        original,
        DOPPLER_RESOLUTION,
        method="single",
        doppler_bounds_hz=BOUNDS,
    )

    assert quantized.num_paths == 1

    assert quantized.paths.dopplers_hz.item() == pytest.approx(
        doppler
    )

    assert scalar_nmse(original, quantized) < 1e-12


def test_single_fractional_doppler():

    original = make_mixture(
        gains=[1],
        dopplers=[1700],
    )

    quantized = quantize_dopplers(
        original,
        DOPPLER_RESOLUTION,
        method="single",
        doppler_bounds_hz=BOUNDS,
    )

    assert quantized.paths.dopplers_hz.item() == 2000

    # Fractional Doppler cannot be reconstructed perfectly
    # using only one grid-aligned component.
    assert scalar_nmse(original, quantized) > 0


def test_single_selects_strongest_component():

    original = make_mixture(
        gains=[1, 0.3j, 0.2],
        dopplers=[2000, -3000, 5000],
    )

    quantized = quantize_dopplers(
        original,
        DOPPLER_RESOLUTION,
        method="single",
        doppler_bounds_hz=BOUNDS,
    )

    assert quantized.paths.dopplers_hz.item() == 2000

    # The discarded orthogonal components contribute
    # exactly their combined energy to the error.
    expected_nmse = (
        0.3**2 + 0.2**2
    ) / (
        1 + 0.3**2 + 0.2**2
    )

    assert scalar_nmse(
        original, quantized
    ) == pytest.approx(
        expected_nmse,
        abs=1e-6,
    )


def test_single_arbitrary_grid():
    """Validate dictionary fitting without the FFT shortcut."""

    original = make_mixture(
        gains=[0.8 + 0.2j],
        dopplers=[3000],
    )

    quantized = quantize_dopplers(
        original,
        doppler_resolution_hz=1500,
        method="single",
        doppler_bounds_hz=BOUNDS,
    )

    assert quantized.paths.dopplers_hz.item() == 3000

    assert scalar_nmse(original, quantized) < 1e-12


def test_single_respects_doppler_bounds():

    original = make_mixture(
        gains=[1],
        dopplers=[5000],
    )

    quantized = quantize_dopplers(
        original,
        DOPPLER_RESOLUTION,
        method="single",
        doppler_bounds_hz=(-2000, 2000),
    )

    assert (
        -2000
        <= quantized.paths.dopplers_hz.item()
        <= 2000
    )


# ============================================================
# Spectral projection
# ============================================================


def test_spectral_multiple_dopplers():

    original = make_mixture(
        gains=[1, 0.5j, 0.2],
        dopplers=[2000, -3000, 5000],
    )

    quantized = quantize_dopplers(
        original,
        DOPPLER_RESOLUTION,
        method="spectral",
        doppler_bounds_hz=BOUNDS,
    )

    expected = torch.tensor(
        [-3000, 2000, 5000],
        dtype=torch.float32,
    )

    recovered = active_dopplers(
        quantized
    ).sort().values

    torch.testing.assert_close(
        recovered,
        expected,
    )

    assert scalar_nmse(original, quantized) < 1e-12


def test_complete_dft_reconstructs_fractional_doppler():

    original = make_mixture(
        gains=[1, 0.4j],
        dopplers=[1750, -2300],
    )

    quantized = quantize_dopplers(
        original,
        DOPPLER_RESOLUTION,
        method="spectral",
    )

    # A complete DFT basis contains Q components.
    assert quantized.num_paths == Q

    # Fractional physical Dopplers are nevertheless
    # representable over the finite sampled interval.
    assert scalar_nmse(original, quantized) < 1e-11


def test_spectral_nonorthogonal_dictionary():

    original = make_mixture(
        gains=[1, 0.5j],
        dopplers=[1500, -3000],
    )

    quantized = quantize_dopplers(
        original,
        doppler_resolution_hz=1500,
        method="spectral",
        doppler_bounds_hz=BOUNDS,
    )

    recovered = active_dopplers(
        quantized
    ).sort().values

    expected = torch.tensor(
        [-3000, 1500],
        dtype=torch.float32,
    )

    torch.testing.assert_close(
        recovered,
        expected,
    )

    assert scalar_nmse(original, quantized) < 1e-11


def test_spectral_preserves_amplitude_fading():

    original = make_mixture(
        gains=[1, 0.8],
        dopplers=[1000, -2000],
    )

    quantized = quantize_dopplers(
        original,
        DOPPLER_RESOLUTION,
        method="spectral",
        doppler_bounds_hz=BOUNDS,
    )

    # Sum all newly introduced components sharing
    # the original path delay.
    reconstructed = quantized.a.sum(
        dim=-2,
        keepdim=True,
    )

    torch.testing.assert_close(
        reconstructed.abs(),
        original.a.abs(),
        atol=1e-6,
        rtol=1e-5,
    )


# ============================================================
# Dominant-component projection
# ============================================================


def test_dominant_selects_requested_components():

    original = make_mixture(
        gains=[1, 0.5j, 0.2],
        dopplers=[2000, -3000, 5000],
    )

    quantized = quantize_dopplers(
        original,
        DOPPLER_RESOLUTION,
        method="dominant",
        num_components=2,
        doppler_bounds_hz=BOUNDS,
    )

    assert quantized.num_paths == 2

    recovered = active_dopplers(
        quantized
    ).sort().values

    expected = torch.tensor(
        [-3000, 2000],
        dtype=torch.float32,
    )

    torch.testing.assert_close(
        recovered,
        expected,
    )

    expected_nmse = (
        0.2**2
        / (1 + 0.5**2 + 0.2**2)
    )

    assert scalar_nmse(
        original, quantized
    ) == pytest.approx(
        expected_nmse,
        abs=1e-6,
    )


def test_omp_nonorthogonal_grid():
    """Exercise actual OMP rather than the DFT shortcut."""

    original = make_mixture(
        gains=[1, 0.7j],
        dopplers=[1500, -4500],
    )

    quantized = quantize_dopplers(
        original,
        doppler_resolution_hz=1500,
        method="dominant",
        num_components=2,
        doppler_bounds_hz=BOUNDS,
    )

    recovered = active_dopplers(
        quantized
    ).sort().values

    expected = torch.tensor(
        [-4500, 1500],
        dtype=torch.float32,
    )

    torch.testing.assert_close(
        recovered,
        expected,
    )

    assert scalar_nmse(original, quantized) < 1e-11


def test_omp_early_stopping():

    original = make_mixture(
        gains=[1],
        dopplers=[1500],
    )

    quantized = quantize_dopplers(
        original,
        doppler_resolution_hz=1500,
        method="dominant",
        num_components=3,
        residual_tolerance=1e-6,
        doppler_bounds_hz=BOUNDS,
    )

    # The rectangular path tensor reserves three slots,
    # but OMP should only need one active component.
    assert quantized.num_paths == 3

    assert active_dopplers(
        quantized
    ).numel() == 1

    assert scalar_nmse(original, quantized) < 1e-11


def test_more_components_reduce_approximation_error():

    original = make_mixture(
        gains=[1, 0.5j, 0.2],
        dopplers=[1750, -2800, 4300],
    )

    errors = []

    for num_components in [1, 2, 3, 5]:

        quantized = quantize_dopplers(
            original,
            DOPPLER_RESOLUTION,
            method="dominant",
            num_components=num_components,
            doppler_bounds_hz=BOUNDS,
        )

        errors.append(
            scalar_nmse(original, quantized)
        )

    for previous, current in zip(
        errors[:-1], errors[1:]
    ):

        assert current <= previous + 1e-8


def test_single_and_one_component_omp_agree():

    original = make_mixture(
        gains=[1, 0.5j],
        dopplers=[1700, -2800],
    )

    single = quantize_dopplers(
        original,
        doppler_resolution_hz=1500,
        method="single",
        doppler_bounds_hz=BOUNDS,
    )

    dominant = quantize_dopplers(
        original,
        doppler_resolution_hz=1500,
        method="dominant",
        num_components=1,
        doppler_bounds_hz=BOUNDS,
    )

    torch.testing.assert_close(
        single.a,
        dominant.a,
        atol=1e-6,
        rtol=1e-5,
    )


# ============================================================
# Time references and channel metadata
# ============================================================


@pytest.mark.parametrize(
    "method,resolution,num_components",
    [
        ("single", 1000, None),
        ("spectral", 1000, None),
        ("spectral", 1500, None),
        ("dominant", 1500, 2),
    ],
)
def test_nonzero_observation_time(
    method,
    resolution,
    num_components,
):

    original = make_mixture(
        gains=[0.8 + 0.3j],
        dopplers=[3000],
        delay=2,
        time_origin=0.00137,
    )

    quantized = quantize_dopplers(
        original,
        resolution,
        method=method,
        num_components=num_components,
        doppler_bounds_hz=BOUNDS,
    )

    assert quantized.time_origin == original.time_origin

    assert (
        quantized.sampling_frequency
        == original.sampling_frequency
    )

    active = (
        quantized.paths.gains.abs() > 1e-5
    )

    gains = quantized.paths.gains[active]

    torch.testing.assert_close(
        gains,
        torch.tensor(
            [0.8 + 0.3j],
            dtype=torch.complex64,
        ),
        atol=1e-6,
        rtol=1e-5,
    )

    assert scalar_nmse(original, quantized) < 1e-11


# ============================================================
# Combined quantization
# ============================================================


@pytest.mark.parametrize(
    "method,num_components",
    [
        ("exact", None),
        ("single", None),
        ("spectral", None),
        ("dominant", 2),
    ],
)
def test_combined_quantization(
    method,
    num_components,
):

    original = make_physical_channel(
        gains=[1, 0.5j],
        delays=[0.3, 2.7],
        dopplers=[1700, -2300],
    )

    quantized = quantize_channel(
        original,
        delay_resolution_s=DELAY_RESOLUTION,
        doppler_resolution_hz=DOPPLER_RESOLUTION,
        method=method,
        num_components=num_components,
        doppler_bounds_hz=BOUNDS,
    )

    delay_indices = (
        quantized.tau * FS
    )

    doppler_indices = (
        quantized.paths.dopplers_hz
        / DOPPLER_RESOLUTION
    )

    torch.testing.assert_close(
        delay_indices,
        delay_indices.round(),
        atol=1e-6,
        rtol=0,
    )

    torch.testing.assert_close(
        doppler_indices,
        doppler_indices.round(),
        atol=1e-6,
        rtol=0,
    )


# ============================================================
# Independent batch and spatial processing
# ============================================================


def test_independent_batch_approximation():

    original = make_physical_channel(
        gains=[[1], [0.5j]],
        delays=[[0], [3]],
        dopplers=[[1000], [-3000]],
        batch_size=2,
    )

    # Remove ground-truth metadata to force approximation.
    sampled = ChannelRealization(
        a=original.a,
        tau=original.tau,
        sampling_frequency=FS,
    )

    quantized = quantize_dopplers(
        sampled,
        DOPPLER_RESOLUTION,
        method="single",
    )

    torch.testing.assert_close(
        quantized.paths.dopplers_hz.flatten(),
        torch.tensor([1000.0, -3000.0]),
    )

    nmse = channel_quantization_nmse(
        original,
        quantized,
    )

    assert nmse.shape == (2, 1, 1)

    assert torch.all(nmse < 1e-12)


def test_independent_spatial_links():

    # B=2, R=2, Ra=2, T=3, Ta=2, P=1
    shape = (2, 2, 2, 3, 2, 1)

    rng = torch.Generator().manual_seed(42)

    gains = torch.randn(
        shape,
        dtype=torch.complex64,
        generator=rng,
    )

    dopplers = torch.randint(
        -5,
        6,
        shape,
        generator=rng,
    ) * 1000

    generator = PhysicalPathChannel(
        gains=gains,
        delays_s=[0],
        dopplers_hz=dopplers,
    )

    original = generator.generate(
        batch_size=2,
        num_time_steps=Q,
        sampling_frequency=FS,
    )

    sampled = ChannelRealization(
        a=original.a,
        tau=original.tau,
        sampling_frequency=FS,
    )

    quantized = quantize_dopplers(
        sampled,
        DOPPLER_RESOLUTION,
        method="single",
        doppler_bounds_hz=BOUNDS,
    )

    torch.testing.assert_close(
        quantized.paths.dopplers_hz,
        dopplers.to(torch.float32),
    )

    nmse = channel_quantization_nmse(
        original,
        quantized,
    )

    assert nmse.shape == (2, 2, 3)

    assert torch.all(nmse < 1e-12)


# ============================================================
# NMSE validation
# ============================================================


def test_identical_channel_zero_nmse():

    original = make_physical_channel(
        gains=[1, 0.5j],
        delays=[0.5, 2],
        dopplers=[1700, -2300],
    )

    assert scalar_nmse(
        original, original
    ) == 0


def test_nmse_detects_delay_quantization():

    original = make_physical_channel(
        gains=[1],
        delays=[0.5],
        dopplers=[0],
    )

    quantized = quantize_delays(
        original,
        DELAY_RESOLUTION,
    )

    assert scalar_nmse(
        original, quantized
    ) > 0


def test_nmse_against_explicit_reference():

    original = make_physical_channel(
        gains=[1, 0.5j],
        delays=[0.5, 2.7],
        dopplers=[1700, -2300],
    )

    quantized = quantize_channel(
        original,
        delay_resolution_s=DELAY_RESOLUTION,
        doppler_resolution_hz=DOPPLER_RESOLUTION,
    )

    support = DelaySupport(-6, 9)

    h_original = discretize_channel(
        original,
        support=support,
    ).taps.to(torch.complex128)

    h_quantized = discretize_channel(
        quantized,
        support=support,
    ).taps.to(torch.complex128)

    expected = (
        (h_original - h_quantized)
        .abs()
        .square()
        .sum()
        / h_original.abs().square().sum()
    )

    measured = channel_quantization_nmse(
        original,
        quantized,
        support=support,
    )

    assert measured.item() == pytest.approx(
        expected.item(),
        abs=1e-10,
    )


def test_zero_reference_nmse():

    zero = make_physical_channel(
        gains=[0],
        delays=[0],
        dopplers=[0],
    )

    nonzero = make_physical_channel(
        gains=[1],
        delays=[0],
        dopplers=[0],
    )

    assert scalar_nmse(zero, zero) == 0

    assert math.isinf(
        scalar_nmse(zero, nonzero)
    )


def test_nmse_mismatched_observation_times():

    original = make_physical_channel(
        gains=[1],
        delays=[0],
        dopplers=[1000],
    )

    other = make_physical_channel(
        gains=[1],
        delays=[0],
        dopplers=[1000],
        time_origin=1 / FS,
    )

    with pytest.raises(
        ValueError,
        match="observation times",
    ):

        channel_quantization_nmse(
            original, other
        )


# ============================================================
# Input validation
# ============================================================


@pytest.mark.parametrize(
    "resolution",
    [0, -1, float("nan"), float("inf")],
)
def test_invalid_resolutions(resolution):

    original = make_mixture(
        gains=[1],
        dopplers=[1000],
    )

    with pytest.raises(ValueError):

        quantize_delays(
            original,
            resolution,
        )

    with pytest.raises(ValueError):

        quantize_dopplers(
            original,
            resolution,
            method="single",
        )


@pytest.mark.parametrize(
    "num_components",
    [None, 0, -1, 1000],
)
def test_invalid_component_count(num_components):

    original = make_mixture(
        gains=[1],
        dopplers=[1000],
    )

    with pytest.raises(ValueError):

        quantize_dopplers(
            original,
            DOPPLER_RESOLUTION,
            method="dominant",
            num_components=num_components,
        )


def test_invalid_doppler_bounds():

    original = make_mixture(
        gains=[1],
        dopplers=[1000],
    )

    with pytest.raises(ValueError):

        quantize_dopplers(
            original,
            DOPPLER_RESOLUTION,
            method="single",
            doppler_bounds_hz=(2000, -2000),
        )


def test_empty_doppler_grid():

    original = make_mixture(
        gains=[1],
        dopplers=[1000],
    )

    with pytest.raises(
        ValueError,
        match="No Doppler grid points",
    ):

        quantize_dopplers(
            original,
            DOPPLER_RESOLUTION,
            method="single",
            doppler_bounds_hz=(100, 200),
        )


def test_unknown_method():

    original = make_mixture(
        gains=[1],
        dopplers=[1000],
    )

    with pytest.raises(ValueError):

        quantize_dopplers(
            original,
            DOPPLER_RESOLUTION,
            method="unknown",
        )


def test_approximation_requires_multiple_snapshots():

    original = ChannelRealization(
        a=torch.ones(
            1, 1, 1, 1, 1, 1, 1,
            dtype=torch.complex64,
        ),
        tau=torch.zeros(
            1, 1, 1, 1,
        ),
        sampling_frequency=FS,
    )

    with pytest.raises(
        ValueError,
        match="two time snapshots",
    ):

        quantize_dopplers(
            original,
            DOPPLER_RESOLUTION,
            method="single",
        )