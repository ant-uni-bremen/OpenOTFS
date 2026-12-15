"""Tests for common channel data structures."""

import pytest
import torch

from otfs_sim.phy.channel.channel_types import (
    PathParameters,
    ChannelRealization,
    ChannelGenerator,
)


PATH_SHAPE = (2, 1, 2, 3, 4, 5)
NUM_TIME_STEPS = 16
FS = 240e3


def make_paths():
    """Create valid multi-device, multi-antenna path parameters."""

    return PathParameters(
        gains=torch.ones(
            PATH_SHAPE, dtype=torch.complex64
        ),
        delays_s=torch.zeros(
            PATH_SHAPE, dtype=torch.float32
        ),
        dopplers_hz=torch.zeros(
            PATH_SHAPE, dtype=torch.float32
        ),
    )


def make_coefficients():
    """Create valid sampled CIR coefficients."""

    return torch.ones(
        (*PATH_SHAPE, NUM_TIME_STEPS),
        dtype=torch.complex64,
    )


def test_valid_path_parameters():
    paths = make_paths()

    assert paths.gains.shape == PATH_SHAPE
    assert paths.delays_s.shape == PATH_SHAPE
    assert paths.dopplers_hz.shape == PATH_SHAPE


def test_invalid_path_dimensions():
    with pytest.raises(ValueError):
        PathParameters(
            gains=torch.ones(5, dtype=torch.complex64),
            delays_s=torch.zeros(5),
            dopplers_hz=torch.zeros(5),
        )


def test_mismatched_path_shapes():
    with pytest.raises(ValueError):
        PathParameters(
            gains=torch.ones(
                PATH_SHAPE, dtype=torch.complex64
            ),
            delays_s=torch.zeros(5),
            dopplers_hz=torch.zeros(PATH_SHAPE),
        )


def test_invalid_gain_type():
    with pytest.raises(TypeError):
        PathParameters(
            gains=torch.ones(PATH_SHAPE),
            delays_s=torch.zeros(PATH_SHAPE),
            dopplers_hz=torch.zeros(PATH_SHAPE),
        )


def test_nonfinite_path_parameters():
    paths = make_paths()
    paths.dopplers_hz[..., 0] = float("nan")

    with pytest.raises(ValueError):
        PathParameters(
            gains=paths.gains,
            delays_s=paths.delays_s,
            dopplers_hz=paths.dopplers_hz,
        )


def test_realization_full_delay_shape():
    realization = ChannelRealization(
        a=make_coefficients(),
        tau=torch.zeros(PATH_SHAPE),
        sampling_frequency=FS,
    )

    assert realization.tau.shape == PATH_SHAPE
    assert realization.batch_size == 2
    assert realization.num_paths == 5
    assert realization.num_time_steps == NUM_TIME_STEPS


def test_realization_shared_antenna_delays():
    # [B, R, T, P]
    tau = torch.arange(
        30, dtype=torch.float32
    ).reshape(2, 1, 3, 5) * 1e-6

    realization = ChannelRealization(
        a=make_coefficients(),
        tau=tau,
        sampling_frequency=FS,
    )

    assert realization.tau.shape == PATH_SHAPE

    # All antenna pairs belonging to a device link
    # must share the original path delays.
    for rx_ant in range(2):
        for tx_ant in range(4):
            torch.testing.assert_close(
                realization.tau[:, :, rx_ant, :, tx_ant, :],
                tau,
            )


def test_realization_invalid_delay_shape():
    with pytest.raises(ValueError):
        ChannelRealization(
            a=make_coefficients(),
            tau=torch.zeros(5),
            sampling_frequency=FS,
        )


@pytest.mark.parametrize(
    "sampling_frequency", [0.0, -FS, float("nan"), float("inf")]
)
def test_invalid_sampling_frequency(sampling_frequency):
    with pytest.raises(ValueError):
        ChannelRealization(
            a=make_coefficients(),
            tau=torch.zeros(PATH_SHAPE),
            sampling_frequency=sampling_frequency,
        )


@pytest.mark.parametrize("time_origin", [0.0, 0.01, -0.01])
def test_observation_times(time_origin):
    realization = ChannelRealization(
        a=make_coefficients(),
        tau=torch.zeros(PATH_SHAPE),
        sampling_frequency=FS,
        time_origin=time_origin,
    )

    times = realization.time_samples

    assert times.shape == (NUM_TIME_STEPS,)
    assert times[0].item() == pytest.approx(time_origin)

    torch.testing.assert_close(
        torch.diff(times),
        torch.full(
            (NUM_TIME_STEPS - 1,),
            1.0 / FS,
            dtype=torch.float64,
        ),
    )


def test_realization_with_path_parameters():
    paths = make_paths()

    realization = ChannelRealization(
        a=make_coefficients(),
        tau=paths.delays_s,
        sampling_frequency=FS,
        paths=paths,
    )

    assert realization.paths is paths


def test_realization_without_path_parameters():
    realization = ChannelRealization(
        a=make_coefficients(),
        tau=torch.zeros(PATH_SHAPE),
        sampling_frequency=FS,
    )

    assert realization.paths is None


def test_inconsistent_path_delays():
    paths = make_paths()

    with pytest.raises(ValueError):
        ChannelRealization(
            a=make_coefficients(),
            tau=torch.full(PATH_SHAPE, 1e-6),
            sampling_frequency=FS,
            paths=paths,
        )


def test_generator_interface_is_abstract():
    with pytest.raises(TypeError):
        ChannelGenerator()