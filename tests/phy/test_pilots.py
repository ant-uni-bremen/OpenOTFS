"""Unit tests for embedded OTFS pilot patterns.

Validates pilot positioning, guard regions, pilot values
and compatibility with Sionna's ResourceGrid.
"""

import numpy as np
import torch
import pytest

from sionna.phy.ofdm import ResourceGrid, ResourceGridMapper
from otfs_sim.phy.pilots import EmbeddedOTFSPilotPattern


N = 8
M = 16
SUBCARRIER_SPACING = 15e3
PILOT_SYMBOL = 2 + 1j

GUARD_CONFIGS = [(0, 0), (1, 1), (3, 2)]


def create_pilot_pattern(lmax, kmax):
    """Create an unnormalized SISO embedded pilot pattern."""

    return EmbeddedOTFSPilotPattern(
        num_ofdm_symbols=N,
        fft_size=M,
        subcarrier_spacing=SUBCARRIER_SPACING,
        num_tx=1,
        num_streams_per_tx=1,
        lmax=lmax,
        kmax=kmax,
        pilot_symbol=PILOT_SYMBOL,
        normalize=False,
    )


@pytest.mark.parametrize("lmax, kmax", GUARD_CONFIGS)
def test_pilot_position(lmax, kmax):
    """Verify that the pilot is centered in the DD grid."""

    pattern = create_pilot_pattern(lmax, kmax)
    info = pattern.pilot_info

    assert info["pilot_doppler_idx"] == N // 2
    assert info["pilot_delay_idx"] == M // 2


@pytest.mark.parametrize("lmax, kmax", GUARD_CONFIGS)
def test_pilot_guard_mask(lmax, kmax):
    """Verify the reserved region around the pilot."""

    pattern = create_pilot_pattern(lmax, kmax)

    # The current implementation reserves every Doppler bin
    # within the selected delay interval.
    mask_ref = np.zeros((1, 1, N, M), dtype=bool)

    delay_start = M // 2 - lmax
    delay_end = M // 2 + lmax + 1

    mask_ref[..., delay_start:delay_end] = True

    np.testing.assert_array_equal(
        pattern.mask.detach().cpu().numpy(),
        mask_ref,
    )


@pytest.mark.parametrize("lmax, kmax", GUARD_CONFIGS)
def test_pilot_values(lmax, kmax):
    """Verify that guards are zero and the center pilot is nonzero."""

    pattern = create_pilot_pattern(lmax, kmax)

    mask = (
        pattern.mask.detach().cpu().numpy()[0, 0]
        .astype(bool)
    )

    pilots = pattern.pilots.detach().cpu().numpy()[0, 0]

    num_reserved = N * (2 * lmax + 1)

    assert pilots.shape == (num_reserved,)

    # Reconstruct the reserved region in the DD grid.
    grid = np.zeros((N, M), dtype=np.complex64)
    grid[mask] = pilots

    grid_ref = np.zeros_like(grid)
    grid_ref[N // 2, M // 2] = PILOT_SYMBOL

    np.testing.assert_array_equal(grid, grid_ref)


def test_pilot_resource_grid_mapping():
    """Verify pilot and data placement through Sionna's grid mapper."""

    lmax, kmax = 2, 1

    pattern = create_pilot_pattern(lmax, kmax)

    resource_grid = ResourceGrid(
        num_ofdm_symbols=N,
        fft_size=M,
        subcarrier_spacing=SUBCARRIER_SPACING,
        num_tx=1,
        num_streams_per_tx=1,
        pilot_pattern=pattern,
    )

    mapper = ResourceGridMapper(resource_grid)

    num_data = N * M - N * (2 * lmax + 1)

    # Distinct data symbols expose incorrect mapping order.
    data = np.arange(
        1, num_data + 1
    ).astype(np.complex64)

    data = data.reshape(1, 1, 1, -1)

    grid = mapper(
        torch.as_tensor(data)
    ).detach().cpu().numpy()

    mask = (
        pattern.mask.detach().cpu().numpy()[0, 0]
        .astype(bool)
    )

    # Independently construct the expected DD resource grid.
    grid_ref = np.zeros((N, M), dtype=np.complex64)
    grid_ref[~mask] = data.flatten()
    grid_ref[N // 2, M // 2] = PILOT_SYMBOL

    assert grid.shape == (1, 1, 1, N, M)

    np.testing.assert_array_equal(
        grid[0, 0, 0],
        grid_ref,
    )