"""
Unit tests for block-wise time-domain LMMSE equalization.

Validates CP removal, channel matrix construction, physical
channel application and LMMSE filtering.

The tests assume SISO transmission and a cyclic prefix
at least as long as the maximum channel delay.
"""

import numpy as np
import tensorflow as tf
import pytest

from otfs_sim.phy.equalizers import BlockLMMSEEqualizer


N = 4   # Number of time-domain blocks
M = 8   # Samples per block, excluding CP
CP = 3  # Cyclic prefix length

RTOL = 1e-5
ATOL = 1e-6


def generate_test_signal(shape):
    """Generate reproducible complex-valued samples."""
    rng = np.random.default_rng(42)

    return (
        rng.standard_normal(shape)
        + 1j * rng.standard_normal(shape)
    ).astype(np.complex64)


def generate_test_channel():
    """Generate a deterministic time-varying multipath channel."""

    q = np.arange(N * (M + CP))

    # Channel representation: [delay, time].
    gs = np.zeros((CP + 1, len(q)), dtype=np.complex64)

    gs[0, :] = 0.8
    gs[1, :] = 0.3 * np.exp(2j * np.pi * 0.02 * q)
    gs[3, :] = 0.2 * np.exp(-2j * np.pi * 0.03 * q)

    return gs


def build_reference_matrices(gs):
    """Construct channel matrices using explicit sample indexing."""

    G = np.zeros((N, M, M), dtype=np.complex64)

    for n in range(N):
        for m in range(M):

            # Absolute sample index, including preceding CPs.
            q = n * (M + CP) + CP + m

            for l in range(gs.shape[0]):

                # The CP converts linear convolution into
                # circular indexing within each useful block.
                G[n, m, (m - l) % M] += gs[l, q]

    return G


@pytest.mark.parametrize("cp_length", [0, CP])
def test_equalizer_cp_removal(cp_length):
    """Verify extraction of useful samples from serialized blocks."""

    x_blocks = generate_test_signal((1, N, M + cp_length))
    x_serial = x_blocks.reshape(1, -1)

    equalizer = BlockLMMSEEqualizer(N, M, cp_length)

    x_hat = equalizer.remove_cp_blocks(
        tf.constant(x_serial)
    ).numpy()

    x_ref = x_blocks[..., cp_length:]

    np.testing.assert_array_equal(x_hat, x_ref)


def test_block_channel_matrix_construction():
    """Compare channel matrices against explicit NumPy indexing."""

    gs = generate_test_channel()

    equalizer = BlockLMMSEEqualizer(N, M, CP)

    G = equalizer.build_block_channel_matrices(
        tf.constant(gs)
    ).numpy()

    G_ref = build_reference_matrices(gs)

    assert G.shape == (N, M, M)

    np.testing.assert_allclose(
        G, G_ref, rtol=RTOL, atol=ATOL
    )


def test_block_channel_matrix_application():
    """Verify matrix multiplication against direct convolution."""

    gs = generate_test_channel()
    x = generate_test_signal((N, M))

    # Insert CP and serialize the transmitted blocks.
    x_cp = np.concatenate([x[:, -CP:], x], axis=-1)
    x_serial = x_cp.reshape(-1)

    # Apply the time-varying channel directly.
    y_serial = np.zeros_like(x_serial)

    for q in range(len(x_serial)):
        for l in range(gs.shape[0]):
            if q >= l:
                y_serial[q] += gs[l, q] * x_serial[q - l]

    # Remove CP from each received block.
    y_ref = y_serial.reshape(N, M + CP)[:, CP:]

    equalizer = BlockLMMSEEqualizer(N, M, CP)

    G = equalizer.build_block_channel_matrices(
        tf.constant(gs)
    ).numpy()

    # Apply the effective channel matrix to each useful block.
    y_matrix = np.einsum("nij,nj->ni", G, x)

    np.testing.assert_allclose(
        y_matrix, y_ref, rtol=RTOL, atol=ATOL
    )


@pytest.mark.parametrize("noise_variance", [0.01, 0.1, 1.0])
def test_block_lmmse_numpy_reference(noise_variance):
    """Compare LMMSE filtering against an independent linear solver."""

    gs = generate_test_channel()

    y = generate_test_signal((1, N, M + CP))
    y_serial = y.reshape(1, -1)

    equalizer = BlockLMMSEEqualizer(N, M, CP)

    x_hat = equalizer(
        tf.constant(y_serial),
        tf.constant(gs),
        tf.constant(noise_variance, dtype=tf.float32),
    ).numpy()

    G_ref = build_reference_matrices(gs)
    y_blocks = y[0, :, CP:]

    x_ref = np.zeros((N, M), dtype=np.complex128)

    for n in range(N):

        # Use double precision for the independent reference.
        H = G_ref[n].astype(np.complex128)
        H_H = H.conj().T

        # Solve the regularized normal equations directly
        # rather than explicitly computing a matrix inverse.
        x_ref[n] = np.linalg.solve(
            H_H @ H + noise_variance * np.eye(M),
            H_H @ y_blocks[n],
        )

    np.testing.assert_allclose(
        x_hat,
        x_ref.reshape(1, -1),
        rtol=RTOL,
        atol=ATOL,
    )