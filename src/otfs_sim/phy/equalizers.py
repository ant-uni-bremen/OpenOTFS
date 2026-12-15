"""Block-wise time-domain LMMSE equalization.

Supports CP-OFDM and CP-OTFS by independently equalizing
time-domain blocks after cyclic prefix removal.

Tensor conventions:
    y_time_serial: [..., N * (M + CP)]
    gs:            [delay, time]
    G_blocks:      [N, M, M]
    x_hat:         [..., N * M]

Currently uses a shared SISO channel across leading dimensions.
"""

import torch

from sionna.phy import Block
from sionna.phy.mimo.equalization import lmmse_matrix


class BlockLMMSEEqualizer(Block):
    """Apply block-wise LMMSE equalization in the time domain."""

    def __init__(
        self,
        num_blocks,
        fft_size,
        cyclic_prefix_length,
    ):
        super().__init__()

        self.num_blocks = num_blocks
        self.fft_size = fft_size
        self.cyclic_prefix_length = cyclic_prefix_length

    def remove_cp_blocks(self, x_time_serial):
        """Split serialized samples into blocks and remove their CP."""

        block_len = (
            self.fft_size + self.cyclic_prefix_length
        )

        # Discard trailing incomplete blocks.
        rest = x_time_serial.shape[-1] % block_len

        if rest > 0:
            x_time_serial = x_time_serial[..., :-rest]

        # Keep only the expected number of frame blocks.
        expected_len = self.num_blocks * block_len
        x_time_serial = x_time_serial[..., :expected_len]

        x_blocks_cp = x_time_serial.reshape(
            *x_time_serial.shape[:-1],
            self.num_blocks,
            block_len,
        )

        # Remove the cyclic prefix from each block.
        if self.cyclic_prefix_length > 0:
            return x_blocks_cp[..., self.cyclic_prefix_length:]

        return x_blocks_cp

    def build_block_channel_matrices(self, gs):
        """Construct one effective channel matrix per time block.

        Args:
            gs: Delay-time channel with shape [delay, time].

        Returns:
            G_blocks: Channel matrices with shape [N, M, M].

        Matrices are circulant for time-invariant channels,
        but generally not circulant for time-varying channels.
        """

        N = self.num_blocks
        M = self.fft_size
        L = gs.shape[0]

        block_len = M + self.cyclic_prefix_length

        device = gs.device

        m = torch.arange(M, device=device)
        ell = torch.arange(L, device=device)
        n = torch.arange(N, device=device)

        # Absolute receiver sample indices, including CPs.
        # Shape: [N, M].
        q_idx = (
            n[:, None] * block_len
            + self.cyclic_prefix_length
            + m[None, :]
        )

        # Extract the time-dependent coefficient for each delay.
        # [L, N, M] -> [N, M, L].
        values = gs[:, q_idx].permute(1, 2, 0)

        # Circular column indexing induced by CP removal.
        col_idx = (
            m[None, :, None] - ell[None, None, :]
        ) % M

        col_idx = col_idx.expand(N, M, L)

        G_blocks = torch.zeros(
            (N, M, M),
            dtype=gs.dtype,
            device=device,
        )

        # Accumulate channel coefficients at their corresponding
        # matrix columns, preserving duplicate-index summation.
        G_blocks.scatter_add_(
            dim=-1,
            index=col_idx,
            src=values,
        )

        return G_blocks

    def call(self, y_time_serial, gs, no):
        """Equalize received blocks and serialize useful samples."""

        # Extract received samples without CP.
        y_blocks = self.remove_cp_blocks(y_time_serial)

        # Construct effective time-domain channel matrices.
        G_blocks = self.build_block_channel_matrices(gs)

        sigma2 = torch.as_tensor(
            no,
            dtype=y_blocks.dtype,
            device=y_blocks.device,
        )

        # White-noise covariance: S = sigma_w^2 * I.
        eye = torch.eye(
            self.fft_size,
            dtype=y_blocks.dtype,
            device=y_blocks.device,
        )

        S = sigma2 * eye.unsqueeze(0).expand(
            self.num_blocks, -1, -1
        )

        # LMMSE filter: W = H^H (H H^H + S)^-1.
        W = lmmse_matrix(G_blocks, S)

        # Apply the corresponding filter to each received block.
        x_hat_blocks = torch.einsum(
            "nij,...nj->...ni",
            W,
            y_blocks,
        )

        # Serialize equalized blocks without their CP.
        return x_hat_blocks.flatten(start_dim=-2)