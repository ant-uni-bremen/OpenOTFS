"""End-to-end integration tests for the OFDM simulation model.

Verifies coded transmission through deterministic SISO channels
with perfect and estimated CSI.
"""

import numpy as np
import pytest
import torch

from sionna.phy import config as sionna_config

from otfs_sim.models.ofdm_model import OFDMSimulationModel
from otfs_sim.utils.config import SimulationConfig


@pytest.mark.parametrize(
    "channel_case", ["single", "static_multipath"]
)
@pytest.mark.parametrize(
    "csi_mode", ["perfect", "estimated"]
)
@torch.no_grad()
def test_ofdm_end_to_end(channel_case, csi_mode):
    """Verify successful bit recovery at high Eb/N0."""

    # Reset Sionna's random generators for reproducibility.
    sionna_config.seed = 42

    config = SimulationConfig(
        waveform="ofdm",
        num_ofdm_symbols=8,
        fft_size=16,
        subcarrier_spacing=15e3,
        cyclic_prefix_length=4,
        pilot_ofdm_symbol_indices=[2, 5],
        num_bits_per_symbol=2,
        coderate=0.5,
        coded_ber=True,
        channel_backend="dd",
        channel_case=channel_case,
        channel_l_min=0,
        channel_l_max=3,
        channel_normalize=False,
        use_lmmse=True,
        csi_mode=csi_mode,
    )

    model = OFDMSimulationModel(config)

    # High Eb/N0 isolates functional errors from noise-induced errors.
    b, b_hat = model(batch_size=1, ebno_db=40.0)

    assert b.shape == b_hat.shape
    assert torch.isfinite(b_hat).all().item()

    np.testing.assert_array_equal(
        b_hat.detach().cpu().numpy(),
        b.detach().cpu().numpy(),
        err_msg=(
            f"OFDM bit recovery failed: "
            f"{channel_case}, {csi_mode} CSI"
        ),
    )