"""End-to-end integration tests for the OTFS simulation model.

Verifies coded transmission through deterministic SISO channels
with perfect and embedded-pilot estimated CSI.
"""

import numpy as np
import pytest
import torch

from sionna.phy import config as sionna_config

from otfs_sim.models.otfs_model import OTFSSimulationModel
from otfs_sim.utils.config import SimulationConfig


@pytest.mark.parametrize(
    "channel_case", ["single", "static_multipath"]
)
@pytest.mark.parametrize(
    "csi_mode", ["perfect", "estimated"]
)
@torch.no_grad()
def test_otfs_end_to_end(channel_case, csi_mode):
    """Verify successful bit recovery at high Eb/N0."""

    # Reset Sionna's random generators for reproducibility.
    sionna_config.seed = 42

    config = SimulationConfig(
        waveform="otfs",
        num_ofdm_symbols=8,
        fft_size=16,
        subcarrier_spacing=15e3,
        cyclic_prefix_length=4,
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

        # Keep identical pilot configurations across CSI modes.
        use_pilots=True,
        lmax=3,
        kmax=0,
        estimator_detection_mode="threshold",
    )

    model = OTFSSimulationModel(config)

    # Batch size 1 avoids the known channel batching limitations.
    b, b_hat = model(batch_size=1, ebno_db=40.0)

    assert b.shape == b_hat.shape
    assert torch.isfinite(b_hat).all().item()

    np.testing.assert_array_equal(
        b_hat.detach().cpu().numpy(),
        b.detach().cpu().numpy(),
        err_msg=(
            f"OTFS bit recovery failed: "
            f"{channel_case}, {csi_mode} CSI"
        ),
    )