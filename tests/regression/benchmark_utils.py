"""
Shared configurations for BER regression benchmarks.

Use identical configurations and random seeds before and
after migration to isolate implementation-related changes.
"""

from otfs_sim.utils.config import SimulationConfig
from otfs_sim.models.ofdm_model import OFDMSimulationModel
from otfs_sim.models.otfs_model import OTFSSimulationModel


WAVEFORMS = ["ofdm", "otfs"]
CSI_MODES = ["perfect", "estimated"]
CHANNELS = ["static_multipath", "high_doppler"]
EBNO_VALUES = [0, 5, 10, 15]

SEED = 42
NUM_FRAMES = 100
BATCH_SIZE = 1


def create_model(waveform, channel_case, csi_mode):
    """Create a model using a fixed regression configuration."""

    config = SimulationConfig(
        waveform=waveform,
        seed=SEED,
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

        # OTFS embedded pilot configuration.
        use_pilots=True,
        lmax=3,
        kmax=5,
        estimator_detection_mode="threshold",
    )

    if waveform == "ofdm":
        return OFDMSimulationModel(config)

    if waveform == "otfs":
        return OTFSSimulationModel(config)

    raise ValueError(f"Unsupported waveform: {waveform}")