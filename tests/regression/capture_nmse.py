"""
Capture pre-migration channel estimation NMSE references.

OFDM is evaluated in the time-frequency domain.
OTFS is evaluated in the delay-time domain.

The results are intended for within-waveform regression
comparisons, not direct comparisons between waveforms.
"""

import json
from pathlib import Path
from itertools import product

import numpy as np
import torch
from sionna.phy import config as sionna_config

from tests.regression.benchmark_utils import (
    create_model,
    WAVEFORMS,
    CHANNELS,
    EBNO_VALUES,
    SEED,
)


NUM_FRAMES = 50

REFERENCE_PATH = (
    Path(__file__).parent / "references" / "nmse_v1.json"
)


def compute_nmse(h_true, h_est):
    """Compute normalized squared channel reconstruction error."""

    h_true = np.asarray(h_true, dtype=np.complex128)
    h_est = np.asarray(h_est, dtype=np.complex128)

    assert h_true.shape == h_est.shape

    error_power = np.sum(np.abs(h_true - h_est)**2)
    true_power = np.sum(np.abs(h_true)**2)

    return float(error_power / (true_power + 1e-12))


def extract_channels(model, waveform, frame):
    """Extract comparable true and estimated channel responses."""

    if waveform == "ofdm":

        # Remove inactive subcarriers to match the LS estimate.
        h_true = model.remove_nulled_scs(
            frame["h_freq_true"]
        ).detach().cpu().numpy()

        h_est = frame["h_hat"].detach().cpu().numpy()

    elif waveform == "otfs":

        h_true = frame["gs_true"].detach().cpu().numpy()
        h_est = frame["gs_for_lmmse"].detach().cpu().numpy()

        # Estimated and true channels may have different
        # delay supports. Pad missing delay taps with zeros.
        max_delay = max(h_true.shape[0], h_est.shape[0])

        h_true = np.pad(
            h_true,
            ((0, max_delay - h_true.shape[0]), (0, 0)),
        )

        h_est = np.pad(
            h_est,
            ((0, max_delay - h_est.shape[0]), (0, 0)),
        )

    else:
        raise ValueError(f"Unsupported waveform: {waveform}")

    return h_true, h_est


@torch.no_grad()
def capture_nmse():
    """Evaluate channel reconstruction accuracy over fixed frames."""

    results = []

    for waveform, channel in product(WAVEFORMS, CHANNELS):

        model = create_model(waveform, channel, "estimated")

        for ebno in EBNO_VALUES:

            sionna_config.seed = SEED
            values = []

            for _ in range(NUM_FRAMES):

                frame = model.run_frame_debug(
                    batch_size=1,
                    ebno_db=float(ebno),
                )

                h_true, h_est = extract_channels(
                    model, waveform, frame
                )

                values.append(compute_nmse(h_true, h_est))

            results.append({
                "waveform": waveform,
                "channel": channel,
                "ebno_db": ebno,
                "nmse_mean": float(np.mean(values)),
                "nmse_std": float(np.std(values, ddof=1)),
                "nmse_values": values,
                "num_frames": NUM_FRAMES,
            })

            print(
                f"{waveform.upper():4s} | "
                f"{channel:18s} | "
                f"Eb/N0={ebno:2d} dB | "
                f"NMSE={np.mean(values):.4e}"
            )

    return results


if __name__ == "__main__":

    # Protect the original pre-migration reference.
    if REFERENCE_PATH.exists():
        raise FileExistsError(
            f"Reference already exists: {REFERENCE_PATH}"
        )

    results = capture_nmse()

    with REFERENCE_PATH.open("x") as file:
        json.dump(
            {
                "seed": SEED,
                "num_frames": NUM_FRAMES,
                "results": results,
            },
            file,
            indent=4,
        )

    print(f"\nBaseline saved to {REFERENCE_PATH}")