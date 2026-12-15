"""
Capture pre-migration BER reference results.

Run manually before changing Sionna or OpenNTN versions.
Reference files must not be regenerated during normal testing.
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
    CSI_MODES,
    CHANNELS,
    EBNO_VALUES,
    SEED,
    NUM_FRAMES,
    BATCH_SIZE,
)


REFERENCE_PATH = (
    Path(__file__).parent / "references" / "ber_v1.json"
)


@torch.no_grad()
def capture_ber():
    """Evaluate BER over fixed configurations and frame counts."""

    results = []

    for waveform, channel, csi in product(
        WAVEFORMS, CHANNELS, CSI_MODES
    ):
        model = create_model(waveform, channel, csi)

        for ebno in EBNO_VALUES:

            # Reset the random sequence for each benchmark point.
            sionna_config.seed = SEED

            bit_errors = 0
            total_bits = 0

            for _ in range(NUM_FRAMES):
                b, b_hat = model(
                    batch_size=BATCH_SIZE,
                    ebno_db=float(ebno),
                )

                b = b.detach().cpu().numpy()
                b_hat = b_hat.detach().cpu().numpy()

                bit_errors += np.count_nonzero(b != b_hat)
                total_bits += b.size

            ber = bit_errors / total_bits

            results.append({
                "waveform": waveform,
                "channel": channel,
                "csi": csi,
                "ebno_db": ebno,
                "bit_errors": int(bit_errors),
                "total_bits": int(total_bits),
                "ber": float(ber),
            })

            print(
                f"{waveform.upper():4s} | "
                f"{channel:18s} | "
                f"{csi:9s} CSI | "
                f"Eb/N0={ebno:2d} dB | "
                f"BER={ber:.4e}"
            )

    return results


if __name__ == "__main__":

    # Protect the original pre-migration reference.
    if REFERENCE_PATH.exists():
        raise FileExistsError(
            f"Reference already exists: {REFERENCE_PATH}"
        )

    results = capture_ber()

    reference = {
        "seed": SEED,
        "num_frames": NUM_FRAMES,
        "batch_size": BATCH_SIZE,
        "results": results,
    }

    REFERENCE_PATH.parent.mkdir(
        parents=True, exist_ok=True
    )

    with REFERENCE_PATH.open("x") as file:
        json.dump(reference, file, indent=4)

    print(f"\nBaseline saved to {REFERENCE_PATH}")