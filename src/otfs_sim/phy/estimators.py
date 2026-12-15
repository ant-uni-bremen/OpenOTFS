"""Embedded-pilot OTFS channel estimation.

Detects paths in the received delay-Doppler grid and
reconstructs their complex gains, delays and Doppler indices.

Supported detection modes:
    - threshold
    - peakfinder

Currently processes only the first batch and antenna link.
"""

import math

import numpy as np
import torch

from findpeaks import findpeaks
from sionna.phy import Block


class EmbeddedPilotChannelEstimator(Block):
    """Estimate DD channel paths using an embedded OTFS pilot."""

    def __init__(
        self,
        num_ofdm_symbols,
        fft_size,
        pilot_info,
        detection_mode="threshold",
        threshold_factor=1.732,
        fp_method="topology",
        fp_denoise=None,
        fp_window=None,
        fp_scale=False,
        fp_min_persistence=0.2,
    ):
        super().__init__()

        assert detection_mode in ("threshold", "peakfinder"), (
            "detection_mode must be 'threshold' or 'peakfinder'"
        )

        self.num_ofdm_symbols = num_ofdm_symbols
        self.fft_size = fft_size
        self.pilot_info = pilot_info
        self.detection_mode = detection_mode
        self.threshold_factor = threshold_factor
        self.fp_min_persistence = fp_min_persistence

        self.mp = pilot_info["pilot_delay_idx"]
        self.np_ = pilot_info["pilot_doppler_idx"]

        self.lmax = pilot_info["lmax"]
        self.kmax = pilot_info["kmax"]

        self.pilot_symbol = torch.tensor(
            pilot_info["pilot_symbol"],
            dtype=torch.complex64,
        )

        # Initialize the optional peak detector once.
        if detection_mode == "peakfinder":
            self._fp = findpeaks(
                method=fp_method,
                limit=None,
                scale=fp_scale,
                togray=False,
                denoise=fp_denoise,
                window=fp_window,
                verbose=0,
            )

    # ============================================================
    # Path reconstruction
    # ============================================================

    def _phase_correction(self, k, ell):
        """Calculate the existing DD-domain path phase correction."""

        N = self.num_ofdm_symbols
        M = self.fft_size

        # Equivalent to the legacy product of two phase rotations.
        phase = 2.0 * math.pi * (
            k * self.mp / (N * M)
            - self.np_ * ell / N
        )

        phase = torch.tensor(
            phase,
            dtype=torch.float32,
        )

        return torch.exp(1j * phase)

    def _estimate_from_peaks(self, y0, peak_indices):
        """Reconstruct channel parameters from detected pilot peaks."""

        N = self.num_ofdm_symbols
        M = self.fft_size

        h_dd_hat = torch.zeros(
            (N, M),
            dtype=y0.dtype,
            device=y0.device,
        )

        g_list, l_list, k_list = [], [], []

        pilot_symbol = self.pilot_symbol.to(y0.device)

        for doppler_idx, delay_idx in peak_indices:

            ell = delay_idx - self.mp
            k = doppler_idx - self.np_

            # Reject peaks outside the valid estimation region.
            if not (0 <= ell <= self.lmax):
                continue

            if not (
                0 <= doppler_idx < N
                and 0 <= delay_idx < M
            ):
                continue

            y_sample = y0[doppler_idx, delay_idx]

            correction = self._phase_correction(
                k, ell
            ).to(y0.device)

            # Remove the transmitted pilot and path-dependent phase.
            g_hat = y_sample / (pilot_symbol * correction)

            g_list.append(g_hat)
            l_list.append(ell)
            k_list.append(k)

            h_dd_hat[doppler_idx, delay_idx] = g_hat

        return g_list, l_list, k_list, h_dd_hat

    # ============================================================
    # Detection modes
    # ============================================================

    def _detect_threshold(self, y0, no):
        """Detect peaks whose magnitudes exceed the noise threshold."""

        sigma_w = torch.sqrt(
            torch.as_tensor(
                no,
                dtype=torch.float32,
                device=y0.device,
            )
        )

        threshold = self.threshold_factor * sigma_w

        N = self.num_ofdm_symbols
        M = self.fft_size

        peaks = []

        # Preserve the original delay-first detection order.
        for ell in range(self.lmax + 1):
            for doppler_idx in range(N):

                delay_idx = self.mp + ell

                if not (
                    0 <= delay_idx < M
                    and 0 <= doppler_idx < N
                ):
                    continue

                if torch.abs(y0[doppler_idx, delay_idx]) >= threshold:
                    peaks.append((doppler_idx, delay_idx))

        return peaks

    def _detect_peakfinder(self, y0, no):
        """Detect peaks using the external findpeaks package."""

        N = self.num_ofdm_symbols

        # findpeaks operates on CPU-based NumPy arrays.
        mag = np.abs(y0.detach().cpu().numpy())

        sigma_w = torch.sqrt(
            torch.as_tensor(no, dtype=torch.float32)
        ).item()

        threshold = self.threshold_factor * sigma_w

        # Restrict detection to the pilot observation region.
        d_lo = self.mp
        d_hi = self.mp + self.lmax + 1

        k_lo = 0
        k_hi = N

        crop = mag[k_lo:k_hi, d_lo:d_hi]

        results = self._fp.fit(crop)
        df = results["persistence"]

        # Remove detected peaks below the amplitude threshold.
        df = df[df.apply(
            lambda row: crop[
                int(row["y"]), int(row["x"])
            ] >= threshold,
            axis=1,
        )]

        # Filter using relative persistence within this frame.
        if self.fp_min_persistence is not None and len(df) > 0:
            df = df[
                df["score"] / df["score"].max()
                >= self.fp_min_persistence
            ]

        df = df.copy()
        df["score_norm"] = df["score"] / df["score"].max()

        print(
            df[["x", "y", "score", "score_norm"]]
            .sort_values("score_norm", ascending=False)
        )

        # Convert cropped coordinates back to full-grid coordinates.
        return [
            (int(row["y"]) + k_lo, int(row["x"]) + d_lo)
            for _, row in df.iterrows()
        ]

    # ============================================================
    # Main estimator
    # ============================================================

    def call(self, y_dd, no):
        """Estimate channel parameters from a received DD grid.

        Input:
            y_dd: [batch, rx, rx_ant, N, M]
            no: Scalar noise variance.

        Returns:
            g_hat, l_hat, k_hat, h_dd_hat
        """

        # Preserve single-link processing until batching is fixed.
        y0 = y_dd[0, 0, 0, :, :]

        if self.detection_mode == "threshold":
            peak_indices = self._detect_threshold(y0, no)
        else:
            peak_indices = self._detect_peakfinder(y0, no)

        g_list, l_list, k_list, h_dd_hat = (
            self._estimate_from_peaks(y0, peak_indices)
        )

        if len(g_list) == 0:

            # Preserve the existing unit-gain LOS fallback.
            g_hat = torch.tensor(
                [1.0 + 0.0j],
                dtype=torch.complex64,
                device=y0.device,
            )

            l_hat = torch.zeros(
                1, dtype=torch.int32, device=y0.device
            )

            k_hat = torch.zeros(
                1, dtype=torch.int32, device=y0.device
            )

            h_dd_hat[self.np_, self.mp] = 1.0 + 0.0j

        else:

            g_hat = torch.stack(g_list)

            l_hat = torch.tensor(
                l_list,
                dtype=torch.int32,
                device=y0.device,
            )

            k_hat = torch.tensor(
                k_list,
                dtype=torch.int32,
                device=y0.device,
            )

        return g_hat, l_hat, k_hat, h_dd_hat