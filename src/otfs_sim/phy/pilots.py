"""Embedded OTFS pilot patterns compatible with Sionna ResourceGrid.

Tensor convention:
    Doppler axis: OFDM symbols
    Delay axis:   Subcarriers

The current implementation reserves the full Doppler axis
within a delay interval surrounding the center pilot.
"""

import numpy as np
import torch

from sionna.phy.ofdm import ResourceGrid, PilotPattern


class EmbeddedOTFSPilotPattern(PilotPattern):
    """Construct an embedded pilot with zero-valued guard symbols.

    Mask dimensions:
        [num_tx, num_streams_per_tx, N, M]

    Pilot dimensions:
        [num_tx, num_streams_per_tx, num_reserved_elements]

    Only the center pilot is nonzero. The remaining reserved
    resource elements form the guard region.
    """

    def __init__(
        self,
        num_ofdm_symbols,
        fft_size,
        subcarrier_spacing,
        num_tx,
        num_streams_per_tx,
        lmax,
        kmax,
        pilot_symbol=1.0 + 0.0j,
        normalize=False,
        precision=None,
    ):
        rg_tmp = ResourceGrid(
            num_ofdm_symbols=num_ofdm_symbols,
            fft_size=fft_size,
            subcarrier_spacing=subcarrier_spacing,
            num_tx=num_tx,
            num_streams_per_tx=num_streams_per_tx,
            pilot_pattern="empty",
        )

        # Place the pilot at the center of the DD grid.
        self.pilot_delay_idx = (
            rg_tmp.num_effective_subcarriers // 2
        )
        self.pilot_doppler_idx = rg_tmp.num_ofdm_symbols // 2

        self.lmax = lmax
        self.kmax = kmax
        self.pilot_symbol_value = pilot_symbol

        # Preserve the existing full-Doppler guard.
        # kmax is currently not used to restrict this interval.
        self.guard_doppler_left = 0
        self.guard_doppler_right = rg_tmp.num_ofdm_symbols - 1

        self.guard_delay_left = self.pilot_delay_idx - lmax
        self.guard_delay_right = self.pilot_delay_idx + lmax

        assert self.guard_doppler_left >= 0
        assert self.guard_doppler_right < rg_tmp.num_ofdm_symbols

        assert self.guard_delay_left >= 0
        assert (
            self.guard_delay_right
            < rg_tmp.num_effective_subcarriers
        )

        pilot_mask = np.zeros(
            (
                rg_tmp.num_tx,
                rg_tmp.num_streams_per_tx,
                rg_tmp.num_ofdm_symbols,
                rg_tmp.num_effective_subcarriers,
            ),
            dtype=bool,
        )

        # Reserve the rectangular pilot and guard region.
        pilot_mask[
            :,
            :,
            self.guard_doppler_left:self.guard_doppler_right + 1,
            self.guard_delay_left:self.guard_delay_right + 1,
        ] = True

        num_reserved = int(np.sum(pilot_mask[0, 0]))

        pilots = np.zeros(
            (
                rg_tmp.num_tx,
                rg_tmp.num_streams_per_tx,
                num_reserved,
            ),
            dtype=np.complex64,
        )

        # Locate the center pilot within the flattened guard region.
        guard_width = (
            self.guard_delay_right - self.guard_delay_left + 1
        )

        self.pilot_linear_idx = (
            (self.pilot_doppler_idx - self.guard_doppler_left)
            * guard_width
            + self.pilot_delay_idx
            - self.guard_delay_left
        )

        pilots[:, :, self.pilot_linear_idx] = pilot_symbol

        super().__init__(
            mask=torch.as_tensor(pilot_mask, dtype=torch.bool),
            pilots=torch.as_tensor(pilots, dtype=torch.complex64),
            normalize=normalize,
            precision=precision,
        )

    @property
    def pilot_info(self):
        """Return pilot and guard metadata for channel estimation."""

        return {
            "pilot_delay_idx": self.pilot_delay_idx,
            "pilot_doppler_idx": self.pilot_doppler_idx,
            "guard_delay_left": self.guard_delay_left,
            "guard_delay_right": self.guard_delay_right,
            "guard_doppler_left": self.guard_doppler_left,
            "guard_doppler_right": self.guard_doppler_right,
            "pilot_symbol": self.pilot_symbol_value,
            "pilot_linear_idx": self.pilot_linear_idx,
            "lmax": self.lmax,
            "kmax": self.kmax,
        }