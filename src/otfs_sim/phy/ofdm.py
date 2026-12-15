"""
Custom OFDM modulation and demodulation.

Provides unitary FFT-based modulation, cyclic prefix handling,
and serialization of consecutive OFDM symbols.

Tensor conventions:
    Frequency domain: [..., N, M]
    Time domain:      [..., N * (M + CP)]

    N: Number of OFDM symbols
    M: FFT size
    CP: Cyclic prefix length
"""

import torch

from sionna.phy import Block
from sionna.phy.signal import fft, ifft


class OFDMModulatorCustom(Block):
    """Convert frequency-domain symbols to a serialized OFDM signal."""

    def __init__(self, cyclic_prefix_length=0):
        super().__init__()

        self.cyclic_prefix_length = cyclic_prefix_length

    def call(self, x_freq):
        # Convert centered subcarrier ordering to FFT ordering.
        x_freq = torch.fft.ifftshift(x_freq, dim=-1)

        # Apply the unitary IFFT along the subcarrier axis.
        x_time = ifft(x_freq, axis=-1)

        # Prepend a copy of the final samples of each OFDM symbol.
        if self.cyclic_prefix_length > 0:
            cp = x_time[..., -self.cyclic_prefix_length:]
            x_time = torch.cat([cp, x_time], dim=-1)

        # Serialize symbols while preserving leading dimensions.
        return x_time.flatten(start_dim=-2)


class OFDMDemodulatorCustom(Block):
    """Recover frequency-domain symbols from a serialized OFDM signal."""

    def __init__(self, fft_size, cyclic_prefix_length=0):
        super().__init__()

        self.fft_size = fft_size
        self.cyclic_prefix_length = cyclic_prefix_length

    def call(self, y_time):
        symbol_length = (
            self.fft_size + self.cyclic_prefix_length
        )

        # Discard trailing samples that cannot form a complete symbol.
        num_complete_symbols = y_time.shape[-1] // symbol_length
        num_used_samples = num_complete_symbols * symbol_length

        y_time = y_time[..., :num_used_samples]

        # Separate OFDM symbols while preserving leading dimensions.
        y_time = y_time.reshape(
            *y_time.shape[:-1],
            num_complete_symbols,
            symbol_length,
        )

        # Remove the cyclic prefix from each symbol.
        if self.cyclic_prefix_length > 0:
            y_time = y_time[..., self.cyclic_prefix_length:]

        # Transform to frequency domain and restore centered ordering.
        y_freq = fft(y_time, axis=-1)
        y_freq = torch.fft.fftshift(y_freq, dim=-1)

        return y_freq