"""
OTFS delay-Doppler and time-frequency transformations.

Tensor convention:
    [..., N, M]

    N: Doppler bins / OFDM symbols
    M: Delay bins / subcarriers

All transformations use unitary FFT normalization.
"""

from sionna.phy import Block
from sionna.phy.signal import fft, ifft


class OTFSModulator(Block):
    """Convert delay-Doppler symbols to time-frequency symbols."""

    def __init__(self):
        super().__init__()

    def call(self, x_dd):
        # ISFFT: FFT along delay, IFFT along Doppler.
        x_tf = fft(x_dd, axis=-1)
        x_tf = ifft(x_tf, axis=-2)

        return x_tf


class OTFSDemodulator(Block):
    """Convert time-frequency symbols to delay-Doppler symbols."""

    def __init__(self):
        super().__init__()

    def call(self, x_tf):
        # SFFT: FFT along Doppler, IFFT along delay.
        x_dd = fft(x_tf, axis=-2)
        x_dd = ifft(x_dd, axis=-1)

        return x_dd