# OpenOTFS

**OpenOTFS** is an open-source framework for link-level simulation of
**Orthogonal Time Frequency Space (OTFS)** modulation, built on
[Sionna](https://nvlabs.github.io/sionna/) and PyTorch.

It provides reusable physical-layer components and end-to-end simulation
models for investigating transmission over doubly dispersive wireless
channels in terrestrial (TN) and non-terrestrial networks (NTN).
OFDM is included as a reference waveform for performance comparisons.

## Features

- OTFS and OFDM modulation and demodulation.
- Delay-Doppler, time-domain and time-frequency channel representations.
- Synthetic multipath channels and NTN channel models through
  [OpenNTN](https://github.com/ant-uni-bremen/OpenNTN).
- Embedded-pilot channel estimation.
- Block-wise time-domain LMMSE equalization.
- End-to-end simulations with perfect and estimated channel state information (CSI).
- BER, BLER and NMSE performance evaluation.
- Simulation configuration, execution and visualization utilities.

## Installation

Clone the repository:

```bash
git clone https://github.com/ant-uni-bremen/OpenOTFS.git
cd OpenOTFS
```

Create a Python environment and install OpenOTFS:

```bash
conda create -n openotfs python=3.11 pip
conda activate openotfs
pip install -e ".[notebooks]"
```

All required Python dependencies are installed automatically.

Alternatively, reproduce the tested development environment using
the provided `environment.yml`:

```bash
conda env create -f environment.yml -n openotfs
conda activate openotfs
pip install -e . --no-deps
```

**Tested setup:** Ubuntu, Python 3.11, PyTorch 2.15.0,
Sionna 2.2.1 and OpenNTN 2.2.0.

## Examples

The [`examples/`](examples/) directory contains Jupyter notebooks
demonstrating the signal processing and simulation capabilities
of OpenOTFS.

| Notebook | Description |
|---|---|
| [Channel representations](examples/channel_representations.ipynb) | Visualization of doubly dispersive channels in different signal-processing domains. |
| [OFDM channel diagonalization](examples/ofdm_grid_cp_channel_diagonalization.ipynb) | Effects of the cyclic prefix and channel time variation on the effective OFDM channel. |
| [OTFS end-to-end](examples/otfs_end_to_end.ipynb) | Complete OTFS transmission and reception chain. **Recommended starting point.** |
| [OTFS channel estimation and equalization](examples/otfs_channel_estimation_block_lmmse.ipynb) | Embedded-pilot channel estimation and block-wise LMMSE equalization. |

Launch the notebooks from the repository root:

```bash
jupyter lab
```

Alternatively, open the notebooks in VS Code and select the
`openotfs` Python environment as the notebook kernel.

## Framework Structure

The framework is organized into four main modules within
`src/otfs_sim/`:

| Module | Description |
|---|---|
| `phy` | Modulation, channel generation and application, pilot patterns, channel estimation and equalization. |
| `models` | End-to-end OTFS and OFDM simulation models. |
| `utils` | Simulation configuration, execution, analysis and results management. |
| `visualization` | Visualization of simulation results. |

The physical-layer components can be used independently or combined
within custom simulation chains.

## Compatibility and Scope

OpenOTFS is based on the Sionna 2.x / PyTorch software stack.
The current implementation focuses on SISO transmission.

## Testing

```bash
pip install -e ".[dev]"
python -m pytest
```

## Citation

If you use OpenOTFS in academic work, please cite the relevant
publication when available. Citation metadata will be added here.

## Acknowledgments

OpenOTFS builds on [Sionna](https://nvlabs.github.io/sionna/) for
physical-layer simulation and uses
[OpenNTN](https://github.com/ant-uni-bremen/OpenNTN) for NTN channel
modeling. Please also cite these projects where applicable.

## License

See [LICENSE](LICENSE) for licensing information.