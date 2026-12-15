"""Utilities for channel representation conversions.

Supported representations:
    DD paths:    g_i, l_i, k_i
    Sionna CIR:  a, tau
    Sionna taps: h_time
    Delay-time:  gs[delay, time]

These functions are stateless and do not apply the channel
to transmitted signals.
"""

from __future__ import annotations

import math
import torch

from sionna.phy.channel import cir_to_time_channel


# ============================================================
# Basic sizing helpers
# ============================================================

def get_l_tot(l_min: int, l_max: int) -> int:
    """Return the number of discrete delay taps."""

    l_tot = int(l_max) - int(l_min) + 1

    if l_tot <= 0:
        raise ValueError(
            f"Invalid channel lags: l_min={l_min}, l_max={l_max}."
        )

    return l_tot


def get_required_num_cir_time_steps(
    num_time_samples: int,
    l_min: int,
    l_max: int,
) -> int:
    """Return the CIR duration required by ApplyTimeChannel.

    Linear convolution requires num_time_samples + l_tot - 1
    channel snapshots.
    """

    l_tot = get_l_tot(l_min, l_max)

    return int(num_time_samples) + l_tot - 1


# ============================================================
# DD paths -> textbook delay-time channel
# ============================================================

def dd_paths_to_gs(
    num_time_samples: int,
    g_i,
    l_i,
    k_i,
):
    """Construct the textbook discrete delay-time channel.

    Uses the convention:
        gs[l, q] = sum_i g_i * exp(j*2*pi*k_i*(q-l)/Q)

    where Q is num_time_samples.

    Returns:
        gs: [max(l_i)+1, num_time_samples]
    """

    g_i = torch.as_tensor(g_i, dtype=torch.complex64)
    device = g_i.device

    l_i = torch.as_tensor(
        l_i, dtype=torch.int32, device=device
    )
    k_i = torch.as_tensor(
        k_i, dtype=torch.float32, device=device
    )

    delay_spread = int(l_i.max().item())

    gs = torch.zeros(
        (delay_spread + 1, num_time_samples),
        dtype=torch.complex64,
        device=device,
    )

    q = torch.arange(
        num_time_samples,
        dtype=torch.float32,
        device=device,
    )

    # Accumulate contributions from paths sharing a delay tap.
    for path_index in range(g_i.shape[0]):
        ell = int(l_i[path_index].item())
        k = k_i[path_index]
        g = g_i[path_index]

        phase = (
            2.0 * math.pi * k * (q - ell)
            / num_time_samples
        )

        gs[ell, :] += g * torch.exp(1j * phase)

    return gs


# ============================================================
# DD paths -> Sionna CIR
# ============================================================

def dd_paths_to_cir(
    num_time_steps: int,
    bandwidth,
    g_i,
    l_i,
    k_i,
    batch_size: int,
    num_rx: int = 1,
    num_rx_ant: int = 1,
    num_tx: int = 1,
    num_tx_ant: int = 1,
):
    """Convert delay-Doppler paths into Sionna CIR tensors.

    Args:
        num_time_steps: Number of CIR snapshots.
        bandwidth: Sampling frequency in Hz.
        g_i: Complex path gains.
        l_i: Delay taps in samples.
        k_i: Normalized Doppler taps.

    Returns:
        a: [batch, rx, rx_ant, tx, tx_ant, paths, time]
        tau: [batch, rx, tx, paths], in seconds.
    """

    g_i = torch.as_tensor(g_i, dtype=torch.complex64)
    device = g_i.device

    l_i = torch.as_tensor(
        l_i, dtype=torch.float32, device=device
    )
    k_i = torch.as_tensor(
        k_i, dtype=torch.float32, device=device
    )

    num_paths = g_i.shape[0]

    q = torch.arange(
        num_time_steps,
        dtype=torch.float32,
        device=device,
    )

    # Preserve the legacy Doppler normalization length.
    # This will be reviewed during channel stabilization.
    phase = (
        2.0 * math.pi
        * k_i[:, None]
        * (q[None, :] - l_i[:, None])
        / num_time_steps
    )

    # [paths, time]
    a = g_i[:, None] * torch.exp(1j * phase)

    a = a.reshape(
        1, 1, 1, 1, 1, num_paths, num_time_steps
    )

    # Preserve legacy behavior: identical paths across links.
    a = a.repeat(
        batch_size,
        num_rx,
        num_rx_ant,
        num_tx,
        num_tx_ant,
        1,
        1,
    )

    # Convert sample delays into physical delays in seconds.
    tau = (l_i / bandwidth).reshape(1, 1, 1, num_paths)
    tau = tau.repeat(batch_size, num_rx, num_tx, 1)

    return a, tau


# ============================================================
# CIR / h_time / gs conversions
# ============================================================

def infer_l_max_from_tau(
    tau,
    bandwidth,
    l_min: int = 0,
    margin: int = 0,
) -> int:
    """Infer the largest discrete delay tap from physical delays."""

    delay_samples = tau * bandwidth

    l_max = int(torch.ceil(delay_samples.max()).item())
    l_max += int(margin)

    if l_max < l_min:
        raise ValueError(
            f"Invalid inferred l_max={l_max} for l_min={l_min}."
        )

    return l_max


def cir_to_h_time(
    a,
    tau,
    bandwidth,
    l_min: int = 0,
    l_max: int | None = None,
    l_margin: int = 0,
    normalize: bool = True,
):
    """Convert continuous CIR parameters into discrete channel taps.

    Returns:
        h_time: [batch, rx, rx_ant, tx, tx_ant, time, delay]
        l_min: Smallest discrete delay lag.
        l_max: Largest discrete delay lag.
    """

    if l_max is None:
        l_max = infer_l_max_from_tau(
            tau=tau,
            bandwidth=bandwidth,
            l_min=l_min,
            margin=l_margin,
        )

    # Sionna handles sinc-based delay discretization.
    h_time = cir_to_time_channel(
        bandwidth=bandwidth,
        a=a,
        tau=tau,
        l_min=l_min,
        l_max=l_max,
        normalize=normalize,
    )

    return h_time, l_min, l_max


def dd_paths_to_h_time(
    g_i,
    l_i,
    k_i,
    bandwidth,
    num_time_samples: int,
    batch_size: int,
    l_min: int = 0,
    l_max: int | None = None,
    l_margin: int = 0,
    normalize: bool = True,
    num_rx: int = 1,
    num_rx_ant: int = 1,
    num_tx: int = 1,
    num_tx_ant: int = 1,
):
    """Convert DD paths into discrete-time taps via the Sionna CIR.

    Returns:
        h_time, a, tau, l_min, l_max
    """

    if l_max is None:
        l_max = int(
            torch.as_tensor(l_i, dtype=torch.int32).max().item()
        )
        l_max += int(l_margin)

    num_time_steps = get_required_num_cir_time_steps(
        num_time_samples,
        l_min,
        l_max,
    )

    a, tau = dd_paths_to_cir(
        num_time_steps=num_time_steps,
        bandwidth=bandwidth,
        g_i=g_i,
        l_i=l_i,
        k_i=k_i,
        batch_size=batch_size,
        num_rx=num_rx,
        num_rx_ant=num_rx_ant,
        num_tx=num_tx,
        num_tx_ant=num_tx_ant,
    )

    h_time, l_min, l_max = cir_to_h_time(
        a=a,
        tau=tau,
        bandwidth=bandwidth,
        l_min=l_min,
        l_max=l_max,
        l_margin=l_margin,
        normalize=normalize,
    )

    return h_time, a, tau, l_min, l_max


def h_time_to_gs(
    h_time,
    num_time_samples: int,
    batch_index: int = 0,
    rx_index: int = 0,
    rx_ant_index: int = 0,
    tx_index: int = 0,
    tx_ant_index: int = 0,
):
    """Extract the delay-time channel for a single antenna link.

    Returns:
        gs: [delay, num_time_samples]

    Full batched and multi-antenna processing is deferred.
    """

    h_selected = h_time[
        batch_index,
        rx_index,
        rx_ant_index,
        tx_index,
        tx_ant_index,
        :num_time_samples,
        :,
    ]

    # Convert [time, delay] to [delay, time].
    return h_selected.transpose(0, 1)


def dd_paths_to_gs_via_h_time(
    g_i,
    l_i,
    k_i,
    bandwidth,
    num_time_samples: int,
    batch_size: int,
    l_min: int = 0,
    l_max: int | None = None,
    l_margin: int = 0,
    normalize: bool = True,
):
    """Construct gs via Sionna's sinc-based delay discretization."""

    h_time, _, _, _, _ = dd_paths_to_h_time(
        g_i=g_i,
        l_i=l_i,
        k_i=k_i,
        bandwidth=bandwidth,
        num_time_samples=num_time_samples,
        batch_size=batch_size,
        l_min=l_min,
        l_max=l_max,
        l_margin=l_margin,
        normalize=normalize,
    )

    return h_time_to_gs(
        h_time=h_time,
        num_time_samples=num_time_samples,
    )


def cir_to_gs(
    a,
    tau,
    bandwidth,
    num_time_samples: int,
    l_min: int = 0,
    l_max: int | None = None,
    l_margin: int = 0,
    normalize: bool = True,
):
    """Convert Sionna CIR parameters into a delay-time channel."""

    h_time, _, _ = cir_to_h_time(
        a=a,
        tau=tau,
        bandwidth=bandwidth,
        l_min=l_min,
        l_max=l_max,
        l_margin=l_margin,
        normalize=normalize,
    )

    return h_time_to_gs(
        h_time=h_time,
        num_time_samples=num_time_samples,
    )


# ============================================================
# Debugging approximations
# ============================================================

def approximate_dd_paths_from_cir(
    a,
    tau,
    bandwidth,
    frame_num_time_samples: int,
):
    """Approximate DD path parameters from Sionna CIR tensors.

    Assumes approximately linear phase evolution for each path.
    Currently operates on the first batch and antenna link.

    Returns:
        g_i: Approximate complex gains.
        l_i: Integer delay taps.
        k_i: Normalized Doppler taps.
    """

    a_path_time = a[0, 0, 0, 0, 0, :, :]
    tau_paths = tau[0, 0, 0, :]

    # Preserve the legacy gain convention.
    g_i = a_path_time[:, 0]

    delay_samples = tau_paths * bandwidth
    l_i = torch.round(delay_samples).to(torch.int32)

    # Estimate Doppler from the average phase increment
    # between consecutive channel snapshots.
    phase_ratio = (
        a_path_time[:, 1:]
        * torch.conj(a_path_time[:, :-1])
    )

    phase_increment = torch.angle(
        phase_ratio.mean(dim=-1)
    )

    k_i = (
        phase_increment
        * frame_num_time_samples
        / (2.0 * math.pi)
    )

    return g_i, l_i, k_i