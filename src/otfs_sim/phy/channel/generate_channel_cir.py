"""Channel CIR generators for OFDM and OTFS simulations.

Supported channel sources:
    - Deterministic delay-Doppler path models
    - OpenNTN TR 38.811 channel models
    - Integer-grid approximations of NTN channels

Output tensor conventions:
    a:   [batch, rx, rx_ant, tx, tx_ant, paths, time]
    tau: [batch, rx, tx, paths]
"""

import torch

from openntn import (
    Antenna,
    AntennaArray,
    DenseUrban,
    Urban,
    SubUrban,
)

from openntn.utils import (
    gen_single_sector_topology as gen_ntn_topology,
)

from otfs_sim.phy.channel.channel_utils import (
    dd_paths_to_cir,
    approximate_dd_paths_from_cir,
)


# ============================================================
# Deterministic delay-Doppler channel generator
# ============================================================

class DDPathCIRGenerator:
    """Generate CIR tensors from predefined or custom DD paths.

    Path parameters:
        g_i: Complex path gains.
        l_i: Delay taps in samples.
        k_i: Normalized Doppler taps.
    """

    def __init__(
        self,
        channel_case="single",
        g_i=None,
        l_i=None,
        k_i=None,
    ):
        self.channel_case = channel_case

        if g_i is None and l_i is None and k_i is None:
            self.g_i, self.l_i, self.k_i = self._make_paths(
                channel_case
            )

        elif (
            g_i is not None
            and l_i is not None
            and k_i is not None
        ):
            self.g_i = torch.as_tensor(
                g_i, dtype=torch.complex64
            )
            self.l_i = torch.as_tensor(
                l_i, dtype=torch.int32
            )
            self.k_i = torch.as_tensor(
                k_i, dtype=torch.float32
            )

        else:
            raise ValueError(
                "Either provide all of g_i, l_i, k_i "
                "or none of them."
            )

    def _make_paths(self, channel_case):
        """Return the predefined parameters for a channel case."""

        if channel_case == "single":

            # Identity channel for AWGN and receiver validation.
            g_i = [1.0 + 0.0j]
            l_i = [0]
            k_i = [0.0]

        elif channel_case in (
            "static_multipath",
            "two_path",
            "two_path_zero_doppler",
        ):

            # Frequency-selective but time-invariant channel.
            g_i = [1.0 + 0.0j, 0.6 + 0.2j]
            l_i = [0, 3]
            k_i = [0.0, 0.0]

        elif channel_case in (
            "low_doppler",
            "two_path_mild_doppler",
        ):

            # Doubly selective channel with integer Doppler.
            g_i = [1.0 + 0.0j, 0.6 + 0.2j]
            l_i = [0, 3]
            k_i = [0.0, 2.0]

        elif channel_case in (
            "high_doppler",
            "two_path_strong_doppler",
        ):

            # Increased Doppler on the delayed path.
            g_i = [1.0 + 0.0j, 0.6 + 0.2j]
            l_i = [0, 3]
            k_i = [0.0, 5.0]

        elif channel_case == "fractional_doppler":

            # Off-grid Doppler for estimator evaluation.
            g_i = [1.0 + 0.0j, 0.6 + 0.2j]
            l_i = [0, 3]
            k_i = [0.0, 3.5]

        elif channel_case in ("ntn_like", "many_path"):

            # Synthetic NTN-like channel with clustered Dopplers.
            g_i = [
                1.0 + 0.0j,
                0.5 + 0.3j,
                0.3 + 0.1j,
                0.2 + 0.15j,
            ]
            l_i = [0, 1, 3, 5]
            k_i = [2.0, 2.0, 3.0, 2.0]

        else:
            raise ValueError(
                f"Unsupported channel_case='{channel_case}'. "
                "Supported cases: 'single', 'static_multipath', "
                "'low_doppler', 'high_doppler', "
                "'fractional_doppler', 'ntn_like'. "
                "Legacy aliases are also supported."
            )

        return (
            torch.tensor(g_i, dtype=torch.complex64),
            torch.tensor(l_i, dtype=torch.int32),
            torch.tensor(k_i, dtype=torch.float32),
        )

    def __call__(self, batch_size, num_time_steps, bandwidth):
        """Generate CIR snapshots from the configured paths."""

        return dd_paths_to_cir(
            num_time_steps=num_time_steps,
            bandwidth=bandwidth,
            g_i=self.g_i,
            l_i=self.l_i,
            k_i=self.k_i,
            batch_size=batch_size,
        )


# ============================================================
# OpenNTN channel generator
# ============================================================

class NTNHardcodedCIRGenerator:
    """Generate CIR tensors using OpenNTN TR 38.811 models.

    Configures a fixed NTN scenario and exposes the same
    generator interface as DDPathCIRGenerator.
    """

    def __init__(
        self,
        scenario="dur",
        carrier_frequency=19.0e9,
        direction="downlink",
        elevation_angle=80.0,
        satellite_height=2000000.0,
        num_ut=1,
        doppler_enabled=True,
    ):
        self.gen_ntn_topology = gen_ntn_topology

        self.scenario = scenario.lower()
        self.carrier_frequency = carrier_frequency
        self.direction = direction
        self.elevation_angle = elevation_angle
        self.satellite_height = satellite_height
        self.num_ut = num_ut
        self.doppler_enabled = doppler_enabled

        # User-terminal antenna.
        ut_array = Antenna(
            polarization="single",
            polarization_type="V",
            antenna_pattern="omni",
            carrier_frequency=self.carrier_frequency,
        )

        # Satellite antenna.
        bs_array = AntennaArray(
            num_rows=1,
            num_cols=1,
            polarization="single",
            polarization_type="V",
            antenna_pattern="omni",
            carrier_frequency=self.carrier_frequency,
        )

        if self.scenario == "dur":
            model_class = DenseUrban

        elif self.scenario == "urb":
            model_class = Urban

        elif self.scenario == "sur":
            model_class = SubUrban

        else:
            raise ValueError(
                f"Unsupported scenario '{scenario}'. "
                "Use 'dur', 'urb', or 'sur'."
            )

        self.channel_model = model_class(
            carrier_frequency=self.carrier_frequency,
            ut_array=ut_array,
            bs_array=bs_array,
            direction=self.direction,
            elevation_angle=self.elevation_angle,
            doppler_enabled=self.doppler_enabled,
        )

    def __call__(self, batch_size, num_time_steps, bandwidth):
        """Generate NTN channel coefficients and physical delays."""

        # Preserve the legacy behavior of generating one topology
        # and repeating its channel realization across the batch.
        topology = self.gen_ntn_topology(
            batch_size=1,
            num_ut=self.num_ut,
            scenario=self.scenario,
            bs_height=self.satellite_height,
            elevation_angle=self.elevation_angle,
        )

        self.channel_model.set_topology(*topology)

        a, tau = self.channel_model(
            num_time_samples=num_time_steps,
            sampling_frequency=bandwidth,
        )

        a = a.repeat(batch_size, 1, 1, 1, 1, 1, 1)
        tau = tau.repeat(batch_size, 1, 1, 1)

        return a, tau


# ============================================================
# Integer-grid NTN channel approximation
# ============================================================

class NTNIntegerDDCIRGenerator:
    """Approximate an NTN channel using integer DD-grid paths.

    Processing:
        1. Generate an NTN CIR.
        2. Approximate its delay-Doppler paths.
        3. Quantize delay and Doppler indices.
        4. Reconstruct the CIR.
    """

    def __init__(
        self,
        delay_rounding="round",
        doppler_rounding="round",
        **ntn_kwargs,
    ):
        self.ntn_generator = NTNHardcodedCIRGenerator(
            **ntn_kwargs
        )

        self.delay_rounding = delay_rounding
        self.doppler_rounding = doppler_rounding

    def _quantize(self, x, mode):
        """Quantize tensor values according to the selected mode."""

        if mode == "round":
            return torch.round(x)

        if mode == "ceil":
            return torch.ceil(x)

        if mode == "floor":
            return torch.floor(x)

        raise ValueError(
            f"Unsupported quantization mode='{mode}'. "
            "Use 'round', 'ceil', or 'floor'."
        )

    def __call__(self, batch_size, num_time_steps, bandwidth):
        """Generate an integer-grid approximation of an NTN CIR."""

        a_ntn, tau_ntn = self.ntn_generator(
            batch_size=batch_size,
            num_time_steps=num_time_steps,
            bandwidth=bandwidth,
        )

        # Extract approximate paths from the first SISO link.
        g_i, l_i, k_i = approximate_dd_paths_from_cir(
            a=a_ntn,
            tau=tau_ntn,
            bandwidth=bandwidth,
            frame_num_time_samples=num_time_steps,
        )

        # Preserve the current delay and Doppler quantization.
        l_i = self._quantize(
            l_i.to(torch.float32),
            self.delay_rounding,
        ).to(torch.int32)

        k_i = self._quantize(
            k_i,
            self.doppler_rounding,
        ).to(torch.float32)

        return dd_paths_to_cir(
            num_time_steps=num_time_steps,
            bandwidth=bandwidth,
            g_i=g_i,
            l_i=l_i,
            k_i=k_i,
            batch_size=batch_size,
        )