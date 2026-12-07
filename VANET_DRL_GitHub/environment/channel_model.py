import math
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

class WirelessChannel:
    """
    Simulates V2I (Vehicle-to-Infrastructure/RSU) and V2V (Vehicle-to-Vehicle)
    wireless channel characteristics, including path loss, SNR, and transmission rate.
    """
    def __init__(self):
        self.carrier_freq = config.CARRIER_FREQ
        self.bw_v2i = config.BANDWIDTH_V2I
        self.bw_v2v = config.BANDWIDTH_V2V
        self.noise_power_v2i = config.NOISE_POWER_V2I
        self.noise_power_v2v = config.NOISE_POWER_V2V
        self.p_tx = config.TX_POWER_VEHICLE
        self.path_loss_exp = config.PATH_LOSS_EXPONENT
        self.ref_dist = config.REFERENCE_DISTANCE

        # Wavelength lambda = c / f
        c = 3e8
        wavelength = c / self.carrier_freq
        # Free-space path loss at reference distance d0 = 1m
        self.pl_d0 = (wavelength / (4 * math.pi * self.ref_dist)) ** 2

    def calculate_path_loss(self, distance):
        """Calculates channel power gain |h|^2 based on distance."""
        d = max(distance, self.ref_dist)
        # Power gain: g(d) = pl_d0 * (d0 / d)^alpha
        gain = self.pl_d0 * ((self.ref_dist / d) ** self.path_loss_exp)
        return gain

    def calculate_v2i_rate(self, veh_pos, rsu_pos=config.RSU_POSITION):
        """
        Calculates uplink transmission data rate (bits/sec) from vehicle to RSU.
        Returns: (rate, snr, distance, is_in_coverage)
        """
        dist = math.hypot(veh_pos[0] - rsu_pos[0], veh_pos[1] - rsu_pos[1])
        is_in_coverage = dist <= config.RSU_COVERAGE_RADIUS

        gain = self.calculate_path_loss(dist)
        rx_power = self.p_tx * gain
        snr = rx_power / self.noise_power_v2i

        # Shannon capacity: R = B * log2(1 + SNR)
        rate = self.bw_v2i * math.log2(1.0 + snr)
        return rate, snr, dist, is_in_coverage

    def calculate_v2v_rate(self, dist):
        """
        Calculates V2V transmission data rate (bits/sec) between two vehicles.
        Returns: (rate, snr, is_in_range)
        """
        is_in_range = dist <= config.V2V_COMM_RANGE
        gain = self.calculate_path_loss(dist)
        rx_power = self.p_tx * gain
        snr = rx_power / self.noise_power_v2v

        rate = self.bw_v2v * math.log2(1.0 + snr)
        return rate, snr, is_in_range

if __name__ == "__main__":
    channel = WirelessChannel()
    r, snr, d, cov = channel.calculate_v2i_rate((500, 50))
    print(f"At RSU (d={d:.1f}m): Rate={r/1e6:.2f} Mbps, SNR={10*math.log10(snr):.1f} dB, In Coverage={cov}")
    r2, snr2, d2, cov2 = channel.calculate_v2i_rate((200, 50))
    print(f"At 300m away (d={d2:.1f}m): Rate={r2/1e6:.2f} Mbps, SNR={10*math.log10(snr2):.1f} dB, In Coverage={cov2}")
