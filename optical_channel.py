"""
optical_channel.py -- the optical (IM/DD) channel of a Li-Fi link.

Three things a radio OFDM link does not have to worry about, all modelled here:

1. Lambertian path loss.  An LED is not isotropic: it radiates a power pattern
   proportional to cos^m(phi), with m set by the half-power semi-angle.  The
   photodiode (PD) collects power over its area A and only within its
   field of view (FOV).  The DC optical gain of the line-of-sight (LOS) path is

       H0 = (m+1)A / (2*pi*d^2) * cos^m(phi) * cos(psi)      [W/W]
       m  = -ln2 / ln(cos(phi_half))

   with phi the angle at the LED and psi the incidence angle at the PD.

2. Diffuse reflections.  Light that bounces off a wall arrives later and
   weaker.  Each reflector patch of area dA and reflectance rho contributes
   (Komine & Nakagawa, 2004)

       H_ref = (m+1) A rho dA / (2*pi^2 d1^2 d2^2) * cos^m(phi) cos(a) cos(b)

   and an excess delay tau = (d1 + d2 - d_los)/c.

3. Ambient-light shot noise and receiver thermal noise.  The DC photocurrent
   from sunlight / room lighting is usually far larger than the wanted signal,
   and its shot noise is the dominant noise term in a room:

       sigma_i^2 = [ 2 q R (P_rx + P_amb) + 4 k T / R_L ] * B_elec

   with B_elec = fs/2 the one-sided electrical bandwidth of a real signal
   sampled at fs.

The channel is normalised for the simulation as follows.  The simulator works
in received optical power (watts at the photodiode), so the LOS gain is already
inside P_rx = P_tx * H0 and the photocurrent noise is referred back to optical
power by dividing by R^2:

    sigma_n2 (optical units) = sigma_i^2 / R^2 .

The diffuse paths then enter as gains relative to the LOS gain.  The distance
sweep moves through the link budget below, so the BER curves depend only on
the SNR, as they should.
"""

import math
import numpy as np

# --- physical constants -----------------------------------------------------
Q_E = 1.602176634e-19          # C
K_B = 1.380649e-23             # J/K
C_LIGHT = 2.99792458e8         # m/s


def lambertian_order(phi_half_deg):
    """Lambertian order m from the LED half-power semi-angle."""
    return -math.log(2.0) / math.log(math.cos(math.radians(phi_half_deg)))


def los_gain(d, phi_deg, psi_deg, A=1e-4, m=1.0, fov_deg=60.0):
    """DC optical gain of the LOS path, W/W (0 outside the field of view)."""
    if psi_deg > fov_deg or psi_deg >= 90.0:
        return 0.0
    return ((m + 1.0) * A / (2.0 * math.pi * d ** 2)
            * math.cos(math.radians(phi_deg)) ** m
            * math.cos(math.radians(psi_deg)))


def reflection_gain(d1, d2, phi_deg, alpha_deg, beta_deg, dA, rho,
                    A=1e-4, m=1.0):
    """DC optical gain of a single diffuse reflection off a Lambertian patch."""
    return ((m + 1.0) * A * rho * dA / (2.0 * math.pi ** 2 * d1 ** 2 * d2 ** 2)
            * math.cos(math.radians(phi_deg)) ** m
            * math.cos(math.radians(alpha_deg))
            * math.cos(math.radians(beta_deg)))


class Room:
    """A small office: LED in the ceiling pointing down, PD on a desk pointing up.

    Reflectors are two wall patches, so the diffuse channel is one or two extra
    paths with their own gain and delay.
    """

    def __init__(self, h_led=2.5, h_pd=0.8, A_pd=1e-4, phi_half_deg=60.0,
                 fov_deg=60.0, rho_wall=0.8):
        self.h_led = h_led
        self.h_pd = h_pd
        self.A = A_pd
        self.m = lambertian_order(phi_half_deg)
        self.fov = fov_deg
        self.led = np.array([0.0, 0.0, h_led])
        # (centre, outward normal into the room, area, reflectance)
        self.patches = [
            (np.array([0.5, 2.5, 1.4]), np.array([0.0, -1.0, 0.0]), 1.5, rho_wall),
            (np.array([2.5, -0.5, 1.4]), np.array([-1.0, 0.0, 0.0]), 0.75, 0.5),
        ]

    # -- geometry -----------------------------------------------------------
    def pd_position(self, x_offset):
        return np.array([x_offset, 0.0, self.h_pd])

    def angles(self, x_offset):
        """LOS distance and the (phi, psi) pair for a PD at horizontal offset x."""
        d = math.hypot(x_offset, self.h_led - self.h_pd)
        ang = math.degrees(math.atan2(abs(x_offset), self.h_led - self.h_pd))
        return d, ang, ang          # LED points down, PD points up: phi = psi

    def los(self, x_offset):
        d, phi, psi = self.angles(x_offset)
        return los_gain(d, phi, psi, self.A, self.m, self.fov), d

    def diffuse(self, x_offset):
        """List of (gain, excess delay in seconds) for the reflector patches."""
        pd = self.pd_position(x_offset)
        out = []
        for centre, normal, area, rho in self.patches:
            v1 = centre - self.led
            d1 = np.linalg.norm(v1)
            u1 = v1 / d1
            # angle at the LED w.r.t. its downward normal (0,0,-1)
            cos_phi = max(0.0, -u1[2])
            cos_alpha = abs(float(np.dot(u1, normal)))
            v2 = pd - centre
            d2 = np.linalg.norm(v2)
            u2 = v2 / d2
            cos_beta = abs(float(np.dot(-u2, normal)))
            if cos_alpha <= 0 or cos_beta <= 0:
                continue
            g = reflection_gain(d1, d2, math.degrees(math.acos(min(1, cos_phi))),
                                math.degrees(math.acos(min(1, cos_alpha))),
                                math.degrees(math.acos(min(1, cos_beta))),
                                area, rho, self.A, self.m)
            tau = (d1 + d2 - math.hypot(x_offset, self.h_led - self.h_pd)) / C_LIGHT
            out.append((g, tau))
        return out

    # -- full channel -------------------------------------------------------
    def paths(self, x_offset, n_refl=2, fs=20e6, blocked=False):
        """Path list for the simulator plus the reference gain they are relative to.

        Returns (paths, h_ref, d) where paths = [(gain, delay in samples), ...]
        with the strongest path carrying gain 1, and h_ref its DC optical gain
        in W/W.  The absolute gain enters the noise variance as
        sigma_n2 = (noise variance in A^2) / (R * h_ref)^2.

        blocked=True removes the LOS path (a person in the way), so the link
        runs on reflected light only.
        """
        h_los, d = self.los(x_offset)
        diff = self.diffuse(x_offset)[:n_refl]
        if blocked or h_los == 0.0:
            if not diff:
                return [(1.0, 0.0)], 0.0, d
            h_ref = max(g for g, _ in diff)
            return [(g / h_ref, tau * fs) for g, tau in diff], h_ref, d
        return ([(1.0, 0.0)] + [(g / h_los, tau * fs) for g, tau in diff],
                h_los, d)


# --- noise and link budget --------------------------------------------------
def noise_variance(P_rx, P_amb=200e-6, R=0.5, R_L=10e3, T=300.0, fs=20e6):
    """Electrical noise variance per time sample (A^2).

    Shot noise from the total (signal + ambient) DC photocurrent plus the
    thermal noise of the transimpedance amplifier, integrated over the
    one-sided electrical bandwidth fs/2 of a real signal sampled at fs.
    """
    i2_shot = 2.0 * Q_E * R * (P_rx + P_amb) * (fs / 2.0)
    i2_therm = 4.0 * K_B * T / R_L * (fs / 2.0)
    return i2_shot + i2_therm, dict(shot=i2_shot, thermal=i2_therm,
                                    i_rms=math.sqrt(i2_shot + i2_therm))


def sigma_n2_optical(P_rx, R=0.5, P_amb=200e-6, fs=20e6, R_L=10e3, T=300.0):
    """Noise variance per time sample in received-optical-power units (W^2)."""
    var_i, parts = noise_variance(P_rx, P_amb=P_amb, R=R, R_L=R_L, T=T, fs=fs)
    return var_i / R ** 2, parts


def link_budget(P_tx, x_offset, room=None, R=0.5, P_amb=200e-6, fs=20e6,
                n_used=96, nfft=256, mu=3.0, M=4):
    """Received optical power and the Eb/N0 the link would deliver.

    The AC signal power is the useful part of the emitted waveform at bias
    ratio mu: for a Gaussian OFDM signal with mean P_rx, the AC electrical
    power is (P_rx/mu)^2 (large-mu approximation), so
        SNR_sub = (P_rx/mu)^2 * R^2 * (nfft/n_used) / sigma_i^2
    and Eb/N0 = SNR_sub / log2(M).
    """
    room = room or Room()
    h0, d = room.los(x_offset)
    P_rx = P_tx * h0
    var_i, _ = noise_variance(P_rx, P_amb=P_amb, R=R, fs=fs)
    p_ac = (P_rx / mu) ** 2
    snr_sub = p_ac * R ** 2 * (nfft / n_used) / var_i
    k = int(round(math.log2(M)))
    return dict(d=d, h0=h0, P_rx=P_rx, var_i=var_i, snr_sub=snr_sub,
                ebn0_db=10 * math.log10(snr_sub / k) if snr_sub > 0 else -np.inf)
