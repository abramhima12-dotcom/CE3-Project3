"""
dco_ofdm.py -- DCO-OFDM for an intensity-modulated / direct-detection (IM/DD)
optical link, i.e. Li-Fi over a white LED.

The QAM mapper and the orthonormal FFT convention are adapted from the team's
verified CE3 Project 2 library (ofdm_lib.py), so a per-subcarrier SNR here
means the same thing as in that project.  What is new for the optical link:

  * Hermitian symmetry, so that the IFFT output is REAL.  A light intensity
    cannot be complex and cannot be negative, so we only transmit one side of
    the spectrum and mirror it.
  * A DC bias added before the LED, and clipping at zero (and optionally at
    the LED's maximum drive level).  Together these turn the bipolar OFDM
    waveform into a non-negative light intensity -- and the clipping is the
    price paid for it.

Signal model (one OFDM symbol, N = nfft samples)
------------------------------------------------
    X[k]   QAM symbols on k = 1..n_data,  X[N-k] = conj(X[k]),  X[0] = X[N/2] = 0
    x[n]   = IFFT(X) * sqrt(N)          real, zero mean, power P_s
    s[n]   = clip( B + x[n], 0, A_max ) non-negative light intensity, B = mu*sigma_x
    y[n]   = optical channel + noise
    r[n]   = y[n] - mean(y)             DC removal (the bias carries no data)
    Z[k]   = FFT(r)/sqrt(N) / H[k]      one-tap zero-forcing equaliser

Because the transform is orthonormal, a per-sample noise variance sigma_n^2
stays sigma_n^2 per subcarrier, and the power of one data subcarrier is
P_k = P_s * nfft / n_used.  So

    SNR_sub = P_k / sigma_n^2 ,     Eb/N0 = SNR_sub / log2(M)
"""

import math
import numpy as np
from scipy.special import erfc


# ----------------------------------------------------------------- QAM ------
def _pam_table(h):
    """Gray-mapped PAM. Returns (table, levels): table[bit value] -> level.

    Levels are spaced by 1 and centred on zero.  Adjacent levels differ in one
    bit, which is what makes the BER results comparable with the closed-form
    Gray-coded theory.
    """
    n = 2 ** h
    levels = np.arange(n) - (n - 1) / 2.0
    gray = np.arange(n) ^ (np.arange(n) >> 1)
    table = np.zeros(n)
    table[gray] = levels
    return table, levels


def qam_mod(bits, M):
    """Bits -> unit average power Gray QAM symbols."""
    k = int(round(math.log2(M)))
    h = k // 2
    b = np.asarray(bits, dtype=np.int64).reshape(-1, k)
    table, levels = _pam_table(h)
    w = 2 ** np.arange(h - 1, -1, -1)
    sym = table[b[:, :h] @ w] + 1j * table[b[:, h:] @ w]
    return sym / math.sqrt(2.0 * np.mean(levels ** 2))


def qam_demod(sym, M):
    """Unit average power QAM symbols -> hard-decision bits."""
    k = int(round(math.log2(M)))
    h = k // 2
    n = 2 ** h
    table, levels = _pam_table(h)
    bit_of_level = np.zeros(n, dtype=np.int64)          # level index -> bit value
    for b in range(n):
        bit_of_level[int(round(table[b] - levels[0]))] = b
    s = np.asarray(sym) * math.sqrt(2.0 * np.mean(levels ** 2))

    def bits_of(x):
        j = np.clip(np.round(x - levels[0]), 0, n - 1).astype(np.int64)
        g = bit_of_level[j]
        return (g[:, None] >> np.arange(h - 1, -1, -1)) & 1

    return np.concatenate([bits_of(s.real), bits_of(s.imag)], axis=1).reshape(-1)


# ------------------------------------------------------- DCO-OFDM modem -----
class DCOOFDM:
    """DCO-OFDM modulator / demodulator for one IM/DD optical front end."""

    def __init__(self, nfft=256, n_used=96, cp=16):
        assert n_used % 2 == 0 and n_used < nfft - 2
        self.nfft = nfft
        self.n_used = n_used
        self.n_data = n_used // 2          # complex QAM symbols per OFDM symbol
        self.cp = cp
        self.pos = np.arange(1, self.n_data + 1)
        self.neg = nfft - self.pos
        self.k_bins = np.arange(nfft)

    # -- transmitter --------------------------------------------------------
    def modulate(self, sym):
        """(nsym, n_data) complex QAM symbols -> (nsym, nfft) real samples."""
        nsym = sym.shape[0]
        X = np.zeros((nsym, self.nfft), dtype=complex)
        X[:, self.pos] = sym
        X[:, self.neg] = np.conj(sym)
        x = np.fft.ifft(X, axis=1) * math.sqrt(self.nfft)
        return np.real(x)

    def frame(self, x):
        """Add the cyclic prefix (so the channel is a circular convolution)."""
        if self.cp == 0:
            return x
        return np.concatenate([x[:, -self.cp:], x], axis=1)

    def drive(self, x, mu, sigma_x=None, clip_top=None):
        """Bias by B = mu*sigma_x and clip: the LED can only emit [0, A_max].

        Returns (x_opt, info).  x_opt is the emitted optical power waveform.
        """
        if sigma_x is None:
            sigma_x = float(np.std(x))
        x_ac_in = x * (sigma_x / float(np.std(x)))     # scale the swing to sigma_x
        B = mu * sigma_x
        raw = B + x_ac_in
        n_low = int(np.count_nonzero(raw < 0.0))
        n_high = 0
        x_opt = np.maximum(raw, 0.0)
        if clip_top is not None:
            n_high = int(np.count_nonzero(raw > clip_top))
            x_opt = np.minimum(x_opt, clip_top)
        info = dict(bias=B, sigma_x=sigma_x, mean=float(x_opt.mean()),
                    clip_low_pct=100.0 * n_low / x_opt.size,
                    clip_high_pct=100.0 * n_high / x_opt.size)
        return x_opt, info

    # -- receiver -----------------------------------------------------------
    def receive(self, y, H=None, remove_dc=True):
        """Received optical waveform -> equalised data symbols (nsym, n_data)."""
        if self.cp:
            y = y[:, self.cp:]
        if remove_dc:
            y = y - y.mean(axis=1, keepdims=True)
        Y = np.fft.fft(y, axis=1) / math.sqrt(self.nfft)
        Z = Y[:, self.pos]
        if H is not None:
            Z = Z / H[self.pos][None, :]
        return Z


# ------------------------------------------------------- channel model ------
def channel_response(paths, nfft):
    """Complex baseband response H[k] of a set of optical paths.

    paths: list of (relative optical gain, excess delay in samples).  Delays
    may be fractional -- the phase ramp is exact, and the model assumes the
    excess delay is far shorter than the cyclic prefix, so there is no ISI and
    each subcarrier sees a pure complex gain.

    The optical channel is a real filter, so its response is built on the
    positive frequencies only and mirrored (conjugate symmetry).  A delay of
    a fraction of a sample therefore stays a real, physical delay.
    """
    kh = np.arange(nfft // 2 + 1)
    Hh = np.zeros(kh.size, dtype=complex)
    for g, d in paths:
        Hh += g * np.exp(-2j * np.pi * kh * d / nfft)
    Hh[-1] = Hh[-1].real                       # the Nyquist bin of a real filter
    return np.concatenate([Hh, np.conj(Hh[-2:0:-1])])


def apply_channel(x, H):
    """Real time-domain signal through a real filter with response H[k]."""
    X = np.fft.fft(x, axis=1) / math.sqrt(x.shape[1])
    return np.real(np.fft.ifft(X * H[None, :], axis=1) * math.sqrt(x.shape[1]))


# ---------------------------------------------------------------- theory ----
def qfunc(x):
    return 0.5 * erfc(np.asarray(x, dtype=float) / math.sqrt(2.0))


def ber_theory(ebn0_db, M):
    """Closed-form BER of Gray-coded M-QAM over AWGN (Eb/N0 per information bit)."""
    k = int(round(math.log2(M)))
    g = 10.0 ** (np.asarray(ebn0_db, dtype=float) / 10.0)
    if M == 4:
        return qfunc(np.sqrt(2.0 * g))
    return (4.0 / k) * (1.0 - 1.0 / math.sqrt(M)) * qfunc(np.sqrt(3.0 * k * g / (M - 1.0)))


def papr_db(x):
    """PAPR per OFDM symbol in dB, for a real signal with n_used active bins."""
    p = np.mean(x ** 2, axis=1)
    return 10.0 * np.log10(np.max(x ** 2, axis=1) / p)


# ----------------------------------------------------------- simulation -----
def simulate_ber(M=4, mu=3.0, sigma_n2=None, ebn0_db=None, paths=None,
                 nfft=256, n_used=96, cp=16, sigma_x=None, rng=None,
                 chunk=1000, max_ofdm=40000, target_errors=200,
                 clip_top=None, return_eq=False):
    """Monte-Carlo BER of the full DCO-OFDM chain.

    Two ways to set the noise:
      sigma_n2  noise variance per time sample, in the same units as the
                received optical power (photocurrent variance / R^2).  The
                LOS gain is already inside that power, so this is the
                physical-noise route used by the bias and distance sweeps.
      ebn0_db   electrical Eb/N0 per information bit, referenced to the
                UNCLIPPED signal.  The noise is then computed from the signal
                power, so clipping shows up as a degradation on top of it.
                This is the route used for the BER-vs-Eb/N0 curves.

    sigma_x=None means "let the bias decide": the waveform keeps its natural
    unit-symbol power, mu is the bias ratio in amplitude units and B = mu*sigma_x.
    Passing sigma_x is what the fixed-optical-power experiment does, where the
    bias is fixed by the lamp and the AC swing has to fit under it.

    Clipping gain: clipping shrinks the constellation by a factor alpha < 1.
    A receiver with pilots would estimate that gain, so the equaliser here
    divides by alpha as well as by H, and alpha is reported.
    """
    modem = DCOOFDM(nfft=nfft, n_used=n_used, cp=cp)
    if rng is None:
        rng = np.random.default_rng(0)
    if paths is None:
        paths = [(1.0, 0.0)]
    H = channel_response(paths, nfft)
    # zero-forcing noise enhancement: the diffuse paths also change the
    # received power (|H| > 1 when they add in phase), so the SNR the slicer
    # sees is p_k / (sigma_n2/alpha^2 * mean(1/|H_k|^2)).
    h2_inv = float(np.mean(1.0 / np.abs(H[modem.pos]) ** 2))
    coh_db = 10 * math.log10(float(np.mean(np.abs(H[modem.pos]) ** 2)))
    k = int(round(math.log2(M)))
    if sigma_x is None:
        probe = modem.modulate(qam_mod(rng.integers(0, 2, 64 * modem.n_data * k), M)
                               .reshape(64, modem.n_data))
        sigma_x = float(np.std(probe))
    p_k_ideal = sigma_x ** 2 * nfft / n_used        # power of one data subcarrier
    if ebn0_db is not None:
        sigma_n2 = p_k_ideal / (10.0 ** (ebn0_db / 10.0) * k)
    if sigma_n2 is None:
        sigma_n2 = 0.0

    n_err = 0
    n_bits = 0
    n_sym = 0
    s_pk = s_dist = s_alpha = s_pavg = s_clip = 0.0
    eq_store = None

    while n_sym < max_ofdm:
        nsym = min(chunk, max_ofdm - n_sym)
        bits = rng.integers(0, 2, nsym * modem.n_data * k)
        sym = qam_mod(bits, M).reshape(nsym, modem.n_data)
        x = modem.modulate(sym)
        x_opt, info = modem.drive(x, mu, sigma_x=sigma_x, clip_top=clip_top)

        # --- in-band picture of what the clipping did -----------------------
        # ideal (unclipped) data bins at the same scale, and the emitted ones
        ref = x * (sigma_x / float(np.std(x)))
        X_ref = np.fft.fft(ref, axis=1)[:, modem.pos] / math.sqrt(nfft)
        x_ac = x_opt - x_opt.mean()
        Z_tx = np.fft.fft(x_ac, axis=1)[:, modem.pos] / math.sqrt(nfft)
        alpha = float(np.vdot(X_ref, Z_tx).real / np.vdot(X_ref, X_ref).real)
        dist = float(np.mean(np.abs(Z_tx / alpha - X_ref) ** 2))
        p_k = float(np.mean(np.abs(X_ref) ** 2))

        # --- channel, noise, receiver --------------------------------------
        y = apply_channel(x_ac, H)          # circular convolution: CP absorbs the delay
        y = modem.frame(y)
        if sigma_n2 > 0:
            y = y + math.sqrt(sigma_n2) * rng.standard_normal(y.shape)
        # AGC: the receiver knows the expected symbol amplitude, so the
        # equalised symbols are normalised back to unit power before the
        # slicer (the clipping gain alpha is part of the channel estimate).
        Z = modem.receive(y, H) / (alpha * math.sqrt(p_k_ideal))

        bhat = qam_demod(Z.reshape(-1), M)
        n_err += int(np.count_nonzero(bhat != bits))
        n_bits += int(bits.size)
        n_sym += nsym
        s_pk += p_k * nsym
        s_dist += dist * nsym
        s_alpha += alpha * nsym
        s_pavg += info["mean"] * nsym
        s_clip += (info["clip_low_pct"] + info["clip_high_pct"]) * nsym
        if return_eq and eq_store is None:
            eq_store = Z.reshape(-1)

        if n_err >= target_errors:
            break

    s_pk /= n_sym
    s_dist /= n_sym
    s_alpha /= n_sym
    noise_k = sigma_n2 / s_alpha ** 2 * h2_inv if sigma_n2 > 0 else 0.0
    out = dict(M=M, mu=mu, ber=n_err / max(n_bits, 1), n_err=n_err, n_bits=n_bits,
               n_ofdm=n_sym, p_k=s_pk, p_dist=s_dist, alpha=s_alpha,
               p_avg=s_pavg / n_sym, clip_pct=s_clip / n_sym,
               sdr_db=10 * math.log10(max(s_pk, 1e-300) / max(s_dist, 1e-300)),
               noise_k=noise_k, coh_db=coh_db, h2_inv=h2_inv)
    sinr = s_pk / (noise_k + s_dist)
    out["snr_sub_db"] = (10 * math.log10(s_pk / noise_k)) if noise_k > 0 else np.inf
    out["sinr_sub_db"] = 10 * math.log10(sinr)
    out["ebn0_db"] = out["sinr_sub_db"] - 10 * math.log10(k)
    out["ber_pred"] = float(ber_theory(out["ebn0_db"], M)) if sinr > 0 else 0.5
    if return_eq:
        out["eq_sym"] = eq_store
    return out


def sigma_x_for_mean(modem, mu, p_avg_target, rng=None, nsym=2000, M=4):
    """AC swing sigma_x that makes the emitted MEAN optical power equal
    p_avg_target at bias ratio mu.

    Fixed illumination, varying bias: this is the fair way to compare bias
    points, because a real lamp has a fixed average output.  The relation is
    linear in sigma_x -- mean(clip(mu*sigma + sigma*x, 0)) = sigma*c(mu) -- so
    one measurement of c(mu) is enough.
    """
    rng = rng or np.random.default_rng(12345)
    k = int(round(math.log2(M)))
    x = modem.modulate(qam_mod(rng.integers(0, 2, nsym * modem.n_data * k), M)
                       .reshape(nsym, modem.n_data))
    x = x / np.std(x)
    c = float(np.mean(np.maximum(mu + x, 0.0)))
    return p_avg_target / c
