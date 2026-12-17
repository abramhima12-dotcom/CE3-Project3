# Li-Fi with DCO-OFDM -- simulation code

Course project for **ECE402n Communications Engineering 3** (team presentation).
This folder simulates a visible-light communication (Li-Fi) link: a white LED
transmits OFDM data as light intensity, a photodiode receives it, and the code
measures the bit error rate, the peak-to-average power ratio, the coverage in a
room, and the effect of the DC bias that DCO-OFDM needs.

Everything is plain Python with three standard scientific packages. There are
no notebooks, no packages to install from this folder, no command-line
arguments, and no internet access needed.

---

## 1. What you need

* Python 3.8 or newer (any recent Python works).
* Three packages: `numpy`, `scipy`, `matplotlib`.

## 2. Install (Windows, one time)

Open **Command Prompt** (press the Windows key, type `cmd`, press Enter) and run:

```
python -m pip install numpy scipy matplotlib
```

If you get *"python is not recognized"*, use `py` instead of `python`:

```
py -m pip install numpy scipy matplotlib
```

## 3. Run

Put the four `.py` files in one folder, open Command Prompt **in that folder**
(type `cd` followed by the folder path, for example `cd C:\Users\you\Desktop\lifi_sim`),
and run:

```
python run_lifi_sim.py
```

(or `py run_lifi_sim.py`).

The script prints its progress and every result, and writes the figures into a
new folder called `figures` next to the scripts. It takes about **30 seconds**.
When it finishes you also get `results_summary.txt`, a text file with everything
that was printed, ready to paste into a report.

The files that matter:

| File | What it is |
|---|---|
| `run_lifi_sim.py` | the only file you run; makes all 7 figures |
| `dco_ofdm.py` | QAM mapping, DCO-OFDM transmitter and receiver, theory curves |
| `optical_channel.py` | Lambertian path loss, diffuse reflections, shot and thermal noise |
| `README.md` | this file |
| `figures/` | created when you run the code |
| `results_summary.txt` | created when you run the code |

---

## 4. What the code does

### The signal

DCO-OFDM makes an OFDM signal that a lamp can actually emit. A light intensity
cannot be negative and cannot be complex, so:

1. QAM symbols (4-QAM or 16-QAM) go on the positive subcarriers only, and the
   negative subcarriers are set to their complex conjugates. The inverse FFT is
   then **real**.
2. A DC bias `B = mu * sigma_x` is added, where `sigma_x` is the RMS of the
   signal and `mu` is the *bias ratio*.
3. Everything below zero is clipped, because the LED cannot emit negative light.
   If the LED also saturates, everything above `clip_top` is clipped as well.

Clipping is the price of DCO-OFDM: it distorts the signal. A large bias avoids
clipping but, for a fixed average optical power (a fixed brightness), it leaves
less power for the data.

### The optical channel

* Lambertian line-of-sight gain `H0 = (m+1)A/(2*pi*d^2) * cos^m(phi) * cos(psi)`,
  zero outside the receiver's field of view, with the Lambertian order
  `m = -ln2/ln(cos(phi_half))`.
* One or two diffuse paths off wall patches, each with its own optical gain and
  its own extra delay `tau = (d1+d2-d_LOS)/c`.
* Ambient-light shot noise `2 q R (P_rx + P_amb) B_elec` and receiver thermal
  noise `4 k T B_elec / R_L`, with `B_elec = fs/2`.

### The receiver

Photodiode, DC removal (the bias carries no information), FFT, one-tap
zero-forcing equaliser, QAM demodulation, bit error count. The equaliser also
absorbs the small gain shrinkage that clipping causes, as a receiver with
pilots would.

### Numbers used everywhere

| Quantity | Value |
|---|---|
| FFT size / active subcarriers | 256 / 96 (48 complex QAM symbols per OFDM symbol) |
| Cyclic prefix | 16 samples = 800 ns (absorbs 240 m of extra path) |
| Sample rate | 20 MHz, so 10 MHz of light bandwidth |
| Subcarrier spacing | 78.1 kHz |
| Photodiode area / responsivity | 1 cm^2 / 0.5 A/W |
| LED half-power angle | 60 degrees (m = 1) |
| Receiver field of view | 60 degrees |
| Ambient optical power at the PD | 200 uW (about 100 uA of DC photocurrent) |
| Transimpedance resistance / temperature | 10 kOhm / 300 K |
| Room | LED at 2.5 m on the ceiling, PD at 0.8 m on a desk |
| LED optical power (coverage figure) | 100 mW, and 1 W for comparison |

---

## 5. The figures

| Figure | What it shows |
|---|---|
| `fig1_ber_vs_bias.png` | BER against the DC bias ratio, at a fixed average optical power, for 4-QAM and 16-QAM at three received powers. The minimum is the best bias: below it clipping distorts the signal, above it the DC bias eats the optical power. |
| `fig2_ber_vs_ebn0.png` | BER against Eb/N0 for five bias ratios, with the closed-form AWGN theory. Low bias gives a BER floor that no amount of power can remove. |
| `fig3_papr_ccdf.png` | PAPR CCDF of the real DCO-OFDM waveform, with a Gaussian reference and the two bias levels marked. |
| `fig4_ber_vs_distance.png` | BER against position in the room for 100 mW and 1 W LEDs, plus the received optical power and the resulting Eb/N0. |
| `fig5_constellation.png` | 16-QAM constellation at 0 dB bias (clouds) against 6 dB bias (clean points). |
| `fig6_channel_model.png` | Lambertian path loss for three LED beam widths, and the channel frequency response with the diffuse paths. |
| `fig7_validation.png` | Simulated BER divided by the closed-form BER, with the bias so high that clipping never acts. Every point must be 1.0. |

---

## 6. Results to quote

Measured on the reference run (`results_summary.txt` holds all of them):

* **The chain is correct.** With the bias at 21.6 dB, where clipping never acts,
  the simulated 4-QAM and 16-QAM BER agrees with the closed-form AWGN theory to
  within about 5% from 0 to 12 dB Eb/N0 (fig7). The worst well-measured point is
  0.95 of theory, the best 1.04. Repeating one sweep with three different random
  seeds gives the same best bias and a BER that varies by 7%, which is the
  Monte-Carlo spread.
* **PAPR.** The PAPR of the real DCO-OFDM signal exceeds 10.8 dB with
  probability 0.1 and 12.1 dB with probability 0.01. It does not depend on the
  modulation order, only on the number of subcarriers.
* **The best bias is where clipping distortion equals the noise.** It moves with
  the link: about -0.5 dB bias ratio at 100 nW received power, 1.6 dB at 140 nW
  and 3.5 dB at 200 nW for 4-QAM, and 5.6 to 7.6 dB for 16-QAM at 280-560 nW.
  At a fixed average optical power, doubling the bias costs 6 dB of electrical
  SNR, which is why the optimum is not higher.
* **Too little bias is fatal.** At 0 dB bias 15.9% of samples are clipped, the
  in-band signal-to-distortion ratio falls to 13.8 dB, and the 16-QAM BER
  flattens at 1.8e-2 no matter how much optical power you add. At 6 dB bias the
  distortion is 25 dB down and the same floor drops to 2.3e-5; at 21.6 dB bias
  clipping never acts and the curves sit on the theory.
* **Coverage.** With a 100 mW LED, 4-QAM reaches BER 1e-3 at 2.3 m horizontal
  offset and 16-QAM at 1.5 m. The 60 degree field of view ends the line-of-sight
  path at 2.94 m; just outside it the BER jumps to 0.4, because reflected light
  alone is 25 to 40 dB too weak. A 1 W LED keeps 4-QAM below 1e-3 out to the
  edge of the field of view and still works in the shadowed region.
* **Diffuse light is a small effect in a normal room.** The two wall patches
  arrive 4 to 12 ns late (0.1 to 0.25 samples at 20 MHz), carry 12 to 26 dB less
  optical power than the line-of-sight path, add about 0.7 dB of received power
  when they add in phase, and ripple the channel by less than 0.1 dB. A one-tap
  equaliser is therefore enough, and the 800 ns cyclic prefix is about 100 times
  longer than the delay spread.

---

## 7. Assumptions and limitations

Say these before an examiner does.

1. **Perfect channel knowledge.** The receiver knows the channel and the
   clipping gain exactly. No pilots, no estimation error, no synchronisation
   error, no timing or frequency offset.
2. **The noise is Gaussian and constant.** Ambient shot noise dominates and is
   fixed. The signal's own shot noise is included through the mean received
   power, and clipping distortion is treated as Gaussian when predicting the
   BER (the simulation itself uses the real distorted waveform; the prediction
   matches the simulation to within about 5%).
3. **The LED is ideal apart from clipping.** No bandwidth limitation: a real
   phosphor white LED rolls off at 2 to 5 MHz, so the 10 MHz used here is
   optimistic. A blue LED with a phosphor filter, or an LED with equalisation,
   would be needed. This is the biggest gap between the model and a real lamp.
4. **The photodiode has a hard field of view and no lens.** The cut-off at 60
   degrees is abrupt, which is why the coverage edge is a cliff.
5. **Only two diffuse reflectors.** A real room has a continuous response from
   every surface. Two patches are enough to show the delay spread and the
   channel ripple, not to predict a real room.
6. **The bias optimum is a consequence of the fixed-average-power assumption.**
   The comparison holds the *average* optical power (the brightness) fixed, so a
   higher bias directly takes away modulation swing. Papers that instead hold
   the electrical SNR fixed and add the DC power as a penalty quote a different
   (higher) optimum bias. Both are right; they answer different questions.
7. **Low-error points are noisy.** The figures print how many bit errors each
   point had. Points with fewer than 50 errors are not plotted in fig7.
8. **16-QAM costs about 2x the optical power of 4-QAM** for the same BER, which
   is 6 dB of electrical SNR. That is why the 16-QAM panel of fig1 uses higher
   received powers.

---

## 8. Things that are easy to get wrong (and were checked here)

* The real-valued signal needs Hermitian symmetry, and the DC and Nyquist
  subcarriers must stay empty.
* A per-subcarrier SNR is not the same as a per-sample SNR: they differ by the
  factor `N/n_used = 256/96 = 2.67` (4.3 dB).
* Eb/N0 is the subcarrier SNR divided by the number of bits per symbol, so
  4-QAM and 16-QAM are compared at the same Eb/N0, not the same Es/N0.
* Clipping does not only add noise, it also shrinks the constellation by a gain
  `alpha` (0.83 at 0 dB bias). A receiver that ignores it loses extra margin.
* Most clipping distortion falls outside the used subcarriers, so the in-band
  distortion is 5 to 10 dB weaker than the total distortion. Measuring it in the
  time domain overstates the damage.
* The optical channel is real, so its frequency response must be
  conjugate-symmetric. A fractional delay applied without mirroring is not a
  physical channel.

---

## 9. Tools used (AI disclosure)

An AI assistant (Instinct) helped write this code, run the simulations and draft
the text. The QAM mapper and the orthonormal FFT convention are adapted from the
team's earlier CE3 Project 2 library, so a per-subcarrier SNR here means the
same thing as in that project. All team members should be able to explain the
code and the results.
