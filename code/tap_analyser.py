"""tap_analyser.py: find taps in a recording, measure how each one rings, and flag
blocks that ring differently from a known-good reference.

  python3 code/tap_analyser.py demo                    simulated bars (no recording needed)
  python3 code/tap_analyser.py block.wav               analyse a real WAV of several taps
  python3 code/tap_analyser.py a.wav b.wav --ref good.wav   PASS/FLAG against a reference
Needs: pip install numpy scipy matplotlib
"""
import sys
import numpy as np
from scipy.io import wavfile
from scipy.signal import find_peaks
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RING_S = 0.020        # length of ring analysed after each tap (s)
SKIP_S = 0.0003       # skip the first 0.3 ms (the hit itself)
FMIN, FMAX = 500, 20000
N_MODES = 6           # modes the matrix pencil looks for
FLAG_K = 3.0          # flag if more than 3x the reference's normal spread away
MIN_SPREAD = 0.01


def load_wav(path):
    fs, x = wavfile.read(path)
    x = x.astype(float)
    if x.ndim > 1:
        x = x.mean(axis=1)
    x -= x.mean()
    return x / (np.max(np.abs(x)) + 1e-12), fs


def find_taps(x, fs, threshold=0.3, gap_s=0.3):
    peaks, _ = find_peaks(np.abs(x), height=threshold, distance=int(gap_s * fs))
    n = int((SKIP_S + RING_S) * fs)
    return [p for p in peaks if p + n < len(x)]


def cut_ring(x, fs, p):
    a = p + int(SKIP_S * fs)
    return x[a:a + int(RING_S * fs)]


def fft_peak(ring, fs):
    """Baseline method: the single loudest frequency (rectangular window)."""
    nfft = 16384
    S = np.abs(np.fft.rfft(ring, nfft))
    f = np.fft.rfftfreq(nfft, 1 / fs)
    band = (f > FMIN) & (f < FMAX)
    return f[band][np.argmax(S[band])], f, S


def fft_peak_count(f, S):
    band = (f > FMIN) & (f < FMAX)
    pk, _ = find_peaks(S[band], height=0.3 * S[band].max(), prominence=0.1 * S[band].max())
    return len(pk)


def matrix_pencil(ring, fs, n_modes=N_MODES):
    """Modal fit: returns (frequency Hz, damping ratio, amplitude), strongest first."""
    y = np.asarray(ring, float)
    N = len(y)
    L = N // 3
    Y = np.array([y[i:i + L + 1] for i in range(N - L)])
    _, _, Vh = np.linalg.svd(Y, full_matrices=False)
    V = Vh[:2 * n_modes].T
    z = np.linalg.eigvals(np.linalg.pinv(V[:-1]) @ V[1:])
    Z = np.vander(z, N, increasing=True).T
    amp = np.abs(np.linalg.lstsq(Z, y.astype(complex), rcond=None)[0])
    f = np.angle(z) * fs / (2 * np.pi)
    sigma = -np.log(np.abs(z) + 1e-300) * fs
    zeta = sigma / (2 * np.pi * np.abs(f) + 1e-9)
    keep = (f > FMIN) & (f < FMAX) & (zeta > 0) & (zeta < 0.3)
    return sorted(zip(f[keep], zeta[keep], 2 * amp[keep]), key=lambda m: -m[2])


def analyse_taps(rings, fs):
    rows = []
    for r in rings:
        fpk, f, S = fft_peak(r, fs)
        modes = matrix_pencil(r, fs)
        main = modes[0] if modes else (np.nan, np.nan, 0)
        strong = [m for m in modes if m[2] > 0.3 * main[2]]
        rows.append(dict(fft_peak=fpk, fft_n=fft_peak_count(f, S), f_main=main[0],
                         zeta_main=main[1], n_strong=len(strong), modes=modes))
    return rows


def reference_stats(rows):
    f = np.array([r["f_main"] for r in rows])
    z = np.array([r["zeta_main"] for r in rows])
    return dict(f=np.nanmean(f), f_sd=max(np.nanstd(f), MIN_SPREAD * np.nanmean(f)),
                z=np.nanmean(z), z_sd=max(np.nanstd(z), MIN_SPREAD * np.nanmean(z) * 10))


def decide(rows, ref):
    f = np.nanmean([r["f_main"] for r in rows])
    z = np.nanmean([r["zeta_main"] for r in rows])
    reasons = []
    if f < ref["f"] - FLAG_K * ref["f_sd"]:
        reasons.append(f"rings lower ({f:.0f} vs {ref['f']:.0f} Hz)")
    if z > ref["z"] + FLAG_K * ref["z_sd"]:
        reasons.append(f"dies away faster (damping {100*z:.2f}% vs {100*ref['z']:.2f}%)")
    return ("FLAG" if reasons else "PASS"), f, z, "; ".join(reasons) or "within normal range"


def simulate_block(kind, fs, n_taps, rng):
    """SIMULATED taps. Sound: 8 kHz plus a note 200 Hz above (FFT blurs them).
    Weak: lower and more damped. Void: extra low, heavily damped 'drum' note."""
    n = int(RING_S * fs)
    t = np.arange(n) / fs
    rings = []
    for _ in range(n_taps):
        j = 1 + 0.003 * rng.standard_normal()
        if kind == "sound":
            modes = [(8000 * j, 0.008, 1.0), (8200 * j, 0.012, 0.6)]
        elif kind == "weak":
            modes = [(7300 * j, 0.016, 1.0), (7500 * j, 0.022, 0.6)]
        else:
            modes = [(7900 * j, 0.014, 0.8), (3600 * j, 0.035, 1.0)]
        x = sum(a * np.exp(-z * 2 * np.pi * f * t) * np.cos(2 * np.pi * f * t + rng.uniform(0, 1))
                for f, z, a in modes)
        rings.append(x + 0.01 * rng.standard_normal(n))
    return rings


def print_table(name, rows):
    print(f"\n{name}: {len(rows)} taps")
    print(f"  {'tap':>3}  {'FFT peak Hz':>11}  {'FFT notes':>9}  {'modal f1 Hz':>11}  {'damping %':>9}  {'modal notes':>11}")
    for i, r in enumerate(rows, 1):
        print(f"  {i:3d}  {r['fft_peak']:11.0f}  {r['fft_n']:9d}  {r['f_main']:11.0f}  {100*r['zeta_main']:9.2f}  {r['n_strong']:11d}")


def plot(blocks, fs, out, title=None):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.8))
    for name, (rings, rows) in blocks.items():
        _, f, S = fft_peak(rings[0], fs)
        a1.plot(f / 1000, 20 * np.log10(S / S.max() + 1e-9), label=name)
        a2.scatter([r["f_main"] / 1000 for r in rows], [100 * r["zeta_main"] for r in rows], label=name, s=40)
    a1.set(xlim=(FMIN / 1000, 12), ylim=(-40, 3), xlabel="Frequency (kHz)",
           ylabel="Level (dB)", title="Spectrum of first tap (FFT)")
    a2.set(xlabel="Main mode frequency (kHz)", ylabel="Damping (%)",
           title="Matrix pencil: main mode of every tap")
    for a in (a1, a2):
        a.grid(alpha=0.3)
        a.legend()
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    print(f"\nSaved {out}")


def run(blocks, fs, ref_name, out, simulated=False):
    for name, (rings, rows) in blocks.items():
        print_table(name, rows)
    if ref_name:
        ref = reference_stats(blocks[ref_name][1])
        print(f"\nReference = {ref_name}: f1 {ref['f']:.0f} Hz (normal spread +/-{ref['f_sd']:.0f}), "
              f"damping {100*ref['z']:.2f}% (+/-{100*ref['z_sd']:.2f})")
        print(f"\n{'block':20s} {'result':6s}  reason")
        for name, (rings, rows) in blocks.items():
            if name == ref_name:
                continue
            res, f, z, why = decide(rows, ref)
            print(f"{name:20s} {res:6s}  {why}")
    plot(blocks, fs, out, "SIMULATED taps (not real measurements)" if simulated else None)
    if simulated:
        print("\nNOTE: these results are from SIMULATED taps, not real measurements.")


def main(argv):
    if not argv:
        raise SystemExit(__doc__)
    if argv[0] == "demo":
        fs, rng = 48000, np.random.default_rng(1)
        blocks = {}
        for name, kind in [("sound_ref", "sound"), ("sound_test", "sound"),
                           ("weak_mix", "weak"), ("voided", "void")]:
            rings = simulate_block(kind, fs, 8, rng)
            blocks[name] = (rings, analyse_taps(rings, fs))
        run(blocks, fs, "sound_ref", "results/tap_analyser_demo.png", simulated=True)
        return
    ref_path = None
    if "--ref" in argv:
        i = argv.index("--ref")
        ref_path = argv[i + 1]
        argv = argv[:i] + argv[i + 2:]
    paths = ([ref_path] if ref_path else []) + argv
    blocks, fs = {}, None
    for p in paths:
        x, fs_p = load_wav(p)
        if fs and fs_p != fs:
            raise SystemExit("All recordings must use the same sample rate.")
        fs = fs_p
        taps = find_taps(x, fs)
        if not taps:
            raise SystemExit(f"No taps found in {p}. Tap harder or closer to the mic.")
        rings = [cut_ring(x, fs, t) for t in taps]
        name = p.rsplit("/", 1)[-1].rsplit(".", 1)[0]
        blocks[name] = (rings, analyse_taps(rings, fs))
    ref_name = ref_path.rsplit("/", 1)[-1].rsplit(".", 1)[0] if ref_path else None
    run(blocks, fs, ref_name, "results/tap_analyser_results.png")


if __name__ == "__main__":
    main(sys.argv[1:])