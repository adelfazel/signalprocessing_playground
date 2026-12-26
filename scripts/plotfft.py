"""Plot the FFT (frequency spectrum) of WAV files in the ``recordings`` folder.

Usage:
    python scripts/plotfft.py [filename.wav]   # plot a single recording
    python scripts/plotfft.py                  # prompt; choose ``all`` to plot all

With no filename the script lists the ``.wav`` files in ``recordings`` and
asks which one to plot (choose ``all`` to plot every recording in one figure).

Interaction:
    Click once on a plot to highlight a start point on the x-axis, then click
    a second point to select a frequency range. Peaks inside the selected
    range are marked on the plot and printed to the terminal.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.artist import Artist
from matplotlib.axes import Axes
from scipy.io import wavfile
from scipy.signal import find_peaks

from scripts.interactive import RangeSelector

# ``recordings`` lives at the project root, one level above ``scripts``.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
RECORDINGS_DIR = PROJECT_ROOT / "recordings"


def parse_args() -> argparse.Namespace:
    """Parse the optional recording filename."""
    parser = argparse.ArgumentParser(
        description="Plot FFT spectra with interactive range peak finding."
    )
    parser.add_argument("filename", nargs="?", help="recording filename to plot")
    return parser.parse_args()


def list_recordings() -> list[str]:
    """Return the sorted list of ``.wav`` files in the recordings directory."""
    if not RECORDINGS_DIR.is_dir():
        return []
    return sorted(
        f.name for f in RECORDINGS_DIR.iterdir() if f.suffix.lower() == ".wav"
    )


def pick_recordings(filename: str | None) -> list[str]:
    """Return the chosen recording filename(s) from the argument or a prompt."""
    if filename is not None:
        if not (RECORDINGS_DIR / filename).is_file():
            sys.exit(f"Error: {RECORDINGS_DIR / filename} does not exist.")
        return [filename]

    recordings = list_recordings()
    if not recordings:
        sys.exit(f"No .wav files found in {RECORDINGS_DIR}.")

    print("Available recordings:")
    for i, name in enumerate(recordings, start=1):
        print(f"  {i}. {name}")
    print("  all. every recording")

    choice = input("Enter a number, a filename, or 'all': ").strip()
    if choice.lower() == "all":
        return recordings
    if choice.isdigit() and 1 <= int(choice) <= len(recordings):
        return [recordings[int(choice) - 1]]
    if (RECORDINGS_DIR / choice).is_file():
        return [choice]
    sys.exit(f"Error: invalid selection '{choice}'.")


def load_wave(path: Path) -> tuple[int, np.ndarray]:
    """Read a WAV file and return (sample_rate, mono signal)."""
    sample_rate, data = wavfile.read(path)
    if data.ndim > 1:
        data = data.mean(axis=1)  # mix stereo down to mono
    return sample_rate, data.astype(np.float64)


def spectrum(sample_rate: int, signal: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (frequencies, magnitudes) of the single-sided amplitude spectrum."""
    n = signal.shape[0]
    freqs = np.fft.rfftfreq(n, d=1.0 / sample_rate)
    magnitude = np.abs(np.fft.rfft(signal)) / n
    return freqs, magnitude


def find_spectral_peaks(
    freqs: np.ndarray,
    magnitude: np.ndarray,
    fmin: float,
    fmax: float,
    top: int = 5,
) -> tuple[np.ndarray, np.ndarray]:
    """Find the strongest spectral peaks between ``fmin`` and ``fmax`` Hz."""
    mask = (freqs >= fmin) & (freqs <= fmax)
    indices = np.flatnonzero(mask)
    if indices.size == 0:
        return np.array([]), np.array([])

    band_freqs = freqs[indices]
    band_mag = magnitude[indices]
    peak_idx, _ = find_peaks(band_mag)
    if peak_idx.size == 0:
        peak_idx = np.array([int(np.argmax(band_mag))])
    order = np.argsort(band_mag[peak_idx])[::-1][:top]
    peak_idx = peak_idx[order]
    return band_freqs[peak_idx], band_mag[peak_idx]


def _style_axis(ax, sample_rate: int, title: str) -> None:
    ax.set_xlabel("Frequency [Hz]")
    ax.set_ylabel("Magnitude")
    ax.set_title(title)
    ax.set_xlim(0, sample_rate / 2)
    ax.grid(True, alpha=0.3)


def plot_fft(sample_rate: int, signal: np.ndarray, title: str) -> None:
    """Plot a single spectrum with interactive peak finding."""
    freqs, magnitude = spectrum(sample_rate, signal)
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(freqs, magnitude, linewidth=1)
    _style_axis(ax, sample_rate, f"Frequency Spectrum (FFT) — {title}")

    peak_artists: list[Artist] = []

    def clear_peaks() -> None:
        for artist in peak_artists:
            artist.remove()
        peak_artists.clear()

    def on_select(fmin: float, fmax: float) -> None:
        clear_peaks()
        peak_freqs, peak_mags = find_spectral_peaks(freqs, magnitude, fmin, fmax)
        print_peaks(peak_freqs, peak_mags, title, fmin, fmax)
        if peak_freqs.size:
            peak_artists.append(
                ax.scatter(
                    peak_freqs,
                    peak_mags,
                    color="tab:cyan",
                    edgecolors="black",
                    zorder=12,
                )
            )
            for freq, mag in zip(peak_freqs, peak_mags, strict=False):
                peak_artists.append(
                    ax.annotate(
                        f"{freq:.1f} Hz",
                        xy=(freq, mag),
                        xytext=(0, 8),
                        textcoords="offset points",
                        ha="center",
                        fontsize=8,
                        color="tab:blue",
                        zorder=13,
                    )
                )
            fig.canvas.draw_idle()

    RangeSelector(
        fig,
        [ax],
        on_select=on_select,
        on_start=clear_peaks,
        unit="Hz",
        precision=1,
    )
    fig.tight_layout()
    plt.show()


def plot_all(recordings: list[str]) -> None:
    """Plot every recording's spectrum as a stack of subplots."""
    n_rows = len(recordings)
    fig, axes = plt.subplots(n_rows, 1, figsize=(12, 3 * n_rows), sharex=True)
    if n_rows == 1:
        axes = [axes]

    datasets: list[tuple[Axes, str, np.ndarray, np.ndarray]] = []
    for ax, name in zip(axes, recordings, strict=False):
        sample_rate, signal = load_wave(RECORDINGS_DIR / name)
        freqs, magnitude = spectrum(sample_rate, signal)
        ax.plot(freqs, magnitude, linewidth=1)
        _style_axis(ax, sample_rate, name)
        datasets.append((ax, name, freqs, magnitude))

    peak_artists: list[Artist] = []

    def clear_peaks() -> None:
        for artist in peak_artists:
            artist.remove()
        peak_artists.clear()

    def on_select(fmin: float, fmax: float) -> None:
        clear_peaks()
        for ax, name, freqs, magnitude in datasets:
            peak_freqs, peak_mags = find_spectral_peaks(freqs, magnitude, fmin, fmax)
            print_peaks(peak_freqs, peak_mags, name, fmin, fmax)
            if peak_freqs.size:
                peak_artists.append(
                    ax.scatter(
                        peak_freqs,
                        peak_mags,
                        color="tab:cyan",
                        edgecolors="black",
                        zorder=12,
                    )
                )
                for freq, mag in zip(peak_freqs, peak_mags, strict=False):
                    peak_artists.append(
                        ax.annotate(
                            f"{freq:.1f} Hz",
                            xy=(freq, mag),
                            xytext=(0, 8),
                            textcoords="offset points",
                            ha="center",
                            fontsize=8,
                            color="tab:blue",
                            zorder=13,
                        )
                    )
        fig.canvas.draw_idle()

    axes[-1].set_xlabel("Frequency [Hz]")
    RangeSelector(
        fig,
        axes,
        on_select=on_select,
        on_start=clear_peaks,
        unit="Hz",
        precision=1,
    )
    fig.tight_layout()
    plt.show()


def print_peaks(
    freqs: np.ndarray,
    magnitude: np.ndarray,
    name: str,
    fmin: float | None = None,
    fmax: float | None = None,
    top: int = 5,
) -> None:
    """Print the strongest spectral peaks, ignoring the DC (0 Hz) component."""
    if fmin is not None and fmax is not None:
        print(f"{name} — peaks in {fmin:.1f}-{fmax:.1f} Hz:")
    else:
        print(f"{name}:")
    if freqs.size == 0:
        print("  (no bins in selected range)")
        return
    offset = 1 if freqs[0] == 0 else 0
    count = min(top, magnitude[offset:].size)
    if count == 0:
        return
    peaks = np.argsort(magnitude[offset:])[::-1][:count] + offset
    for i in peaks:
        print(f"  {freqs[i]:8.2f} Hz   (magnitude {magnitude[i]:.6f})")


def main() -> None:
    args = parse_args()
    names = pick_recordings(args.filename)
    if not names:
        sys.exit(f"No .wav files found in {RECORDINGS_DIR}.")

    if len(names) > 1:
        print("Click two points on a plot to select a frequency range.")
        plot_all(names)
    else:
        name = names[0]
        sample_rate, signal = load_wave(RECORDINGS_DIR / name)
        print(f"File:        {RECORDINGS_DIR / name}")
        print(f"Duration:    {signal.shape[0] / sample_rate:.2f} s")
        print(f"Sample rate: {sample_rate} Hz")
        print("Click two points on the plot to select a frequency range.")
        plot_fft(sample_rate, signal, name)
        freqs, magnitude = spectrum(sample_rate, signal)
        print_peaks(freqs, magnitude, name)


if __name__ == "__main__":
    main()
