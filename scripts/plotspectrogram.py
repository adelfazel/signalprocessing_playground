"""Plot the spectrogram of WAV files in the ``recordings`` folder.

Usage:
    python scripts/plotspectrogram.py [filename.wav]   # plot a single recording
    python scripts/plotspectrogram.py                  # prompt; ``all`` plots all

With no filename the script lists the ``.wav`` files in ``recordings`` and
asks which one to plot (choose ``all`` to plot every recording in one figure).

Interaction:
    Click once on a plot to highlight a start point on the x-axis, then click
    a second point to select a time range. Spectrogram peaks inside the
    selected range are marked on the plot and printed to the terminal.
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
from scipy.ndimage import maximum_filter
from scipy.signal import spectrogram

from scripts.interactive import RangeSelector

# ``recordings`` lives at the project root, one level above ``scripts``.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
RECORDINGS_DIR = PROJECT_ROOT / "recordings"

# Spectrogram parameters: ~23 ms window at 44.1 kHz, ~43 Hz frequency resolution.
NPERSEG = 1024
OVERLAP = 0.75


def parse_args() -> argparse.Namespace:
    """Parse the optional recording filename."""
    parser = argparse.ArgumentParser(
        description="Plot spectrograms with interactive range peak finding."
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


def spectrogram_db(
    sample_rate: int, signal: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (times, frequencies, magnitude in dB) for the signal."""
    nperseg = min(NPERSEG, signal.shape[0])
    freqs, times, sxx = spectrogram(
        signal,
        fs=sample_rate,
        nperseg=nperseg,
        noverlap=int(nperseg * OVERLAP),
        scaling="spectrum",
    )
    sxx_db = 20 * np.log10(np.maximum(sxx, np.finfo(float).tiny))
    return times, freqs, sxx_db


def find_spectrogram_peaks(
    times: np.ndarray,
    freqs: np.ndarray,
    sxx_db: np.ndarray,
    tmin: float,
    tmax: float,
    top: int = 5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Find the strongest 2-D spectrogram peaks between ``tmin`` and ``tmax``."""
    t_indices = np.flatnonzero((times >= tmin) & (times <= tmax))
    if t_indices.size == 0:
        empty = np.array([])
        return empty, empty, empty

    window = sxx_db[:, t_indices]
    local_max = maximum_filter(window, size=(5, 5), mode="nearest")
    coords = np.argwhere(window == local_max)
    if freqs.size and freqs[0] == 0:
        coords = coords[coords[:, 0] > 0]
    if coords.size == 0:
        freq_index = int(np.argmax(window[1:, :])) + 1 if freqs.size > 1 else 0
        time_index = int(np.argmax(window[freq_index, :]))
        coords = np.array([[freq_index, time_index]])

    values = window[coords[:, 0], coords[:, 1]]
    order = np.argsort(values)[::-1][:top]
    coords = coords[order]
    peak_times = times[t_indices[coords[:, 1]]]
    peak_freqs = freqs[coords[:, 0]]
    peak_db = window[coords[:, 0], coords[:, 1]]
    return peak_times, peak_freqs, peak_db


def _style_axis(ax, sample_rate: int, title: str) -> None:
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Frequency [Hz]")
    ax.set_title(title)
    ax.set_ylim(0, sample_rate / 2)


def _annotate_peaks(
    ax: Axes,
    peak_times: np.ndarray,
    peak_freqs: np.ndarray,
    artists: list[Artist],
) -> None:
    """Draw spectrogram peak markers and labels, tracking artists for removal."""
    if not peak_times.size:
        return
    artists.append(
        ax.scatter(
            peak_times,
            peak_freqs,
            marker="x",
            color="cyan",
            linewidths=1.5,
            zorder=12,
        )
    )
    for peak_time, peak_freq in zip(peak_times, peak_freqs, strict=False):
        artists.append(
            ax.annotate(
                f"{peak_freq:.0f} Hz\n{peak_time:.2f} s",
                xy=(peak_time, peak_freq),
                xytext=(6, 6),
                textcoords="offset points",
                fontsize=8,
                color="cyan",
                zorder=13,
            )
        )


def print_peaks(
    peak_times: np.ndarray,
    peak_freqs: np.ndarray,
    peak_db: np.ndarray,
    name: str,
    tmin: float,
    tmax: float,
) -> None:
    """Print detected spectrogram peaks inside the selected time range."""
    print(f"{name} — spectrogram peaks in {tmin:.3f}-{tmax:.3f} s:")
    if peak_times.size == 0:
        print("  (no spectrogram frames in selected range)")
        return
    for peak_time, peak_freq, db in zip(peak_times, peak_freqs, peak_db, strict=False):
        print(f"  time {peak_time:7.3f} s   freq {peak_freq:8.1f} Hz   ({db:.2f} dB)")


def plot_spectrogram(sample_rate: int, signal: np.ndarray, title: str) -> None:
    """Plot a single spectrogram with interactive peak finding."""
    times, freqs, sxx_db = spectrogram_db(sample_rate, signal)
    fig, ax = plt.subplots(figsize=(12, 4))
    mesh = ax.pcolormesh(times, freqs, sxx_db, shading="gouraud", cmap="magma")
    fig.colorbar(mesh, ax=ax, label="Magnitude [dB]")
    _style_axis(ax, sample_rate, f"Spectrogram — {title}")

    peak_artists: list[Artist] = []

    def clear_peaks() -> None:
        for artist in peak_artists:
            artist.remove()
        peak_artists.clear()

    def on_select(tmin: float, tmax: float) -> None:
        clear_peaks()
        peak_times, peak_freqs, peak_db = find_spectrogram_peaks(
            times, freqs, sxx_db, tmin, tmax
        )
        print_peaks(peak_times, peak_freqs, peak_db, title, tmin, tmax)
        _annotate_peaks(ax, peak_times, peak_freqs, peak_artists)
        fig.canvas.draw_idle()

    RangeSelector(
        fig,
        [ax],
        on_select=on_select,
        on_start=clear_peaks,
        unit="s",
        precision=3,
    )
    fig.tight_layout()
    plt.show()


def plot_all(recordings: list[str]) -> None:
    """Plot every recording's spectrogram as a stack of subplots."""
    n_rows = len(recordings)
    fig, axes = plt.subplots(n_rows, 1, figsize=(12, 3 * n_rows), sharex=True)
    if n_rows == 1:
        axes = [axes]

    datasets: list[tuple[Axes, str, np.ndarray, np.ndarray, np.ndarray]] = []
    for ax, name in zip(axes, recordings, strict=False):
        sample_rate, signal = load_wave(RECORDINGS_DIR / name)
        times, freqs, sxx_db = spectrogram_db(sample_rate, signal)
        mesh = ax.pcolormesh(times, freqs, sxx_db, shading="gouraud", cmap="magma")
        fig.colorbar(mesh, ax=ax, label="Magnitude [dB]")
        _style_axis(ax, sample_rate, name)
        datasets.append((ax, name, times, freqs, sxx_db))

    peak_artists: list[Artist] = []

    def clear_peaks() -> None:
        for artist in peak_artists:
            artist.remove()
        peak_artists.clear()

    def on_select(tmin: float, tmax: float) -> None:
        clear_peaks()
        for ax, name, times, freqs, sxx_db in datasets:
            peak_times, peak_freqs, peak_db = find_spectrogram_peaks(
                times, freqs, sxx_db, tmin, tmax
            )
            print_peaks(peak_times, peak_freqs, peak_db, name, tmin, tmax)
            _annotate_peaks(ax, peak_times, peak_freqs, peak_artists)
        fig.canvas.draw_idle()

    axes[-1].set_xlabel("Time [s]")
    RangeSelector(
        fig,
        axes,
        on_select=on_select,
        on_start=clear_peaks,
        unit="s",
        precision=3,
    )
    fig.tight_layout()
    plt.show()


def main() -> None:
    args = parse_args()
    names = pick_recordings(args.filename)
    if not names:
        sys.exit(f"No .wav files found in {RECORDINGS_DIR}.")

    if len(names) > 1:
        print("Click two points on a plot to select a time range.")
        plot_all(names)
    else:
        name = names[0]
        sample_rate, signal = load_wave(RECORDINGS_DIR / name)
        print(f"File:        {RECORDINGS_DIR / name}")
        print(f"Duration:    {signal.shape[0] / sample_rate:.2f} s")
        print(f"Sample rate: {sample_rate} Hz")
        print(f"Window:      {NPERSEG} samples ({NPERSEG / sample_rate * 1000:.1f} ms)")
        print("Click two points on the plot to select a time range.")
        plot_spectrogram(sample_rate, signal, name)


if __name__ == "__main__":
    main()
