"""Plot the time-domain waveform of WAV files in the ``recordings`` folder.

Usage:
    python scripts/plottimedomain.py [filename.wav]   # plot a single recording
    python scripts/plottimedomain.py                  # prompt; ``all`` plots all

With no filename the script lists the ``.wav`` files in ``recordings`` and
asks which one to plot (choose ``all`` to plot every recording in one figure).

Interaction:
    Click once on a plot to highlight a start point on the x-axis, then click
    a second point to select a time range. Peaks inside the selected range are
    marked on the plot and printed to the terminal.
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
        description="Plot waveforms with interactive range peak finding."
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


def time_axis(sample_rate: int, signal: np.ndarray) -> np.ndarray:
    """Return the time values (in seconds) for each sample."""
    return np.arange(signal.shape[0]) / sample_rate


def find_time_domain_peaks(
    time: np.ndarray,
    signal: np.ndarray,
    tmin: float,
    tmax: float,
    top: int = 5,
) -> tuple[np.ndarray, np.ndarray]:
    """Find the largest amplitude peaks between ``tmin`` and ``tmax`` seconds."""
    mask = (time >= tmin) & (time <= tmax)
    indices = np.flatnonzero(mask)
    if indices.size == 0:
        return np.array([]), np.array([])

    local_time = time[indices]
    local_signal = signal[indices]
    amplitude = np.abs(local_signal)
    peak_idx, _ = find_peaks(amplitude)
    if peak_idx.size == 0:
        peak_idx = np.array([int(np.argmax(amplitude))])
    order = np.argsort(amplitude[peak_idx])[::-1][:top]
    peak_idx = peak_idx[order]
    return local_time[peak_idx], local_signal[peak_idx]


def _style_axis(ax, sample_rate: int, title: str) -> None:
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Amplitude")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)


def _annotate_peaks(
    ax: Axes,
    peak_times: np.ndarray,
    peak_values: np.ndarray,
    artists: list[Artist],
) -> None:
    """Draw peak markers and labels on an axis, tracking artists for removal."""
    if not peak_times.size:
        return
    artists.append(
        ax.scatter(
            peak_times,
            peak_values,
            color="tab:cyan",
            edgecolors="black",
            zorder=12,
        )
    )
    for peak_time, peak_value in zip(peak_times, peak_values, strict=False):
        artists.append(
            ax.annotate(
                f"{peak_time:.3f} s",
                xy=(peak_time, peak_value),
                xytext=(0, 8),
                textcoords="offset points",
                ha="center",
                fontsize=8,
                color="tab:blue",
                zorder=13,
            )
        )


def print_peaks(
    peak_times: np.ndarray,
    peak_values: np.ndarray,
    name: str,
    tmin: float,
    tmax: float,
) -> None:
    """Print detected peaks inside the selected time range."""
    print(f"{name} — peaks in {tmin:.3f}-{tmax:.3f} s:")
    if peak_times.size == 0:
        print("  (no samples in selected range)")
        return
    for peak_time, peak_value in zip(peak_times, peak_values, strict=False):
        print(f"  {peak_time:8.3f} s   (amplitude {peak_value:+.6f})")


def plot_time_domain(sample_rate: int, signal: np.ndarray, title: str) -> None:
    """Plot a single waveform with interactive peak finding."""
    time = time_axis(sample_rate, signal)
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(time, signal, linewidth=0.5)
    _style_axis(ax, sample_rate, f"Time Domain — {title}")

    peak_artists: list[Artist] = []

    def clear_peaks() -> None:
        for artist in peak_artists:
            artist.remove()
        peak_artists.clear()

    def on_select(tmin: float, tmax: float) -> None:
        clear_peaks()
        peak_times, peak_values = find_time_domain_peaks(time, signal, tmin, tmax)
        print_peaks(peak_times, peak_values, title, tmin, tmax)
        _annotate_peaks(ax, peak_times, peak_values, peak_artists)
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
    """Plot every recording's waveform as a stack of subplots."""
    n_rows = len(recordings)
    fig, axes = plt.subplots(n_rows, 1, figsize=(12, 3 * n_rows), sharex=True)
    if n_rows == 1:
        axes = [axes]

    datasets: list[tuple[Axes, str, np.ndarray, np.ndarray]] = []
    for ax, name in zip(axes, recordings, strict=False):
        sample_rate, signal = load_wave(RECORDINGS_DIR / name)
        time = time_axis(sample_rate, signal)
        ax.plot(time, signal, linewidth=0.5)
        _style_axis(ax, sample_rate, name)
        datasets.append((ax, name, time, signal))

    peak_artists: list[Artist] = []

    def clear_peaks() -> None:
        for artist in peak_artists:
            artist.remove()
        peak_artists.clear()

    def on_select(tmin: float, tmax: float) -> None:
        clear_peaks()
        for ax, name, time, signal in datasets:
            peak_times, peak_values = find_time_domain_peaks(time, signal, tmin, tmax)
            print_peaks(peak_times, peak_values, name, tmin, tmax)
            _annotate_peaks(ax, peak_times, peak_values, peak_artists)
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
        print(f"Samples:     {signal.shape[0]}")
        print("Click two points on the plot to select a time range.")
        plot_time_domain(sample_rate, signal, name)


if __name__ == "__main__":
    main()
