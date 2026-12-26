"""Plot the FFT (frequency spectrum) of WAV files in the ``recordings`` folder.

Usage:
    python scripts/plotfft.py [filename.wav]   # plot a single recording
    python scripts/plotfft.py                  # prompt; choose ``all`` to plot all

With no filename the script lists the ``.wav`` files in ``recordings`` and
asks which one to plot (choose ``all`` to plot every recording in one figure).

Interaction:
    The figure opens in the browser using Plotly (zoom and pan work as usual).
    Click once on a plot to highlight a start point on the x-axis, then click
    a second point to select a frequency range. Peaks inside the selected
    range are marked and labelled on the plot.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy.io import wavfile
from scipy.signal import find_peaks

# ``recordings`` lives at the project root, one level above ``scripts``.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
RECORDINGS_DIR = PROJECT_ROOT / "recordings"

_PLOT_CONFIG = {"displaylogo": False, "scrollZoom": True}

_SELECTION_SCRIPT = r"""
const gd = document.getElementById('{plot_id}');
const titleAnnotations = (gd.layout.annotations || []).slice();
const spectrumTraces = [];
const peakTraces = [];
for (let i = 0; i < gd.data.length; i++) {
    const trace = gd.data[i];
    if (trace.meta === 'spectrum') {
        spectrumTraces.push(i);
    } else if (trace.meta === 'peaks') {
        peakTraces.push(i);
    }
}
const topPeaks = 5;
let start = null;

function lineShape(x) {
    return {
        type: 'line',
        x0: x,
        x1: x,
        xref: 'x',
        y0: 0,
        y1: 1,
        yref: 'paper',
        line: {color: '#d62728', width: 1, dash: 'dash'}
    };
}

function rangeShapes(x0, x1) {
    return [
        {
            type: 'rect',
            x0: x0,
            x1: x1,
            xref: 'x',
            y0: 0,
            y1: 1,
            yref: 'paper',
            fillcolor: 'rgba(214, 39, 40, 0.15)',
            line: {width: 0},
            layer: 'below'
        },
        lineShape(x0),
        lineShape(x1)
    ];
}

function labelAnnotation(x) {
    return {
        x: x,
        y: 0,
        xref: 'x',
        yref: 'paper',
        yanchor: 'top',
        yshift: -18,
        text: x.toFixed(1) + ' Hz',
        showarrow: false,
        font: {size: 11, color: '#d62728'}
    };
}

function applyOverlay(shapes, labels) {
    Plotly.relayout(gd, {
        shapes: shapes,
        annotations: titleAnnotations.concat(labels)
    });
}

function dataArray(value) {
    if (!value) {
        return null;
    }
    if (value._inputArray) {
        return value._inputArray;
    }
    if (Array.isArray(value) || typeof value.length === 'number') {
        return value;
    }
    return Array.from(value);
}

function findPeaks(trace, fmin, fmax) {
    const x = dataArray(trace.x);
    const y = dataArray(trace.y);
    if (!x || !y) {
        return [];
    }
    let lo = -1;
    let hi = -1;
    for (let i = 0; i < x.length; i++) {
        if (x[i] >= fmin && x[i] <= fmax) {
            if (lo < 0) {
                lo = i;
            }
            hi = i;
        } else if (x[i] > fmax) {
            break;
        }
    }
    if (lo < 0) {
        return [];
    }
    const indices = [];
    for (let i = lo + 1; i < hi; i++) {
        if (y[i] > y[i - 1] && y[i] > y[i + 1]) {
            indices.push(i);
        }
    }
    if (indices.length === 0) {
        let best = lo;
        for (let i = lo + 1; i <= hi; i++) {
            if (y[i] > y[best]) {
                best = i;
            }
        }
        indices.push(best);
    }
    indices.sort((a, b) => y[b] - y[a]);
    return indices.slice(0, topPeaks).map((i) => [x[i], y[i]]);
}

function setPeakMarkers(allPeaks) {
    const xs = [];
    const ys = [];
    const texts = [];
    for (let i = 0; i < peakTraces.length; i++) {
        const peaks = allPeaks[i] || [];
        xs.push(peaks.map((p) => p[0]));
        ys.push(peaks.map((p) => p[1]));
        texts.push(peaks.map((p) => p[0].toFixed(1) + ' Hz'));
    }
    Plotly.restyle(gd, {x: xs, y: ys, text: texts}, peakTraces);
}

gd.on('plotly_click', (eventData) => {
    if (!eventData.points || eventData.points.length === 0) {
        return;
    }
    const x = Number(eventData.points[0].x);
    if (!Number.isFinite(x)) {
        return;
    }
    if (start === null) {
        start = x;
        setPeakMarkers(peakTraces.map(() => []));
        applyOverlay([lineShape(x)], [labelAnnotation(x)]);
        return;
    }
    const x0 = Math.min(start, x);
    const x1 = Math.max(start, x);
    start = null;
    const allPeaks = spectrumTraces.map((index) => {
        return findPeaks(gd.data[index], x0, x1);
    });
    applyOverlay(rangeShapes(x0, x1), [
        labelAnnotation(x0),
        labelAnnotation(x1)
    ]);
    setPeakMarkers(allPeaks);
});
"""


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


def _build_spectrum_figure(
    datasets: list[tuple[str, int, np.ndarray, np.ndarray]],
    *,
    title: str | None = None,
) -> go.Figure:
    """Build a Plotly figure with one spectrum subplot per dataset."""
    n_rows = len(datasets)
    shared_xaxes = n_rows > 1
    subplot_titles = [name for name, *_ in datasets] if shared_xaxes else None
    fig = make_subplots(
        rows=n_rows,
        cols=1,
        shared_xaxes=shared_xaxes,
        subplot_titles=subplot_titles,
        vertical_spacing=0.12 if n_rows > 1 else None,
    )

    max_freq = max(sample_rate / 2 for _, sample_rate, *_ in datasets)
    for row, (name, _sample_rate, freqs, magnitude) in enumerate(datasets, start=1):
        fig.add_trace(
            go.Scatter(
                x=freqs,
                y=magnitude,
                mode="lines",
                name=name,
                line={"width": 1},
                showlegend=False,
                meta="spectrum",
                hovertemplate=(
                    f"<b>{name}</b><br>%{{x:.1f}} Hz<br>%{{y:.6f}}<extra></extra>"
                ),
            ),
            row=row,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=[],
                y=[],
                text=[],
                mode="markers+text",
                textposition="top center",
                textfont={"size": 9, "color": "#1f77b4"},
                marker={
                    "color": "#17becf",
                    "size": 8,
                    "line": {"color": "black", "width": 1},
                },
                showlegend=False,
                hoverinfo="skip",
                meta="peaks",
            ),
            row=row,
            col=1,
        )

    height = 450 if n_rows == 1 else max(450, 260 * n_rows + 120)
    fig.update_layout(
        height=height,
        margin={"l": 70, "r": 25, "t": 70, "b": 75},
        template="plotly_white",
        hovermode="closest",
        dragmode="zoom",
    )
    if title is not None:
        fig.update_layout(
            title={
                "text": f"Frequency Spectrum (FFT) — {title}",
                "x": 0.5,
                "xanchor": "center",
            }
        )

    fig.update_xaxes(
        range=[0, max_freq],
        showgrid=True,
        gridcolor="rgba(0,0,0,0.12)",
        zeroline=False,
    )
    fig.update_xaxes(title_text="Frequency [Hz]", row=n_rows, col=1)
    fig.update_yaxes(
        title_text="Magnitude",
        showgrid=True,
        gridcolor="rgba(0,0,0,0.12)",
        zeroline=False,
    )
    return fig


def _show_figure(fig: go.Figure) -> None:
    """Display a Plotly figure in the browser with range selection enabled."""
    fig.show(config=_PLOT_CONFIG, post_script=_SELECTION_SCRIPT)


def plot_fft(sample_rate: int, signal: np.ndarray, title: str) -> None:
    """Plot a single spectrum with interactive peak finding."""
    freqs, magnitude = spectrum(sample_rate, signal)
    fig = _build_spectrum_figure([(title, sample_rate, freqs, magnitude)], title=title)
    _show_figure(fig)


def plot_all(recordings: list[str]) -> None:
    """Plot every recording's spectrum as a stack of subplots."""
    datasets: list[tuple[str, int, np.ndarray, np.ndarray]] = []
    for name in recordings:
        sample_rate, signal = load_wave(RECORDINGS_DIR / name)
        freqs, magnitude = spectrum(sample_rate, signal)
        datasets.append((name, sample_rate, freqs, magnitude))
    _show_figure(_build_spectrum_figure(datasets))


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
