"""Interactive FFT spectrum viewer built with Streamlit and Plotly.

Run with:
    streamlit run scripts/plotfft.py

Choose a recording in the sidebar, click two bars on the spectrum, and the
selected frequencies and magnitudes are displayed in the app and printed to
the terminal.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots
from scipy.io import wavfile

# ``recordings`` lives at the project root, one level above ``scripts``.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
RECORDINGS_DIR = PROJECT_ROOT / "recordings"

_PLOT_CONFIG = {"displaylogo": False, "scrollZoom": True}


def list_recordings() -> list[str]:
    """Return the sorted list of ``.wav`` files in the recordings directory."""
    if not RECORDINGS_DIR.is_dir():
        return []
    return sorted(
        f.name for f in RECORDINGS_DIR.iterdir() if f.suffix.lower() == ".wav"
    )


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


def combine_frequency_bins(
    freqs: np.ndarray, magnitude: np.ndarray, bins: int
) -> tuple[np.ndarray, np.ndarray]:
    """Average every ``bins`` adjacent FFT bins into one plotted point."""
    if bins <= 1 or freqs.size == 0:
        return freqs, magnitude
    starts = np.arange(0, freqs.size, bins)
    counts = np.diff(np.append(starts, freqs.size))
    combined_freqs = np.add.reduceat(freqs, starts) / counts
    combined_magnitude = np.add.reduceat(magnitude, starts) / counts
    return combined_freqs, combined_magnitude


@st.cache_data
def _load_spectrum(name: str) -> tuple[int, np.ndarray, np.ndarray]:
    """Load a recording and compute its spectrum, cached across reruns."""
    sample_rate, signal = load_wave(RECORDINGS_DIR / name)
    freqs, magnitude = spectrum(sample_rate, signal)
    return sample_rate, freqs, magnitude


def _bin_width(
    freqs: np.ndarray, sample_rate: int, *, normalized: bool = False
) -> float:
    """Return the frequency width of a plotted bin."""
    if freqs.size > 1:
        return float(freqs[1] - freqs[0])
    return 1.0 if normalized else float(sample_rate / 2)


def _spectrum_trace(
    name: str,
    sample_rate: int,
    freqs: np.ndarray,
    magnitude: np.ndarray,
    *,
    showlegend: bool = False,
    opacity: float = 1.0,
    normalized: bool = False,
) -> go.Bar:
    """Build the Plotly bin-plot trace for one spectrum."""
    if normalized:
        hovertemplate = (
            f"<b>{name}</b><br>%{{x:.4f}} × Nyquist<br>%{{y:.6f}}<extra></extra>"
        )
    else:
        hovertemplate = f"<b>{name}</b><br>%{{x:.2f}} Hz<br>%{{y:.6f}}<extra></extra>"
    return go.Bar(
        x=freqs,
        y=magnitude,
        width=_bin_width(freqs, sample_rate, normalized=normalized),
        name=name,
        marker={"line": {"width": 0}, "opacity": opacity},
        showlegend=showlegend,
        hovertemplate=hovertemplate,
    )


def _build_spectrum_figure(
    datasets: list[tuple[str, int, np.ndarray, np.ndarray]],
    *,
    overlay: bool = False,
    normalize_frequencies: bool = False,
) -> go.Figure:
    """Build a Plotly figure with one spectrum subplot per dataset."""
    x_title = (
        "Normalized frequency (fraction of Nyquist)"
        if normalize_frequencies
        else "Frequency [Hz]"
    )
    if len(datasets) == 1 or overlay:
        multiple = len(datasets) > 1
        traces = [
            _spectrum_trace(
                name,
                sample_rate,
                freqs,
                magnitude,
                showlegend=multiple,
                opacity=0.65 if multiple else 1.0,
                normalized=normalize_frequencies,
            )
            for name, sample_rate, freqs, magnitude in datasets
        ]
        fig = go.Figure(traces)
        max_freq = (
            1.0
            if normalize_frequencies
            else max(sample_rate / 2 for _, sample_rate, *_ in datasets)
        )
        title_names = " vs ".join(name for name, *_ in datasets)
        fig.update_layout(
            height=480,
            margin={"l": 70, "r": 25, "t": 70, "b": 70},
            template="plotly_white",
            hovermode="closest",
            dragmode="zoom",
            barmode="overlay",
            title={
                "text": f"Frequency Spectrum (FFT) — {title_names}",
                "x": 0.5,
                "xanchor": "center",
            },
        )
        fig.update_xaxes(
            title_text=x_title,
            range=[0, max_freq],
            showgrid=True,
            gridcolor="rgba(0,0,0,0.12)",
            zeroline=False,
        )
        fig.update_yaxes(
            title_text="Magnitude",
            showgrid=True,
            gridcolor="rgba(0,0,0,0.12)",
            zeroline=False,
        )
        return fig

    n_rows = len(datasets)
    fig = make_subplots(
        rows=n_rows,
        cols=1,
        shared_xaxes=True,
        subplot_titles=[name for name, *_ in datasets],
        vertical_spacing=0.12,
    )
    for row, (name, sample_rate, freqs, magnitude) in enumerate(datasets, start=1):
        fig.add_trace(
            _spectrum_trace(
                name,
                sample_rate,
                freqs,
                magnitude,
                normalized=normalize_frequencies,
            ),
            row=row,
            col=1,
        )

    max_freq = (
        1.0
        if normalize_frequencies
        else max(sample_rate / 2 for _, sample_rate, *_ in datasets)
    )
    fig.update_layout(
        height=max(450, 260 * n_rows + 120),
        margin={"l": 70, "r": 25, "t": 70, "b": 75},
        template="plotly_white",
        hovermode="closest",
        dragmode="zoom",
    )
    fig.update_xaxes(
        range=[0, max_freq],
        showgrid=True,
        gridcolor="rgba(0,0,0,0.12)",
        zeroline=False,
    )
    fig.update_xaxes(title_text=x_title, row=n_rows, col=1)
    fig.update_yaxes(
        title_text="Magnitude",
        showgrid=True,
        gridcolor="rgba(0,0,0,0.12)",
        zeroline=False,
    )
    return fig


def _point_record(point: dict[str, Any]) -> dict[str, Any]:
    """Keep only the fields needed to describe a selected point."""
    return {
        "x": float(point["x"]),
        "y": float(point["y"]),
        "curve_number": point.get("curve_number"),
    }


def _same_point(a: dict[str, Any], b: dict[str, Any]) -> bool:
    """Return whether two point records refer to the same data point."""
    return (
        a["x"] == b["x"]
        and a["y"] == b["y"]
        and a.get("curve_number") == b.get("curve_number")
    )


def _update_clicks(points: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Accumulate two separate clicks into a two-point selection."""
    clicks: list[dict[str, Any]] = st.session_state.get("clicks", [])
    event_points = [_point_record(point) for point in points]

    if len(event_points) >= 2:
        clicks = event_points[:2]
    elif len(event_points) == 1:
        current = event_points[0]
        if not clicks:
            clicks = [current]
        elif len(clicks) == 1:
            if not _same_point(current, clicks[0]):
                clicks = [clicks[0], current]
        elif not _same_point(current, clicks[1]):
            clicks = [current]
    else:
        clicks = []

    st.session_state["clicks"] = clicks
    return clicks


def _show_selection(
    points: list[dict[str, Any]],
    datasets: list[tuple[str, int, np.ndarray, np.ndarray]],
    *,
    normalized: bool = False,
) -> None:
    """Display the selected points in Streamlit and print them to the terminal."""
    if not points:
        st.info("Click two bars on the spectrum to read their values.")
        st.session_state["last_selection"] = None
        return

    frequency_label = "Normalized frequency" if normalized else "Frequency [Hz]"
    separation_label = (
        "Normalized frequency separation" if normalized else "Frequency separation"
    )

    def format_frequency(value: float) -> str:
        return f"{value:.4f} × Nyquist" if normalized else f"{value:.2f}"

    ordered = sorted(points, key=lambda point: float(point["x"]))
    raw: list[tuple[float, float, str]] = []
    rows: list[dict[str, str | int]] = []
    for index, point in enumerate(ordered, start=1):
        freq = float(point["x"])
        mag = float(point["y"])
        curve_number = point.get("curve_number")
        recording = ""
        if isinstance(curve_number, int) and 0 <= curve_number < len(datasets):
            recording = datasets[curve_number][0]
        raw.append((freq, mag, recording))
        rows.append(
            {
                "Bin": index,
                "Recording": recording,
                frequency_label: format_frequency(freq),
                "Magnitude": f"{mag:.6f}",
            }
        )

    st.subheader("Selected bins")
    st.table(rows, alt="Selected spectrum bins with frequency and magnitude")

    if len(raw) == 1:
        st.info("First bin selected. Click one more bar to see both values.")
    elif len(raw) >= 2:
        separation = raw[-1][0] - raw[0][0]
        st.metric(separation_label, format_frequency(separation))

    signature = tuple(raw)
    if st.session_state.get("last_selection") != signature:
        st.session_state["last_selection"] = signature
        print("Selected bins:")
        for index, (freq, mag, recording) in enumerate(raw, start=1):
            suffix = f" ({recording})" if recording else ""
            print(
                f"  Bin {index}{suffix}: {format_frequency(freq)}   magnitude {mag:.6f}"
            )
        if len(raw) >= 2:
            print(f"  {separation_label}: {format_frequency(raw[-1][0] - raw[0][0])}")


def main() -> None:
    st.set_page_config(page_title="Fourier Made Easy — FFT", layout="wide")
    st.title("FFT Spectrum")

    recordings = list_recordings()
    if not recordings:
        st.error(f"No .wav files found in {RECORDINGS_DIR}.")
        return

    if "chart_version" not in st.session_state:
        st.session_state.chart_version = 0

    with st.sidebar:
        st.header("Recording")
        superimpose = st.checkbox(
            "Superimpose two files",
            key="superimpose",
            disabled=len(recordings) < 2,
        )
        if superimpose:
            first = st.selectbox(
                "First WAV file",
                recordings,
                key="overlay_first",
            )
            second = st.selectbox(
                "Second WAV file",
                recordings,
                index=1 if len(recordings) > 1 else 0,
                key="overlay_second",
            )
            normalize = st.checkbox(
                "Normalize frequencies",
                key="normalize_frequencies",
                help=(
                    "Scale each file's frequency axis to its own Nyquist "
                    "frequency (0–1) so peaks align when comparing files."
                ),
            )
            names = [first, second]
            overlay = True
        else:
            choice = st.selectbox(
                "Choose a WAV file",
                [*recordings, "All recordings"],
                key="recording",
            )
            names = recordings if choice == "All recordings" else [choice]
            overlay = False
            normalize = False
        bins = int(
            st.number_input(
                "Combine frequency bins (n)",
                min_value=1,
                value=64,
                step=1,
                key="combine_bins",
                help=(
                    "Average every n adjacent FFT bins into one plotted bar. "
                    "Use 1 to show the raw FFT bins."
                ),
            )
        )
        if st.button("Clear selection", key="clear_selection"):
            st.session_state.chart_version += 1
            st.session_state["clicks"] = []
            st.session_state["last_selection"] = None
            st.rerun()

    selection_context = (tuple(names), overlay, normalize, bins)
    if st.session_state.get("selection_context") != selection_context:
        st.session_state.selection_context = selection_context
        st.session_state.chart_version += 1
        st.session_state["clicks"] = []
        st.session_state["last_selection"] = None

    datasets: list[tuple[str, int, np.ndarray, np.ndarray]] = []
    for name in names:
        sample_rate, freqs, magnitude = _load_spectrum(name)
        freqs, magnitude = combine_frequency_bins(freqs, magnitude, bins)
        if normalize:
            freqs = freqs / (sample_rate / 2)
        datasets.append((name, sample_rate, freqs, magnitude))

    fig = _build_spectrum_figure(
        datasets,
        overlay=overlay,
        normalize_frequencies=normalize,
    )
    if normalize:
        st.caption("Frequencies are normalized to each file's Nyquist frequency.")
    if bins > 1:
        st.caption(f"Averaging every {bins} adjacent FFT bins per plotted bar.")
    st.caption("Click two bars on the spectrum to inspect their frequencies.")

    if len(datasets) == 1:
        name, sample_rate, *_ = datasets[0]
        chart_alt = f"FFT magnitude spectrum of {name} up to {sample_rate / 2:.0f} Hz"
    elif overlay and normalize:
        chart_alt = (
            f"Superimposed FFT magnitude spectra of {' and '.join(names)} "
            "against normalized frequency up to Nyquist"
        )
    elif overlay:
        max_freq = max(sample_rate / 2 for _, sample_rate, *_ in datasets)
        chart_alt = (
            f"Superimposed FFT magnitude spectra of {' and '.join(names)} "
            f"up to {max_freq:.0f} Hz"
        )
    else:
        max_freq = max(sample_rate / 2 for _, sample_rate, *_ in datasets)
        chart_alt = (
            f"Stacked FFT magnitude spectra for {len(datasets)} recordings "
            f"up to {max_freq:.0f} Hz"
        )

    chart_key = f"fft_chart_{st.session_state.chart_version}"
    event = st.plotly_chart(
        fig,
        key=chart_key,
        on_select="rerun",
        selection_mode="points",
        config=_PLOT_CONFIG,
        width="stretch",
        alt=chart_alt,
    )
    clicks = _update_clicks(list(event.selection.points))
    _show_selection(clicks, datasets, normalized=normalize)


if __name__ == "__main__":
    main()
