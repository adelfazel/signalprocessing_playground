"""Interactive FFT spectrum viewer built with Streamlit and Plotly.

Run with:
    streamlit run scripts/plotfft.py

Choose a recording in the sidebar, click two points on the spectrum, and the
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


@st.cache_data
def _load_spectrum(name: str) -> tuple[int, np.ndarray, np.ndarray]:
    """Load a recording and compute its spectrum, cached across reruns."""
    sample_rate, signal = load_wave(RECORDINGS_DIR / name)
    freqs, magnitude = spectrum(sample_rate, signal)
    return sample_rate, freqs, magnitude


def _spectrum_trace(
    name: str, freqs: np.ndarray, magnitude: np.ndarray
) -> go.Scattergl:
    """Build the Plotly trace for one spectrum."""
    return go.Scattergl(
        x=freqs,
        y=magnitude,
        mode="lines+markers",
        name=name,
        line={"width": 1},
        # Markers are needed for point selection; keep them invisible.
        marker={"size": 0},
        showlegend=False,
        hovertemplate=(f"<b>{name}</b><br>%{{x:.2f}} Hz<br>%{{y:.6f}}<extra></extra>"),
    )


def _build_spectrum_figure(
    datasets: list[tuple[str, int, np.ndarray, np.ndarray]],
) -> go.Figure:
    """Build a Plotly figure with one spectrum subplot per dataset."""
    if len(datasets) == 1:
        name, sample_rate, freqs, magnitude = datasets[0]
        fig = go.Figure(_spectrum_trace(name, freqs, magnitude))
        fig.update_layout(
            height=480,
            margin={"l": 70, "r": 25, "t": 70, "b": 70},
            template="plotly_white",
            hovermode="closest",
            dragmode="zoom",
            title={
                "text": f"Frequency Spectrum (FFT) — {name}",
                "x": 0.5,
                "xanchor": "center",
            },
        )
        fig.update_xaxes(
            title_text="Frequency [Hz]",
            range=[0, sample_rate / 2],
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
    for row, (name, _sample_rate, freqs, magnitude) in enumerate(datasets, start=1):
        fig.add_trace(_spectrum_trace(name, freqs, magnitude), row=row, col=1)

    max_freq = max(sample_rate / 2 for _, sample_rate, *_ in datasets)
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
    fig.update_xaxes(title_text="Frequency [Hz]", row=n_rows, col=1)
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
) -> None:
    """Display the selected points in Streamlit and print them to the terminal."""
    if not points:
        st.info("Click two points on the spectrum to read their values.")
        st.session_state["last_selection"] = None
        return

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
                "Point": index,
                "Recording": recording,
                "Frequency [Hz]": f"{freq:.2f}",
                "Magnitude": f"{mag:.6f}",
            }
        )

    st.subheader("Selected points")
    st.table(rows)

    if len(raw) == 1:
        st.info("First point selected. Click one more point to see both values.")
    elif len(raw) >= 2:
        separation = raw[-1][0] - raw[0][0]
        st.metric("Frequency separation", f"{separation:.2f} Hz")

    signature = tuple(raw)
    if st.session_state.get("last_selection") != signature:
        st.session_state["last_selection"] = signature
        print("Selected points:")
        for index, (freq, mag, recording) in enumerate(raw, start=1):
            suffix = f" ({recording})" if recording else ""
            print(f"  Point {index}{suffix}: {freq:.2f} Hz   magnitude {mag:.6f}")
        if len(raw) >= 2:
            print(f"  Frequency separation: {raw[-1][0] - raw[0][0]:.2f} Hz")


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
        choice = st.selectbox("Choose a WAV file", [*recordings, "All recordings"])
        if st.button("Clear selection"):
            st.session_state.chart_version += 1
            st.session_state["clicks"] = []
            st.session_state["last_selection"] = None
            st.rerun()

    if st.session_state.get("last_choice") != choice:
        st.session_state.last_choice = choice
        st.session_state.chart_version += 1
        st.session_state["clicks"] = []
        st.session_state["last_selection"] = None

    names = recordings if choice == "All recordings" else [choice]
    datasets: list[tuple[str, int, np.ndarray, np.ndarray]] = []
    for name in names:
        sample_rate, freqs, magnitude = _load_spectrum(name)
        datasets.append((name, sample_rate, freqs, magnitude))

    fig = _build_spectrum_figure(datasets)
    st.caption("Click two points on the spectrum to inspect their frequencies.")
    chart_key = f"fft_chart_{st.session_state.chart_version}"
    event = st.plotly_chart(
        fig,
        key=chart_key,
        on_select="rerun",
        selection_mode="points",
        config=_PLOT_CONFIG,
        width="stretch",
    )
    clicks = _update_clicks(list(event.selection.points))
    _show_selection(clicks, datasets)


if __name__ == "__main__":
    main()
