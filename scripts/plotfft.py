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
from scipy.signal import butter, sosfiltfilt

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


def bandpass_filter(
    signal: np.ndarray,
    sample_rate: int,
    low_hz: float,
    high_hz: float,
    order: int = 4,
) -> np.ndarray:
    """Apply a zero-phase Butterworth band-pass filter to ``signal``."""
    nyquist = sample_rate / 2
    low = low_hz / nyquist
    high = high_hz / nyquist
    sos = butter(order, [low, high], btype="bandpass", output="sos")
    return sosfiltfilt(sos, signal)


def save_wave(
    path: Path, sample_rate: int, signal: np.ndarray, *, source: Path
) -> None:
    """Write ``signal`` to ``path`` as a mono WAV file.

    Integer input recordings are written back using their original integer
    dtype; floating-point recordings are written as 32-bit float WAV.
    """
    source_dtype = wavfile.read(source)[1].dtype
    if np.issubdtype(source_dtype, np.integer):
        info = np.iinfo(source_dtype)
        output = np.clip(np.rint(signal), info.min, info.max).astype(source_dtype)
    else:
        output = signal.astype(np.float32)
    wavfile.write(path, sample_rate, output)


def _filtered_output_path(name: str, low_hz: float, high_hz: float) -> Path:
    """Return a non-existing path for saving a filtered recording."""
    stem = Path(name).stem
    base = f"{stem}_bandpass_{low_hz:g}-{high_hz:g}Hz"
    path = RECORDINGS_DIR / f"{base}.wav"
    index = 2
    while path.exists():
        path = RECORDINGS_DIR / f"{base}_{index}.wav"
        index += 1
    return path


@st.cache_data
def _load_signal(name: str) -> tuple[int, np.ndarray]:
    """Load a recording, cached across reruns."""
    return load_wave(RECORDINGS_DIR / name)


@st.cache_data
def _load_filtered_signal(
    name: str,
    low_hz: float,
    high_hz: float,
    order: int,
) -> tuple[int, np.ndarray]:
    """Load and band-pass filter a recording, cached across reruns."""
    sample_rate, signal = _load_signal(name)
    filtered = bandpass_filter(signal, sample_rate, low_hz, high_hz, order)
    return sample_rate, filtered


@st.cache_data
def _load_spectrum(
    name: str,
    low_hz: float | None = None,
    high_hz: float | None = None,
    order: int = 4,
) -> tuple[int, np.ndarray, np.ndarray]:
    """Load a recording and compute its spectrum, cached across reruns.

    When ``low_hz`` and ``high_hz`` are provided, the signal is band-pass
    filtered before the FFT is computed.
    """
    if low_hz is not None and high_hz is not None:
        sample_rate, signal = _load_filtered_signal(name, low_hz, high_hz, order)
    else:
        sample_rate, signal = _load_signal(name)
    freqs, magnitude = spectrum(sample_rate, signal)
    return sample_rate, freqs, magnitude


def normalize_magnitude(magnitude: np.ndarray) -> np.ndarray:
    """Scale a spectrum so its largest magnitude becomes 1."""
    peak = float(np.max(magnitude)) if magnitude.size else 0.0
    if peak <= 0:
        return magnitude
    return magnitude / peak


def _bin_width(freqs: np.ndarray, sample_rate: int) -> float:
    """Return the frequency width of a plotted bin."""
    if freqs.size > 1:
        return float(freqs[1] - freqs[0])
    return float(sample_rate / 2)


def _spectrum_trace(
    name: str,
    sample_rate: int,
    freqs: np.ndarray,
    magnitude: np.ndarray,
    *,
    showlegend: bool = False,
    opacity: float = 1.0,
) -> go.Bar:
    """Build the Plotly bin-plot trace for one spectrum."""
    hovertemplate = f"<b>{name}</b><br>%{{x:.2f}} Hz<br>%{{y:.6f}}<extra></extra>"
    return go.Bar(
        x=freqs,
        y=magnitude,
        width=_bin_width(freqs, sample_rate),
        name=name,
        marker={"line": {"width": 0}, "opacity": opacity},
        showlegend=showlegend,
        hovertemplate=hovertemplate,
    )


def _build_spectrum_figure(
    datasets: list[tuple[str, int, np.ndarray, np.ndarray]],
    *,
    overlay: bool = False,
    normalize_magnitude: bool = False,
) -> go.Figure:
    """Build a Plotly figure with one spectrum subplot per dataset."""
    x_title = "Frequency [Hz]"
    y_title = "Normalized magnitude" if normalize_magnitude else "Magnitude"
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
            )
            for name, sample_rate, freqs, magnitude in datasets
        ]
        fig = go.Figure(traces)
        max_freq = max(sample_rate / 2 for _, sample_rate, *_ in datasets)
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
            title_text=y_title,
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
            ),
            row=row,
            col=1,
        )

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
    fig.update_xaxes(title_text=x_title, row=n_rows, col=1)
    fig.update_yaxes(
        title_text=y_title,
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
    normalize_magnitude: bool = False,
) -> None:
    """Display the selected points in Streamlit and print them to the terminal."""
    if not points:
        st.info("Click two bars on the spectrum to read their values.")
        st.session_state["last_selection"] = None
        return

    frequency_label = "Frequency [Hz]"
    separation_label = "Frequency separation"
    magnitude_label = "Normalized magnitude" if normalize_magnitude else "Magnitude"

    def format_frequency(value: float) -> str:
        return f"{value:.2f}"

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
                magnitude_label: f"{mag:.6f}",
            }
        )

    st.subheader("Selected bins")
    st.table(rows, alt="Selected spectrum bins with frequency and magnitude")

    if len(raw) == 1:
        st.info("First bin selected. Click one more bar to see both values.")
    elif len(raw) >= 2:
        separation = raw[-1][0] - raw[0][0]
        st.metric(separation_label, f"{format_frequency(separation)} Hz")

    signature = tuple(raw)
    if st.session_state.get("last_selection") != signature:
        st.session_state["last_selection"] = signature
        print("Selected bins:")
        for index, (freq, mag, recording) in enumerate(raw, start=1):
            suffix = f" ({recording})" if recording else ""
            print(
                f"  Bin {index}{suffix}: {format_frequency(freq)} Hz   "
                f"{magnitude_label.lower()} {mag:.6f}"
            )
        if len(raw) >= 2:
            separation_text = format_frequency(raw[-1][0] - raw[0][0])
            print(f"  {separation_label}: {separation_text} Hz")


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
            "Superimpose files",
            key="superimpose",
            disabled=len(recordings) < 2,
        )
        if superimpose:
            selected = st.multiselect(
                "WAV files to superimpose",
                recordings,
                default=recordings[:2],
                key="superimpose_files",
                help="Select two or more files to overlay their spectra.",
            )
            normalize = st.checkbox(
                "Normalize magnitude (y-axis)",
                key="normalize_magnitude",
                help=(
                    "Scale each file's magnitude to 0–1 on the y-axis so "
                    "spectra can be compared; the frequency axis stays in Hz."
                ),
            )
            if len(selected) < 2:
                st.warning("Select at least two files to superimpose.")
            names = selected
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
        sample_rates = [_load_signal(name)[0] for name in names]
        max_cutoff = min(sample_rates) / 2 if sample_rates else 0.0
        st.header("Band-pass filter")
        apply_filter = st.checkbox(
            "Apply band-pass filter",
            key="apply_bandpass",
            help="Filter the signal before computing its FFT spectrum.",
        )
        if apply_filter:
            default_high = min(3000.0, max_cutoff * 0.8)
            default_low = min(300.0, default_high * 0.5)
            low_hz = float(
                st.number_input(
                    "Low cutoff [Hz]",
                    min_value=0.0,
                    value=default_low,
                    step=10.0,
                    key="bandpass_low_hz",
                )
            )
            high_hz = float(
                st.number_input(
                    "High cutoff [Hz]",
                    min_value=0.0,
                    value=default_high,
                    step=10.0,
                    key="bandpass_high_hz",
                )
            )
            filter_order = int(
                st.number_input(
                    "Filter order",
                    min_value=1,
                    max_value=12,
                    value=4,
                    step=1,
                    key="bandpass_order",
                    help="Butterworth filter order.",
                )
            )
            filter_valid = 0 < low_hz < high_hz < max_cutoff
            if st.button(
                "Save filtered signal as WAV",
                key="save_filtered",
                disabled=not filter_valid,
                help=(
                    "Save the band-pass filtered signal for each selected "
                    "recording into the recordings folder."
                ),
            ):
                saved: list[str] = []
                for name in names:
                    sample_rate, filtered = _load_filtered_signal(
                        name, low_hz, high_hz, filter_order
                    )
                    output_path = _filtered_output_path(name, low_hz, high_hz)
                    save_wave(
                        output_path,
                        sample_rate,
                        filtered,
                        source=RECORDINGS_DIR / name,
                    )
                    saved.append(output_path.name)
                st.success("Saved: " + ", ".join(saved))
        else:
            low_hz = None
            high_hz = None
            filter_order = 4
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

    if not names:
        return

    if apply_filter:
        assert low_hz is not None and high_hz is not None
        if low_hz <= 0:
            st.error("Low cutoff must be greater than 0 Hz.")
            return
        if high_hz <= low_hz:
            st.error("High cutoff must be greater than the low cutoff.")
            return
        if high_hz >= max_cutoff:
            st.error(
                f"High cutoff must be below the Nyquist frequency "
                f"({max_cutoff:.1f} Hz)."
            )
            return

    selection_context = (
        tuple(names),
        overlay,
        normalize,
        bins,
        apply_filter,
        low_hz,
        high_hz,
        filter_order,
    )
    if st.session_state.get("selection_context") != selection_context:
        st.session_state.selection_context = selection_context
        st.session_state.chart_version += 1
        st.session_state["clicks"] = []
        st.session_state["last_selection"] = None

    datasets: list[tuple[str, int, np.ndarray, np.ndarray]] = []
    for name in names:
        if apply_filter and low_hz is not None and high_hz is not None:
            sample_rate, freqs, magnitude = _load_spectrum(
                name, low_hz, high_hz, filter_order
            )
        else:
            sample_rate, freqs, magnitude = _load_spectrum(name)
        freqs, magnitude = combine_frequency_bins(freqs, magnitude, bins)
        if normalize:
            magnitude = normalize_magnitude(magnitude)
        datasets.append((name, sample_rate, freqs, magnitude))

    fig = _build_spectrum_figure(
        datasets,
        overlay=overlay,
        normalize_magnitude=normalize,
    )
    if normalize:
        st.caption("Magnitudes are normalized to each file's peak (y-axis).")
    if apply_filter and low_hz is not None and high_hz is not None:
        st.caption(
            f"Band-pass filtered between {low_hz:g} Hz and {high_hz:g} Hz "
            f"(order {filter_order}, zero-phase)."
        )
    if bins > 1:
        st.caption(f"Averaging every {bins} adjacent FFT bins per plotted bar.")
    st.caption("Click two bars on the spectrum to inspect their frequencies.")

    if len(datasets) == 1:
        name, sample_rate, *_ = datasets[0]
        chart_alt = f"FFT magnitude spectrum of {name} up to {sample_rate / 2:.0f} Hz"
    elif overlay:
        max_freq = max(sample_rate / 2 for _, sample_rate, *_ in datasets)
        kind = (
            "normalized FFT magnitude spectra" if normalize else "FFT magnitude spectra"
        )
        chart_alt = (
            f"Superimposed {kind} of {' and '.join(names)} up to {max_freq:.0f} Hz"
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
    _show_selection(clicks, datasets, normalize_magnitude=normalize)


if __name__ == "__main__":
    main()
