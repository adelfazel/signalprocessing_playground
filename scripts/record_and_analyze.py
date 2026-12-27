"""Record or select audio, plot its waveform, and inspect its FFT spectrum.

Streamlit page combining microphone recording, time-domain plotting, and the
FFT viewer features from ``plotfft.py``: local file selection, superimposing
multiple files, y-axis magnitude normalization, bin combining, band-pass
filtering, saving filtered WAV files, and click-to-inspect spectrum bins.

Run with:
    streamlit run scripts/record_and_analyze.py
"""

from __future__ import annotations

import hashlib
import io
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots
from scipy.io import wavfile

from scripts import plotfft

# ``recordings`` lives at the project root, one level above ``scripts``.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
RECORDINGS_DIR = PROJECT_ROOT / "recordings"

SAMPLE_RATE = 44100
_PLOT_CONFIG = {"displaylogo": False, "scrollZoom": True}


@dataclass(frozen=True)
class SourceFile:
    """A WAV file available for analysis, either on disk or uploaded."""

    name: str
    path: Path | None = None
    data: bytes | None = None

    @property
    def identity(self) -> str:
        if self.path is not None:
            return f"path:{self.path}"
        if self.data is not None:
            return f"upload:{hashlib.sha256(self.data).hexdigest()}"
        return f"empty:{self.name}"


def decode_wave(data: bytes) -> tuple[int, np.ndarray]:
    """Decode WAV bytes and return (sample_rate, mono signal)."""
    sample_rate, signal = wavfile.read(io.BytesIO(data))
    if signal.ndim > 1:
        signal = signal.mean(axis=1)  # mix stereo down to mono
    return int(sample_rate), signal.astype(np.float64)


def save_recording_bytes(data: bytes, recordings_dir: Path = RECORDINGS_DIR) -> Path:
    """Save recorded WAV bytes as a timestamped file and return its path."""
    recordings_dir.mkdir(parents=True, exist_ok=True)
    filename = datetime.now().strftime("%Y%m%d_%H%M%S") + ".wav"
    output_path = recordings_dir / filename
    index = 2
    while output_path.exists():
        output_path = recordings_dir / f"{Path(filename).stem}_{index}.wav"
        index += 1
    output_path.write_bytes(data)
    return output_path


@st.cache_data
def _load_source(
    path_str: str | None,
    data: bytes | None,
    low_hz: float | None = None,
    high_hz: float | None = None,
    order: int = 4,
) -> tuple[int, np.ndarray]:
    """Load a source, optionally applying a band-pass filter."""
    if path_str is not None:
        sample_rate, signal = plotfft.load_wave(Path(path_str))
    else:
        assert data is not None
        sample_rate, signal = decode_wave(data)
    if low_hz is not None and high_hz is not None:
        signal = plotfft.bandpass_filter(signal, sample_rate, low_hz, high_hz, order)
    return sample_rate, signal


def load_source(
    source: SourceFile,
    *,
    low_hz: float | None = None,
    high_hz: float | None = None,
    order: int = 4,
) -> tuple[int, np.ndarray]:
    """Load a :class:`SourceFile`, optionally band-pass filtered."""
    path_str = str(source.path) if source.path is not None else None
    return _load_source(path_str, source.data, low_hz, high_hz, order)


def save_filtered_source(
    path: Path, sample_rate: int, filtered: np.ndarray, source: SourceFile
) -> None:
    """Write a filtered signal using the source's original sample format."""
    if source.path is not None:
        plotfft.save_wave(path, sample_rate, filtered, source=source.path)
        return
    assert source.data is not None
    _, raw = wavfile.read(io.BytesIO(source.data))
    if np.issubdtype(raw.dtype, np.integer):
        info = np.iinfo(raw.dtype)
        output = np.clip(np.rint(filtered), info.min, info.max).astype(raw.dtype)
    else:
        output = filtered.astype(np.float32)
    wavfile.write(path, sample_rate, output)


def build_time_figure(
    datasets: list[tuple[str, int, np.ndarray]],
) -> go.Figure:
    """Build a Plotly figure with time-domain waveform subplots."""
    n_rows = len(datasets)
    if n_rows == 1:
        name, sample_rate, signal = datasets[0]
        time = np.arange(signal.shape[0]) / sample_rate
        fig = go.Figure(
            go.Scattergl(
                x=time,
                y=signal,
                mode="lines",
                name=name,
                line={"width": 0.8, "color": "#1f77b4"},
                hovertemplate=("%{x:.4f} s<br>Amplitude %{y:.6f}<extra></extra>"),
            )
        )
        fig.update_layout(title={"text": f"Time Domain — {name}", "x": 0.5})
        fig.update_xaxes(title_text="Time [s]")
        fig.update_yaxes(title_text="Amplitude")
    else:
        fig = make_subplots(
            rows=n_rows,
            cols=1,
            shared_xaxes=True,
            subplot_titles=[name for name, *_ in datasets],
            vertical_spacing=0.08,
        )
        for row, (name, sample_rate, signal) in enumerate(datasets, start=1):
            time = np.arange(signal.shape[0]) / sample_rate
            fig.add_trace(
                go.Scattergl(
                    x=time,
                    y=signal,
                    mode="lines",
                    name=name,
                    line={"width": 0.8, "color": "#1f77b4"},
                    hovertemplate=(
                        f"<b>{name}</b><br>%{{x:.4f}} s"
                        "<br>Amplitude %{y:.6f}<extra></extra>"
                    ),
                ),
                row=row,
                col=1,
            )
        fig.update_layout(
            height=max(450, 260 * n_rows + 120),
            title={"text": "Time Domain", "x": 0.5},
        )
        fig.update_xaxes(title_text="Time [s]", row=n_rows, col=1)
        fig.update_yaxes(title_text="Amplitude")

    fig.update_layout(
        height=fig.layout.height or 420,
        margin={"l": 70, "r": 25, "t": 70, "b": 60},
        template="plotly_white",
        hovermode="closest",
        dragmode="zoom",
    )
    fig.update_xaxes(
        showgrid=True,
        gridcolor="rgba(0,0,0,0.12)",
        zeroline=False,
    )
    fig.update_yaxes(
        showgrid=True,
        gridcolor="rgba(0,0,0,0.12)",
        zeroline=False,
    )
    return fig


def _choose_sources(
    available: list[str],
    *,
    key_prefix: str,
    all_label: str,
) -> tuple[list[str], bool, bool]:
    """Render file selection controls and return (names, overlay, normalize)."""
    superimpose = st.checkbox(
        "Superimpose files",
        key=f"{key_prefix}_superimpose",
        disabled=len(available) < 2,
    )
    if superimpose:
        selected = st.multiselect(
            "WAV files to superimpose",
            available,
            default=available[:2],
            key=f"{key_prefix}_superimpose_files",
            help="Select two or more files to overlay their spectra.",
        )
        normalize_magnitude = st.checkbox(
            "Normalize magnitude (y-axis)",
            key=f"{key_prefix}_normalize_magnitude",
            help=(
                "Scale each file's magnitude to 0–1 on the y-axis so "
                "spectra can be compared; the frequency axis stays in Hz."
            ),
        )
        if len(selected) < 2:
            st.warning("Select at least two files to superimpose.")
        return selected, True, normalize_magnitude

    choice = st.selectbox(
        "Choose a WAV file",
        [*available, all_label],
        key=f"{key_prefix}_recording",
    )
    names = available if choice == all_label else [choice]
    return names, False, False


def main() -> None:
    st.set_page_config(
        page_title="Fourier Made Easy — Record & Analyze",
        layout="wide",
    )
    st.title("Record & Analyze")

    if "chart_version" not in st.session_state:
        st.session_state.chart_version = 0

    sources: dict[str, SourceFile] = {}
    names: list[str] = []
    overlay = False
    normalize_magnitude = False
    recorded_bytes: bytes | None = None
    saved_recording: Path | None = None

    with st.sidebar:
        st.header("Audio source")
        source_mode = st.radio(
            "Choose a source",
            ["Record microphone", "Recordings folder", "Upload local file"],
            key="source_mode",
        )

        if source_mode == "Record microphone":
            st.caption("Click the microphone button to start and stop recording.")
            recording = st.audio_input(
                "Record sound",
                sample_rate=SAMPLE_RATE,
                key="recorder",
            )
            if recording is not None:
                recorded_bytes = recording.getvalue()
                digest = hashlib.sha256(recorded_bytes).hexdigest()
                if st.session_state.get("saved_digest") == digest:
                    saved_recording = Path(st.session_state["saved_path"])
                else:
                    saved_recording = save_recording_bytes(recorded_bytes)
                    st.session_state["saved_digest"] = digest
                    st.session_state["saved_path"] = str(saved_recording)
                name = saved_recording.name
                sources[name] = SourceFile(
                    name=name,
                    path=saved_recording,
                    data=recorded_bytes,
                )
                names = [name]
            else:
                st.info("No recording yet. Use the record button to capture sound.")

        elif source_mode == "Recordings folder":
            recordings = plotfft.list_recordings()
            if recordings:
                for name in recordings:
                    sources[name] = SourceFile(
                        name=name,
                        path=RECORDINGS_DIR / name,
                    )
                chosen, overlay, normalize_magnitude = _choose_sources(
                    recordings,
                    key_prefix="folder",
                    all_label="All recordings",
                )
                names = chosen
            else:
                st.warning(f"No .wav files found in {RECORDINGS_DIR}.")

        else:
            uploads = st.file_uploader(
                "Choose local WAV file(s)",
                type=["wav"],
                accept_multiple_files=True,
                key="local_uploads",
            )
            if uploads:
                upload_names: list[str] = []
                for upload in uploads:
                    name = upload.name
                    if name in sources:
                        stem = Path(name).stem
                        suffix = Path(name).suffix
                        index = 2
                        while f"{stem}_{index}{suffix}" in sources:
                            index += 1
                        name = f"{stem}_{index}{suffix}"
                    sources[name] = SourceFile(name=name, data=upload.getvalue())
                    upload_names.append(name)
                chosen, overlay, normalize_magnitude = _choose_sources(
                    upload_names,
                    key_prefix="upload",
                    all_label="All uploaded files",
                )
                names = chosen
            else:
                st.info("Upload one or more local WAV files to analyze them.")

        sample_rates = [
            load_source(sources[name])[0] for name in names if name in sources
        ]
        max_cutoff = min(sample_rates) / 2 if sample_rates else 0.0

        apply_filter = False
        low_hz: float | None = None
        high_hz: float | None = None
        filter_order = 4
        bins = 1
        if names and max_cutoff > 0:
            st.header("Band-pass filter")
            apply_filter = st.checkbox(
                "Apply band-pass filter",
                key="apply_bandpass",
                help="Filter the signal before plotting its waveform and FFT.",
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
                        source = sources[name]
                        sample_rate, filtered = load_source(
                            source,
                            low_hz=low_hz,
                            high_hz=high_hz,
                            order=filter_order,
                        )
                        output_path = plotfft._filtered_output_path(
                            source.name, low_hz, high_hz
                        )
                        save_filtered_source(output_path, sample_rate, filtered, source)
                        saved.append(output_path.name)
                    st.success("Saved: " + ", ".join(saved))

            bins = int(
                st.number_input(
                    "Combine frequency bins (n)",
                    min_value=1,
                    value=64,
                    step=1,
                    key="combine_bins",
                    help=(
                        "Average every n adjacent FFT bins into one plotted "
                        "bar. Use 1 to show the raw FFT bins."
                    ),
                )
            )
            if st.button("Clear selection", key="clear_selection"):
                st.session_state.chart_version += 1
                st.session_state["clicks"] = []
                st.session_state["last_selection"] = None
                st.rerun()

    if not names:
        if not overlay:
            st.info(
                "Record audio, choose a recording from the recordings folder, "
                "or upload a local WAV file to see its time-domain waveform "
                "and FFT spectrum."
            )
        return

    if source_mode == "Record microphone":
        if recorded_bytes is not None:
            st.audio(recorded_bytes, format="audio/wav")
        if saved_recording is not None:
            st.success(f"Saved recording to {saved_recording}")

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

    source_ids = tuple(sources[name].identity for name in names)
    selection_context = (
        source_mode,
        source_ids,
        overlay,
        normalize_magnitude,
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

    time_datasets: list[tuple[str, int, np.ndarray]] = []
    fft_datasets: list[tuple[str, int, np.ndarray, np.ndarray]] = []
    for name in names:
        source = sources[name]
        if apply_filter and low_hz is not None and high_hz is not None:
            sample_rate, signal = load_source(
                source, low_hz=low_hz, high_hz=high_hz, order=filter_order
            )
        else:
            sample_rate, signal = load_source(source)
        time_datasets.append((name, sample_rate, signal))
        freqs, magnitude = plotfft.spectrum(sample_rate, signal)
        freqs, magnitude = plotfft.combine_frequency_bins(freqs, magnitude, bins)
        if normalize_magnitude:
            magnitude = plotfft.normalize_magnitude(magnitude)
        fft_datasets.append((name, sample_rate, freqs, magnitude))

    if source_mode == "Record microphone":
        name, sample_rate, signal = time_datasets[0]
        col1, col2, col3 = st.columns(3)
        col1.metric("Duration", f"{signal.shape[0] / sample_rate:.2f} s")
        col2.metric("Sample rate", f"{sample_rate} Hz")
        col3.metric("Samples", str(signal.shape[0]))

    time_fig = build_time_figure(time_datasets)
    st.plotly_chart(
        time_fig,
        key=f"time_chart_{st.session_state.chart_version}",
        config=_PLOT_CONFIG,
        width="stretch",
    )

    fig = plotfft._build_spectrum_figure(
        fft_datasets,
        overlay=overlay,
        normalize_magnitude=normalize_magnitude,
    )
    if normalize_magnitude:
        st.caption("Magnitudes are normalized to each file's peak (y-axis).")
    if apply_filter and low_hz is not None and high_hz is not None:
        st.caption(
            f"Band-pass filtered between {low_hz:g} Hz and {high_hz:g} Hz "
            f"(order {filter_order}, zero-phase)."
        )
    if bins > 1:
        st.caption(f"Averaging every {bins} adjacent FFT bins per plotted bar.")
    st.caption("Click two bars on the spectrum to inspect their frequencies.")

    if len(fft_datasets) == 1:
        name, sample_rate, *_ = fft_datasets[0]
        chart_alt = f"FFT magnitude spectrum of {name} up to {sample_rate / 2:.0f} Hz"
    elif overlay:
        max_freq = max(sample_rate / 2 for _, sample_rate, *_ in fft_datasets)
        kind = (
            "normalized FFT magnitude spectra"
            if normalize_magnitude
            else "FFT magnitude spectra"
        )
        chart_alt = (
            f"Superimposed {kind} of {' and '.join(names)} up to {max_freq:.0f} Hz"
        )
    else:
        max_freq = max(sample_rate / 2 for _, sample_rate, *_ in fft_datasets)
        chart_alt = (
            f"Stacked FFT magnitude spectra for {len(fft_datasets)} recordings "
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
    clicks = plotfft._update_clicks(list(event.selection.points))
    plotfft._show_selection(
        clicks, fft_datasets, normalize_magnitude=normalize_magnitude
    )


if __name__ == "__main__":
    main()
