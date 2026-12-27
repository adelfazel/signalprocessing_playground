# Fourier Made Easy

A small Python playground for recording audio, exploring it in the time and
frequency domains, and finding peaks interactively.

## Requirements

- [uv](https://docs.astral.sh/uv/)
- Python 3.14 (managed by `uv`)

## Setup

```bash
uv sync
```

This installs the project dependencies into `.venv` and also installs the
`dev` dependency group (formatting, type checking, and pre-commit hooks).

To install the pre-commit hook (runs formatting, linting, and type checks on
every commit):

```bash
uv run pre-commit install
```

## Quick start

Record a short clip and then explore it:

```bash
uv run scripts/record.py
uv run streamlit run scripts/plotfft.py
```

Or record and analyze in one step with a Streamlit page:

```bash
uv run streamlit run scripts/record_and_analyze.py
```

The FFT viewer is a Streamlit app: choose a recording (or all recordings) in
the sidebar, optionally combine every n adjacent FFT bins into averaged plotted
bars, then click two bars on the spectrum to read their frequencies and
magnitudes.

The time-domain and spectrogram scripts either accept a WAV filename from
`recordings/` or prompt you to choose one from a numbered list (choose `all` to
plot every recording in one figure).

Example with a specific file (replace with a filename from `recordings/`):

```bash
uv run scripts/plottimedomain.py my_recording.wav
```

Recordings are saved to `recordings/` as timestamped `.wav` files. The
`recordings/` folder and `*.wav` files are git-ignored.

## What each script does

| Script | Purpose |
| --- | --- |
| `scripts/record.py` | Prompts for a duration in seconds, records mono audio from the microphone at 44.1 kHz, and saves it as a timestamped WAV file in `recordings/`. |
| `scripts/record_and_analyze.py` | Streamlit page with a record button plus local WAV selection/upload. Saves recordings to `recordings/` and plots the time-domain waveform and FFT spectrum with the same controls as `plotfft.py` (superimpose, normalize, combine bins, band-pass filter, save filtered WAV, and click-to-inspect bins). |
| `scripts/plottimedomain.py` | Plots the time-domain waveform of one or all recordings and finds the largest-amplitude peaks inside a selected time range. |
| `scripts/plotfft.py` | Streamlit/Plotly app that plots the single-sided FFT amplitude spectrum of one or all recordings and reports the frequency and magnitude of two clicked points. |
| `scripts/plotspectrogram.py` | Plots a spectrogram (magnitude in dB over time and frequency) of one or all recordings and finds 2-D spectrogram peaks inside a selected time range. |
| `scripts/interactive.py` | Shared matplotlib helper that implements two-click x-axis range selection and peak-marker support. |

## Interactive plots

The FFT viewer runs in Streamlit. Enable **Superimpose files** in the
sidebar to select and overlay multiple recordings in one plot, and optionally
enable **Normalize magnitude (y-axis)** to scale each file's magnitudes to
0–1 while keeping the frequency axis in Hz. Set **Combine frequency bins (n)** to average
every n adjacent FFT bins into bars before plotting (1 shows the raw bins).
Enable **Apply band-pass filter** to filter each signal with a zero-phase
Butterworth band-pass filter before its FFT is computed; set the low and high
cutoffs in Hz and the filter order. Use **Save filtered signal as WAV** to write
each filtered recording back to `recordings/` as a new file. Click two bars on
the spectrum and the app
shows a table with each bin's frequency and magnitude, plus the frequency
separation; the same values are printed to the terminal. Use **Clear selection**
in the sidebar to reset the clicks.

The time-domain and spectrogram plotting scripts use matplotlib's interactive
window and two-click range selection:

1. **Click once** on the plot to place a start marker on the x-axis. The point
   is highlighted with a marker, a vertical dashed line, and a value label.
2. **Click a second time** to finish selecting the range. The interval is
   shaded across all stacked subplots, and peaks within that range are marked
   on the plot and printed to the terminal.
3. Click again to clear the previous selection and start a new one.

For stacked "all recordings" plots, the selected range is applied to every
subplot.

## Make targets

```bash
make install            # uv sync
make record             # record audio
make show_time_domain   # plot waveform(s)
make show_ft            # plot FFT spectrum/spectra
make show_spectrogram   # plot spectrogram(s)
make check              # run formatting, linting, and type checks
```

## Development

Code quality tools are configured in `pyproject.toml`:

- **ruff** — formatting and linting
- **mypy** — static type checking (`scripts` is checked, with scipy stubs)
- **pre-commit** — runs the checks automatically on commit

Run all checks manually:

```bash
make check
```
