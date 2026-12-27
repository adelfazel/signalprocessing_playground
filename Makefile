install:
	uv sync

check:
	uv run ruff format --check
	uv run ruff check
	uv run mypy

record:
	uv run scripts/record.py

record_and_analyze:
	uv run streamlit run scripts/record_and_analyze.py

show_ft:
	uv run streamlit run scripts/plotfft.py

show_time_domain:
	uv run scripts/plottimedomain.py

show_spectrogram:
	uv run scripts/plotspectrogram.py