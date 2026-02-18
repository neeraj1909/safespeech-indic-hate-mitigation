# Hate Zip Alignment Validation

## Commands
- `uv run ruff format .`
- `uv run ruff check --fix .`
- `python3 -m compileall src scripts`
- `timeout 60 uv run pytest -m unit --no-cov`
- `timeout 120 uv run pytest -m integration --no-cov`
- `uv run python3 scripts/run_pipeline.py --help`
- `uv run python3 scripts/evaluate.py --help`

## Results
- `ruff format`: passed (`1 file reformatted, 27 files left unchanged`).
- `ruff check --fix`: passed after renaming non-compliant local variables in `src/safespeech/training/metrics.py`.
- `compileall`: passed.
- unit tests: passed (`26 passed, 3 deselected`).
- integration tests: passed (`3 passed, 26 deselected`).
- pipeline help: passed.
- evaluate help: passed.

## Notes
- Import placement scan across `src` and `scripts` completed; local in-function imports removed from touched production files.
- Checkpoint strategy applied with dedicated `model_checkpoints/` folder and gitignore entries.
