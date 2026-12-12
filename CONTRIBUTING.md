# Contributing

Thanks for helping improve Filterha.

## Setup

```bash
pip install -e ".[app,docs,dev]"
pytest -q
ruff check . && ruff format --check .
streamlit run app/streamlit_app.py
```

## Adding a filter

1. Implement it in `filterha/filters/` as a subclass of `BaseFilter` (vectorised `_run`) or
   `RecursiveFilter` (`reset`, `predict`, `correct`, `_output`, optional `_extras`).
2. If it is linear and time-invariant, implement `transfer_function(dt)` returning `(b, a)`.
3. Export it from `filterha/filters/__init__.py`.
4. Add a `FilterSpec` to `filterha/registry.py` with parameter ranges and a docs chapter.
5. Add tests in `tests/` (the parametrised tests pick up new registry entries automatically).
6. Document it in `docs/` and, if it needs figures, add them to `scripts/make_figures.py`.

## Style

- Plain, explicit numpy/scipy; no heavy dependencies in the core package.
- Docstrings state the equation the code implements.
- Every claim in the docs should be checkable by a test or a figure generated from the library.
