# AML HW4: Who Should Be in the Room

Reproduce the two vector tables offline:

```
pip install numpy pandas scikit-learn pyarrow
python make_vectors.py              # writes stocks.csv and managers.csv
python check_tables.py stocks.csv managers.csv
```

- `make_vectors.py`: builds the 16-d stock and investor vectors (see `design.md`).
- `external.parquet`: SEC EDGAR SIC codes and business-overview text (one pre-cutoff filing per company, with URLs).
- Put the course-supplied `data/` folder next to these files before running (not committed: the handout allows only the two tables and `external.parquet` as data files). `backtest/`: the 2025 backtests used to choose settings.
