- `report.tex` is the report; `report.pdf` is its build.
- `make_figures.py` makes everything the report shows from the raw runs in `results/saved/proper/` and, for the thread and leaf-capacity sweeps of `k49_norm_10NN` and `coPapersDBLP`, `results/saved/alternate/` (made by `scripts/bench.py`): the figures in `figures/`, the tables in `tables/`, and `tables/numbers.tex`, which holds every number quoted in the text, so that the text cannot drift from the data. It needs the same packages as `scripts/plot.py`.

To rebuild:

```
python3 report/make_figures.py
cd report && latexmk -pdf report.tex
```

