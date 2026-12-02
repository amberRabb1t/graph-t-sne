- `bench.py` runs the program for all scenarios necessary to produce the required plots; it uses a temporary scratch folder and so does not overwrite any output from previous user-initiated runs. It is possible to run subsets of scenarios by following the instructions within the file.
- `plot.py` creates the plots, using the results from `bench.py`.
- `requirements.txt` lists the dependencies needed to run `plot.py` (`bench.py` needs only the standard Python library). In practice, all you really need to do is install `matplotlib`.

As stated within its instructions, make sure to compile the program using the `Makefile` before running `bench.py`.

