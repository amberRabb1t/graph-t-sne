In each `.txt` file of the saved outputs, the following format is followed:


1) Each row of results is separated by a repetition of the file's header.

2) The first 3 rows refer to 3 separate runs of `k49_norm_10NN`, the 3 rows after that to `com-Amazon`, and the last 3 to `coPapersDBLP`.

3) As a result of 2), `timings_direct_repulsion.txt` has only 3 rows, for it was run only in the case of `k49_norm_10NN`.

4) All runs use the optimal (as measured for my machine) settings `Threads = 16` and `LeafCapacity = 16`. In addition, `theta = 0.5` as demanded by the instructions.

