`bugged` refers to runs executed without setting `OMP_WAIT_POLICY=passive` when using OpenMP. This causes lower performance (as compiled using `gcc` on my machine) when `Threads = 16`, which was otherwise found to be the optimal value.

By default OpenMP makes idle threads "spin" (busy-wait) for around 3ms after every parallel region, instead of sleeping. When the number of software threads demanded by the program is equal to the number of hardware threads, this creates a problem: any other program that needs the CPU (desktop, background services) has to "bump" (interrupt) one of them. The next parallel region can't finish until that interrupted thread gets its CPU back, and that only happens at a scheduler tick. Delays may last whole milliseconds; passive waiting solves this problem by avoiding the interrupt.

`alternate` are just threads-wise and m-wise (where m is leaf capacity) sweeps for the other two graphs. Default is com-Amazon, struggling to fit all of them in 4 pages [ended up with 5 :(]. Any `.csv` file used for making what's in the report (and more - things not used in the report but shown in the slide presentation, see `plots` subfolders of this directory) is also here. EVERYTHING can be reproduced using the script, by giving it the right input.

Sources:
- https://gcc.gnu.org/onlinedocs/libgomp/GOMP_005fSPINCOUNT.html
- https://gcc.gnu.org/onlinedocs/gcc-5.4.0/libgomp/GOMP_005fSPINCOUNT.html
- https://inbox.sourceware.org/gcc-bugs/bug-109062-4@http.gcc.gnu.org%2Fbugzilla%2F/

