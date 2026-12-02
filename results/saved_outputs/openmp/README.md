`bugged` refers to runs executed without setting `OMP_WAIT_POLICY=passive`. This causes lower performance (as compiled using `gcc` on my machine) when `Threads = 16`, which is otherwise found to be the optimal value.

By default OpenMP makes idle threads "spin" (busy-wait) for around 3ms after every region, instead of sleeping. When the number of software threads taken by the program equal the number of hardware threads, this creates a problem: any other program that needs the CPU (desktop, background services) has to interrupt one of them. The next parallel region can't finish until that interrupted thread gets its CPU back, and that only happens at a scheduler tick. Delays may last whole milliseconds; passive waiting solves this problem.

Sources:
- https://gcc.gnu.org/onlinedocs/libgomp/GOMP_005fSPINCOUNT.html
- https://gcc.gnu.org/onlinedocs/gcc-5.4.0/libgomp/GOMP_005fSPINCOUNT.html
- https://inbox.sourceware.org/gcc-bugs/bug-109062-4@http.gcc.gnu.org%2Fbugzilla%2F/

