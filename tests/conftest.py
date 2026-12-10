"""Windows' time.monotonic() only advances every ~15 ms, so two 'consecutive' timestamps are often
equal and tests that need frame B to be strictly newer than barrier A fail at random. The whole test
session uses the high-resolution clock instead (also at collection, where some tests read it);
flight code is unchanged."""
import time

time.monotonic = time.perf_counter
