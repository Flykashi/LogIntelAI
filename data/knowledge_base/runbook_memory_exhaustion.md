# Runbook: Memory Exhaustion and Out-of-Memory Kills

## Symptoms
- "OOM killer terminated process java pid 4312", "java.lang.OutOfMemoryError: Java heap space", "Memory usage 97% exceeds threshold", "Container reached memory limit".
- Services restart repeatedly, latency rises with long garbage-collection pauses.

## Likely causes
- A memory leak: heap grows steadily until the process is killed.
- Memory limit for the container or JVM heap is too small for current traffic or data size.
- A large request, batch job or unbounded cache loads too much data at once.
- Too many concurrent threads or connections each holding buffers.

## Diagnosis steps
- Check whether memory grows steadily (leak) or jumps with a specific job or request (spike).
- Look at garbage-collection pause and overhead messages before the kill.
- Identify the process that was killed and the time it restarted.
- Correlate with deployments, new features, or increased batch sizes.
- Capture a heap dump when possible and inspect the largest retained objects.

## Remediation steps
- Restart the affected service to restore availability (requires approval); this does not fix a leak.
- Raise the memory limit or heap size temporarily while the root cause is investigated.
- Bound caches, page large queries, and cap batch sizes.
- Fix the leak found in the heap dump and release a patched version.
- Add a memory alert at 80 percent to detect the trend before an OOM kill.

## Verification
- Memory stays flat or sawtooth below 80 percent for several hours.
- No OOM kills or restarts are logged during peak load.
