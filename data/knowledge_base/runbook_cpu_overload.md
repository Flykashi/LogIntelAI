# Runbook: CPU Overload

## Symptoms
- "CPU usage at 98% on host web-04", "Load average 35.2 on node-021", "CPU quota exceeded, throttling applied".
- Slow responses, request queues growing, and timeouts.

## Likely causes
- Traffic spike or a retry storm multiplying requests.
- An inefficient query, regular expression or loop introduced by a recent release.
- A runaway background job or infinite loop.
- Too few instances after a scale-in event, or noisy neighbours on shared hosts.

## Diagnosis steps
- Identify which process consumes CPU and whether it is user code, garbage collection or the kernel.
- Compare request rate with the CPU curve to separate load growth from inefficiency.
- Check for recent deployments, cron jobs, and batch runs at the onset time.
- Look for repeated timeout and retry messages that suggest a retry storm.

## Remediation steps
- Scale out instances or raise CPU limits to relieve immediate pressure (requires approval).
- Stop or reschedule the runaway batch job.
- Roll back the release if the regression began with a deployment.
- Add rate limiting and backoff to stop retry storms.
- Profile the hot code path and optimise it.

## Verification
- CPU and load average fall below 70 percent at normal traffic.
- Request latency and queue depth return to baseline.
