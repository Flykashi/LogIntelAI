# Runbook: Microservice Communication Failures and Cascading Failures

## Symptoms
- "Circuit breaker opened for payment-service after 12 consecutive failures", "gRPC call to inventory-service failed: UNAVAILABLE", "Upstream order-service responded with status code 503".
- Errors appear in several services within minutes of each other.

## Likely causes
- One unhealthy dependency (often a database or a core service) makes its callers fail, which in turn fail their callers (cascade).
- A bad deployment, incompatible API change or schema change between services.
- Retry storms amplifying a small slowdown into an outage.
- Service discovery or load balancer returning dead instances.

## Diagnosis steps
- Order errors by time and find the earliest failing service; that is the leading suspect for the origin.
- Follow trace or request identifiers across services to see where the failure first occurs.
- Compare the service call graph with the failing services to confirm the direction of the cascade.
- Check deployments and API version changes just before the first error.

## Remediation steps
- Fix or restore the origin service first; callers recover afterwards.
- Keep circuit breakers open until the dependency is healthy, then close gradually.
- Roll back an incompatible deployment (requires approval).
- Add bulkheads, timeouts and bounded retries to contain future cascades.

## Verification
- The origin service reports healthy and callers stop logging UNAVAILABLE or 503.
- Circuit breakers return to the closed state and error rates fall to baseline.
