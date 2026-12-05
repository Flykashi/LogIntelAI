# Runbook: HTTP 500 and 503 Errors

## Symptoms
- Access logs show status 500 Internal Server Error, 502 Bad Gateway, 503 Service Unavailable or 504 Gateway Timeout.
- Messages such as "Upstream payment-service responded with status code 503", "HTTP 500 Internal Server Error for request /api/v2/orders".

## Likely causes
- 500: an unhandled exception in application code, often after a deployment, or a failing dependency such as the database.
- 503: the service is overloaded, starting up, in maintenance, or all upstream instances are unhealthy.
- 502/504: the reverse proxy cannot reach, or times out waiting for, the backend.
- A circuit breaker is open because a downstream dependency keeps failing.

## Diagnosis steps
- Group errors by endpoint and by upstream service to find the first service that failed.
- Check for exceptions or stack traces logged at the same timestamps as the 500 responses.
- Compare error onset with deployments or configuration changes.
- Check whether dependencies (database, cache, payment provider) logged connection or timeout errors earlier.
- Check instance health and capacity behind the load balancer.

## Remediation steps
- Roll back the most recent deployment if errors started immediately after release (requires approval).
- Fix or restore the failing dependency identified in the earliest error.
- Scale out healthy instances or shed non-critical traffic when 503 is caused by overload.
- Increase proxy timeouts only if the backend is healthy but slow; otherwise fix the slowness.
- Return a graceful degraded response instead of a hard 500 where the business allows.

## Verification
- 5xx rate returns to baseline for 15 minutes.
- Health endpoints return 200 on all instances.
- No new unhandled exceptions are logged for the affected endpoints.
