# Runbook: Network Timeouts

## Symptoms
- "Connection to inventory-service timed out after 30000ms", "Read timeout from orders-db", "DNS resolution failed for host", "connection reset by peer", "TLS handshake failed".

## Likely causes
- The remote service is overloaded or hung and does not answer in time.
- Packet loss, saturated links or firewall/security-group changes.
- DNS failures or stale DNS records pointing to retired hosts.
- Timeout values configured lower than the real latency of the dependency.
- Exhausted connection pools causing requests to wait.

## Diagnosis steps
- Determine which destination and which source hosts are affected; a single destination points to that service, many destinations point to the network.
- Check for DNS resolution errors at the same time.
- Compare timeout durations with typical latency for the dependency.
- Check for recent firewall, routing or certificate changes.

## Remediation steps
- Restore or scale the unhealthy destination service.
- Fix DNS records or flush stale caches.
- Revert recent network policy changes after review.
- Tune timeouts and add retries with exponential backoff and jitter.
- Add a circuit breaker so callers fail fast instead of piling up.

## Verification
- Calls to the destination succeed within the expected latency.
- No new timeout, DNS or reset errors appear for 15 minutes.
