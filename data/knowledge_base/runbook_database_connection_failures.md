# Runbook: Database Connection Failures

## Symptoms
- Log messages such as "Database connection refused: could not connect to postgres-primary:5432", "FATAL: password authentication failed", "too many connections", or "connection pool exhausted".
- Downstream services return HTTP 500/503 and time out while waiting for a database connection.

## Likely causes
- The database process is down, restarting, or failing over, so the port refuses connections.
- The connection pool is exhausted because of a connection leak, slow queries holding connections, or a traffic spike.
- Credentials were rotated or the connection string changed after a deployment.
- Network policy, DNS or security group changes block the database port.
- The server hit max_connections.

## Diagnosis steps
- Check whether the database port is reachable from the application host and whether the database process is running.
- Compare active connections against max_connections and the application pool size.
- Look for long-running or idle-in-transaction sessions that hold connections.
- Check the time of the first failure and correlate it with deployments, credential rotations, or failovers.
- Check replication state if a primary/replica failover may have happened.

## Remediation steps
- Restore database availability first: restart the database service or promote a replica (requires approval from the database owner).
- Terminate leaked or long-running idle sessions after confirming they are not business-critical.
- Increase pool limits or max_connections only after confirming memory headroom on the database host.
- Roll back or correct the connection string or credentials if the failure began right after a configuration change.
- Add a connection timeout and retry with exponential backoff in the client to avoid retry storms.

## Verification
- New connections succeed from every application host.
- Active connections stay well below max_connections for 15 minutes.
- Error rate for HTTP 500/503 on dependent services returns to baseline.
