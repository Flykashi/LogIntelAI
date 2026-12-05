# Historical Incident: Orders Database Failover (sample, human-reviewed)

Summary: At 02:10 UTC order-service and payment-service logged "Database connection refused: could not connect to postgres-primary:5432" followed by "Connection pool exhausted" and HTTP 503 from api-gateway.

Confirmed root cause: the primary database host ran out of memory and was restarted by the orchestrator; the application pool did not reconnect quickly because retries had no backoff.

Resolution: the database was restored, application pools were restarted after approval, and exponential backoff was added to the connection client. Memory limits on the database host were raised.

Lessons: the earliest error came from the database, not the gateway; the cascade moved database to payment-service to order-service to api-gateway.
