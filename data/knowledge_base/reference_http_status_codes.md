# Reference: HTTP Status Codes in Application Logs

## Client errors (4xx)
- 400 Bad Request: the server could not parse the request; check the client payload and validation.
- 401 Unauthorized: authentication missing or invalid; check tokens, expiry and clock skew.
- 403 Forbidden: authenticated but not permitted; check roles and policies.
- 404 Not Found: route or resource does not exist; common after an API version change.
- 408 Request Timeout and 429 Too Many Requests: the client was too slow or exceeded a rate limit.

## Server errors (5xx)
- 500 Internal Server Error: unhandled exception in the server.
- 502 Bad Gateway: a proxy received an invalid response from the upstream.
- 503 Service Unavailable: overloaded, starting up or no healthy upstream.
- 504 Gateway Timeout: the proxy timed out waiting for the upstream.

A burst of 5xx responses usually means a dependency failed; see the HTTP 500/503 runbook and the microservice communication runbook.
