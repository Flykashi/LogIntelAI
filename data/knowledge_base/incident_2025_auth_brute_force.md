# Historical Incident: Credential Stuffing on the Login Endpoint (sample, human-reviewed)

Summary: auth-service logged hundreds of "Multiple login failures" and "Brute force attack suspected" messages from a small set of IP addresses, with HTTP 401 and 429 responses on /login.

Confirmed root cause: automated credential stuffing using leaked passwords from another site.

Resolution: offending IP ranges were blocked, rate limiting was tightened, affected accounts were forced to reset passwords and multi-factor authentication was enabled.
