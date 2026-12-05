# Runbook: Authentication Failures and Suspicious Logins

## Symptoms
- "Multiple login failures occurred on user 4821 account", "Brute force attack suspected", "Invalid token signature presented", HTTP 401 and 403 responses at high volume.

## Likely causes
- Credential stuffing or brute-force attack from one or many IP addresses.
- Expired or rotated signing keys, tokens or certificates causing legitimate users to fail.
- Clock skew between services invalidating time-limited tokens.
- A misconfigured client sending wrong credentials repeatedly.

## Diagnosis steps
- Group failures by source IP, user and endpoint; many users from one IP suggests an attack, one user from many IPs suggests targeted guessing.
- Check whether failures began at a key rotation, certificate renewal or deployment.
- Compare server clocks if tokens are rejected as expired or not yet valid.
- Check whether any attempts eventually succeeded.

## Remediation steps
- Block or rate-limit abusive IP addresses and enable account lockout thresholds.
- Force a password reset and revoke active sessions for any account with suspicious successful logins.
- Restore the correct signing key or synchronise clocks if legitimate users are affected.
- Enable multi-factor authentication for exposed accounts.
- Notify the security team and preserve logs for review.

## Verification
- Failed-login volume returns to baseline and blocked IPs stop reaching the application.
- Legitimate users authenticate successfully with valid tokens.
