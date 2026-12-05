"""Independent synthetic log dataset generator (NOT derived from the reference repo's dataset).

Every row carries `template_id` so splits can be grouped by template (no near-duplicate leakage).
Usage: python -m training.generate_dataset [--seed 42] [--per-template 40]
"""
from __future__ import annotations

import argparse
import random
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

T = {
 "User Action": [
  "User {u} logged in from {ip}", "User {u} logged out", "Account with ID {n} created by {u}", "{u} updated profile settings for account {n}",
  "User {u} changed password successfully", "{u} exported report {file} to CSV", "User {u} added item {n} to shopping cart",
  "Session started for user {u} on device {dev}", "{u} deleted record {n} from table {tbl}", "User {u} submitted support ticket #{n}",
  "{u} granted role {role} to user {u2}", "User {u} downloaded invoice INV-{n}", "{u} searched for '{q}' in catalog"],
 "HTTP Status": [
  "GET /api/v2/{res}/{n} HTTP/1.1 status: {st} len: {n2} time: {sec}", "POST /v1/{res} returned HTTP {st} in {ms}ms",
  "{ip} - - \"GET /{res}/{n} HTTP/1.1\" {st} {n2}", "Upstream {svc} responded with status code {st}", "HTTP {st} {phrase} for request {path}",
  "Received {st} response from gateway for {method} {path}", "nginx: {ip} \"{method} {path}\" {st} {n2} \"-\" \"curl/7.88\"",
  "Request to {path} completed with RCODE {st} len: {n2} time: {sec}", "API returned {st} {phrase} error for endpoint {path}",
  "Response status {st} on {method} {path} (client {ip})", "{svc} health endpoint returned {st}", "Redirect {st} from {path} to {path2}",
  "Client {ip} received {st} {phrase} while calling {path}"],
 "System Notification": [
  "Backup started at {hh}", "Backup completed successfully.", "System updated to version {ver}", "Disk cleanup completed successfully.",
  "System reboot initiated by user {u}", "File {file} uploaded successfully by user {u}", "Scheduled job {job} completed in {sec}s",
  "Configuration reloaded for service {svc}", "Deployment of {svc} version {ver} finished", "TLS certificate renewed for {host}, valid until {date}",
  "Cache flush completed for region {region}", "Maintenance window opened for {host}", "Autoscaler added {n3} instances to group {svc}"],
 "Security Alert": [
  "IP {ip} blocked due to potential attack", "Multiple login failures occurred on user {n} account", "Unauthorized access attempt to {path} from {ip}",
  "SQL injection pattern detected in request parameter '{q}'", "Brute force attack suspected against account {u}: {n3} failed attempts",
  "Privilege escalation attempt by {u} blocked", "Invalid token signature presented by {ip}", "Port scan detected from {ip} across {n3} ports",
  "Malware signature {hex} found in uploaded file {file}", "API key for client {n} revoked after abnormal usage", "CSRF token mismatch rejected for session {hex}",
  "Login for {u} from unusual location {region} flagged", "Suspicious outbound traffic to {ip} blocked by firewall"],
 "Resource Usage": [
  "CPU usage at {pct}% on host {host}", "Memory usage {pct}% exceeds threshold on {host}", "Disk /var usage at {pct}% on {host}",
  "OOM killer terminated process {proc} pid {n}", "Connection pool exhausted: {n3}/{n3} connections in use for {db}", "Swap usage high: {pct}% on {host}",
  "Thread pool saturated in {svc}: {n3} active, queue {n}", "File descriptor limit reached for process {proc} ({n})", "Network bandwidth saturated on interface eth0 at {pct}%",
  "JVM heap usage {pct}% with GC pause {ms}ms in {svc}", "Inode usage {pct}% on volume {vol}", "Request queue depth {n} exceeds limit for {svc}",
  "Container {svc} reached memory limit {n3}Mi"],
 "System Error": [
  "System crashed due to driver errors when restarting the server {host}", "java.lang.NullPointerException at com.{svc}.handler.process({file}:{n3})",
  "Database connection refused: could not connect to {db}:{port}", "Segmentation fault (core dumped) in process {proc} pid {n}",
  "Kernel panic - not syncing: fatal exception on {host}", "Connection to {svc} timed out after {ms}ms", "Unhandled exception in {svc}: {exc}",
  "Failed to write to disk {dev}: input/output error", "Service {svc} terminated unexpectedly with exit code {n3}",
  "Replication lag detected: replica {host} is {n3}s behind primary", "TLS handshake failed with {svc}: connection reset by peer",
  "Failed to mount volume {vol}: no such device", "Circuit breaker opened for {svc} after {n3} consecutive failures"],
 "Workflow Error": [
  "Escalation rule failed for ticket {n}", "Invoice {n} generation failed: missing customer record", "Task assignment for task {n} could not complete: no eligible assignee",
  "Approval workflow stalled at step {step} for request {n}", "Order {n} stuck in state PENDING_PAYMENT beyond SLA", "Failed to dispatch notification for workflow {hex}",
  "Data pipeline job {job} failed at stage {step}", "Batch import {file} rejected: schema mismatch on column {col}", "Payment reconciliation step failed for batch {n}",
  "Onboarding flow for account {n} halted: identity check incomplete", "Scheduled report {job} skipped due to upstream dependency failure",
  "ETL stage {step} produced zero rows unexpectedly", "Retry limit reached for message {hex} in queue {q}"],
 "Deprecation Warning": [
  "The '{api}' API will be deprecated in version {ver}", "Function {fn}() is deprecated; use {fn2}() instead", "Support for TLS 1.0 is deprecated and will be removed",
  "Legacy endpoint /v1/{res} is deprecated, migrate to /v2/{res}", "Configuration option {opt} is deprecated since {ver}", "Python 3.7 runtime reached end of life; upgrade required",
  "{lib} version {ver} no longer receives security updates and is deprecated", "Using deprecated auth scheme basic; switch to OAuth2",
  "Feature {feat} is scheduled for removal in release {ver}", "Deprecated parameter '{opt}' ignored", "SOAP interface retiring on {date}, plan migration",
  "Class {cls} is deprecated; see migration guide", "Legacy storage driver {drv} will be dropped in the next major version"],
 "Unknown": [
  "Hey bro, chill ya!", "lorem ipsum dolor sit amet {n3}", "asdf test {n3}", "ping", "ok", "debug: x={n3} y={n3}", "TODO remove this later",
  "Hello world from {svc}", "random string {hex}", "-----", "test message please ignore {n3}", "foo bar baz {n3}", "meeting moved to {hh}?"],
}
from training.templates_extra import EXTRA  # noqa: E402
BASE_LEN = {c: len(v) for c, v in T.items()}
for _c, _v in EXTRA.items():
    T[_c] = T[_c] + _v
CAT_WEIGHT = {"User Action": 1.0, "HTTP Status": 1.2, "System Notification": 1.0, "Security Alert": 0.7, "Resource Usage": 0.9,
              "System Error": 1.0, "Workflow Error": 0.8, "Deprecation Warning": 0.5, "Unknown": 0.35}
RARE_LAST = {"Security Alert": 2, "System Error": 2, "Deprecation Warning": 2, "Workflow Error": 1}  # last k templates are rare (8 rows)
SOURCES = ["ModernCRM", "BillingSystem", "AnalyticsEngine", "ModernHR", "ThirdPartyAPI", "LegacyCRM"]
SERVICES = ["auth-service", "order-service", "payment-service", "inventory-service", "api-gateway", "notification-service", "report-service", "search-service"]
LEGACY_CATS = {"Workflow Error", "Deprecation Warning"}


class Slots(dict):
    def __init__(self, rng):
        super().__init__()
        self.rng = rng

    def __missing__(self, k):
        r = self.rng
        gens = {
         "u": lambda: f"User{r.randint(1, 999)}", "u2": lambda: f"User{r.randint(1, 999)}", "ip": lambda: ".".join(str(r.randint(1, 254)) for _ in range(4)),
         "n": lambda: r.randint(1000, 99999), "n2": lambda: r.randint(100, 9999), "n3": lambda: r.randint(2, 200),
         "file": lambda: r.choice(["data_%d.csv" % r.randint(1, 9999), "report_%d.pdf" % r.randint(1, 999), "Handler.java", "export.xlsx"]),
         "dev": lambda: r.choice(["iPhone", "Pixel-7", "Win11-Chrome", "macOS-Safari"]), "tbl": lambda: r.choice(["orders", "sessions", "customers", "audit"]),
         "role": lambda: r.choice(["admin", "editor", "viewer", "billing"]), "q": lambda: r.choice(["laptop", "' OR 1=1 --", "invoice", "queue_a", "orders_dlq"]),
         "res": lambda: r.choice(["orders", "users", "products", "servers", "payments", "reports"]),
         "st": lambda: r.choice([200, 201, 204, 301, 302, 400, 401, 403, 404, 408, 429, 500, 502, 503, 504]),
         "sec": lambda: f"{r.random():.4f}", "ms": lambda: r.randint(50, 60000), "svc": lambda: r.choice(SERVICES),
         "phrase": lambda: r.choice(["Not Found", "Internal Server Error", "Bad Gateway", "Service Unavailable", "Forbidden", "OK"]),
         "path": lambda: "/" + "/".join([r.choice(["api", "v2", "v1"]), r.choice(["orders", "users", "login", "health", "items"]), str(r.randint(1, 9999))]),
         "path2": lambda: "/" + r.choice(["home", "login", "dashboard", "v2/items"]), "method": lambda: r.choice(["GET", "POST", "PUT", "DELETE"]),
         "hh": lambda: f"{r.randint(0, 23):02d}:{r.randint(0, 59):02d}", "ver": lambda: f"{r.randint(1, 9)}.{r.randint(0, 20)}.{r.randint(0, 9)}",
         "job": lambda: r.choice(["nightly-etl", "invoice-run", "cleanup", "sync-crm", "report-weekly"]),
         "host": lambda: r.choice(["web-%02d" % r.randint(1, 20), "db-%02d" % r.randint(1, 5), "node-%03d" % r.randint(1, 120)]),
         "date": lambda: f"2027-{r.randint(1, 12):02d}-{r.randint(1, 28):02d}", "region": lambda: r.choice(["eu-west", "us-east", "ap-south", "Russia", "Brazil"]),
         "hex": lambda: "%08x" % r.getrandbits(32), "pct": lambda: r.randint(80, 100), "proc": lambda: r.choice(["java", "python3", "nginx", "postgres", "worker"]),
         "db": lambda: r.choice(["postgres-primary", "mysql-main", "redis-cache", "orders-db"]), "port": lambda: r.choice([5432, 3306, 6379, 1433]),
         "vol": lambda: r.choice(["/dev/sdb1", "/data", "vol-%04x" % r.getrandbits(16)]), "exc": lambda: r.choice(["KeyError: 'id'", "IndexError", "ValueError: bad payload", "TimeoutError"]),
         "step": lambda: r.choice(["validate", "transform", "approve", "load", "notify"]), "col": lambda: r.choice(["amount", "customer_id", "date", "sku"]),
         "api": lambda: r.choice(["getUsers", "legacyAuth", "v1/export", "SyncOrders"]), "fn": lambda: r.choice(["get_data", "parse_cfg", "old_hash", "fetchAll"]),
         "fn2": lambda: r.choice(["fetch_data", "load_config", "new_hash", "fetch_page"]), "opt": lambda: r.choice(["max_conn", "legacy_mode", "ssl_verify", "cache_ttl"]),
         "lib": lambda: r.choice(["OpenSSL", "log4j", "requests", "Spring"]), "feat": lambda: r.choice(["XML export", "classic dashboard", "FTP upload"]),
         "cls": lambda: r.choice(["LegacyCursor", "OldMapper", "BasicAuthFilter"]), "drv": lambda: r.choice(["ext3", "aufs", "devicemapper"]),
        }
        v = gens[k]()
        self[k] = v
        return v


def build(seed: int = 42, per_template: int = 24) -> pd.DataFrame:
    rng = random.Random(seed)
    rows = []
    tid = 0
    for cat, templates in T.items():
        for j, tpl in enumerate(templates):
            tid += 1
            rare = BASE_LEN[cat] - RARE_LAST.get(cat, 0) <= j < BASE_LEN[cat]
            n = 8 if rare else max(8, int(per_template * CAT_WEIGHT[cat]))
            for _ in range(n):
                msg = tpl.format_map(Slots(rng))
                src = rng.choice(SOURCES[:-1])
                if cat in LEGACY_CATS and rng.random() < 0.5:
                    src = "LegacyCRM"
                rows.append({"source": src, "log_message": msg, "target_label": cat, "template_id": f"T{tid:03d}", "rare_template": rare})
    df = pd.DataFrame(rows).drop_duplicates(subset=["log_message", "target_label"]).reset_index(drop=True)
    return df.sample(frac=1.0, random_state=seed).reset_index(drop=True)


MANUAL = [  # hand-written by the project author, independent of the generator templates (see docs/DATASET.md)
 ("ModernCRM", "alice@corp logged in successfully from the mobile app", "User Action"),
 ("BillingSystem", "Customer 5521 updated billing address", "User Action"),
 ("ModernHR", "Employee onboarding form submitted by manager Priya", "User Action"),
 ("AnalyticsEngine", "User Rahul exported the quarterly dashboard", "User Action"),
 ("ThirdPartyAPI", "GET /v3/accounts/778 returned 404 Not Found", "HTTP Status"),
 ("ThirdPartyAPI", "POST /payments/charge responded with 502 Bad Gateway after 3000 ms", "HTTP Status"),
 ("ModernCRM", "192.168.4.20 \"PUT /api/contacts/12 HTTP/1.1\" 200 512", "HTTP Status"),
 ("BillingSystem", "Gateway returned HTTP 429 Too Many Requests for tenant 88", "HTTP Status"),
 ("ModernHR", "Nightly payroll export finished without issues", "System Notification"),
 ("AnalyticsEngine", "Index rebuild for events table completed", "System Notification"),
 ("ModernCRM", "Service restarted by scheduled maintenance task", "System Notification"),
 ("BillingSystem", "New software release 4.2.1 installed", "System Notification"),
 ("ThirdPartyAPI", "Repeated invalid password attempts for admin account from 45.77.10.3", "Security Alert"),
 ("ModernCRM", "Request blocked: payload contains <script> injection attempt", "Security Alert"),
 ("ModernHR", "Attempt to read /etc/passwd via path traversal rejected", "Security Alert"),
 ("AnalyticsEngine", "Firewall dropped connection from known malicious host 203.0.113.9", "Security Alert"),
 ("ModernCRM", "Server memory almost full: 97% in use", "Resource Usage"),
 ("BillingSystem", "Database connections 100 of 100 are in use, new requests waiting", "Resource Usage"),
 ("AnalyticsEngine", "Disk space on /data is down to 2% free", "Resource Usage"),
 ("ModernHR", "Worker CPU pinned at 99% for ten minutes", "Resource Usage"),
 ("ModernCRM", "Application crashed with stack overflow in module scheduler", "System Error"),
 ("BillingSystem", "Cannot reach database host db-02: connection refused", "System Error"),
 ("AnalyticsEngine", "Unexpected null reference while rendering report", "System Error"),
 ("ThirdPartyAPI", "Disk write failed with I/O error on device sdc", "System Error"),
 ("LegacyCRM", "Lead assignment for lead 3321 could not be completed", "Workflow Error"),
 ("LegacyCRM", "Quote approval did not proceed past manager review", "Workflow Error"),
 ("BillingSystem", "Monthly statement generation aborted: customer ledger missing", "Workflow Error"),
 ("AnalyticsEngine", "Data load step failed, 0 rows written to warehouse", "Workflow Error"),
 ("LegacyCRM", "The old SOAP gateway will stop working next year; migrate to REST", "Deprecation Warning"),
 ("ModernCRM", "Warning: parameter 'legacy_mode' is deprecated and ignored", "Deprecation Warning"),
 ("BillingSystem", "This method is obsolete and slated for removal in 5.0", "Deprecation Warning"),
 ("ThirdPartyAPI", "Library jsonlib 1.x is outdated and unsupported, please upgrade", "Deprecation Warning"),
 ("ModernCRM", "Hey bro, chill ya!", "Unknown"),
 ("AnalyticsEngine", "see you at lunch", "Unknown"),
 ("BillingSystem", "xyzzy plugh", "Unknown"),
 ("ModernHR", "???", "Unknown"),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--per-template", type=int, default=24)
    ap.add_argument("--force", action="store_true", help="overwrite the existing synthetic dataset")
    a = ap.parse_args()
    out = ROOT / "data" / "processed"
    out.mkdir(parents=True, exist_ok=True)
    target = out / "synthetic_logs.csv"
    if target.exists() and not a.force:
        raise SystemExit(f"{target} already exists and is kept as the reference synthetic dataset. Use --force to regenerate.")
    df = build(a.seed, a.per_template)
    df.to_csv(target, index=False)
    man = pd.DataFrame(MANUAL, columns=["source", "log_message", "target_label"])
    man["provenance"] = "hand-written by project author; not generated from templates"
    (ROOT / "data" / "samples").mkdir(parents=True, exist_ok=True)
    man.to_csv(ROOT / "data" / "samples" / "manual_test_set.csv", index=False)
    print(f"synthetic rows={len(df)} templates={df.template_id.nunique()} manual rows={len(man)}")
    print(df.target_label.value_counts().to_string())


if __name__ == "__main__":
    main()
