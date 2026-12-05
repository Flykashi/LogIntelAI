"""Additional template families (more diversity per category). Same slot syntax as generate_dataset.T."""
EXTRA = {
 "User Action": [
  "{u} approved leave request {n}", "User {u} enabled two-factor authentication", "{u} uploaded avatar image {file}", "User {u} created project '{q}'",
  "Customer {n} placed order {n2} via mobile app", "{u} shared document {file} with team {role}", "User {u} cancelled subscription {n}", "{u} viewed dashboard {tbl}",
  "User {u} reset their password via email link", "{u} renamed folder {file}", "User {u} accepted terms of service v{ver}", "{u} clicked checkout button on cart {n}",
  "User {u} switched language to {region}", "{u} saved draft {file}", "Admin {u} impersonated user {u2} for support"],
 "HTTP Status": [
  "{method} {path} -> {st}", "Gateway timeout ({st}) calling {svc} at {path}", "Backend {svc} replied {st} {phrase}", "status={st} method={method} path={path} dur={ms}ms",
  "Got {phrase} ({st}) from {host}", "Access log: {ip} {method} {path} {st} bytes={n2}", "Probe /healthz on {host} -> HTTP {st}", "REST call {method} /{res}/{n} finished: code {st}",
  "Load balancer saw {st} from {host} for {path}", "Request id {hex} ended with {st} {phrase}", "curl -s {path} returned {st}", "Rate limiter rejected {path} with {st} Too Many Requests",
  "Webhook delivery to {path} failed with HTTP {st}", "Response code {st} ({phrase}) for call to {svc}", "{st} {phrase}: {method} {path} from {ip}"],
 "System Notification": [
  "Daily digest email sent to {n3} subscribers", "Log rotation completed for {host}", "Database vacuum finished in {sec}s", "Service {svc} started successfully on port {port}",
  "Health check passed for {svc}", "New node {host} joined the cluster", "Snapshot {hex} created for volume {vol}", "Feature flag {feat} enabled for {n3} percent of traffic",
  "Cron job {job} scheduled for {hh}", "License renewed until {date}", "Index {tbl} rebuilt in {sec}s", "Node {host} drained and removed from rotation",
  "Scheduled restart of {svc} completed at {hh}", "Metrics exporter on {host} initialised", "Rollout of {svc} {ver} reached 100 percent"],
 "Security Alert": [
  "Failed SSH login for root from {ip}", "Account {u} locked after {n3} invalid password attempts", "WAF rule {n3} triggered by {ip} on {path}",
  "Directory traversal attempt blocked: {path}../../etc/passwd", "Ransomware-like file encryption activity detected on {host}", "Unexpected admin account created by {u}",
  "Expired certificate presented by client {ip}", "DDoS traffic spike mitigated from {n3} sources", "Credential stuffing detected against /login from {ip}",
  "Cross-site scripting payload stripped from field '{q}'", "Unsigned binary {proc} executed on {host}, quarantined", "Data exfiltration pattern: {n} MB sent to {ip}",
  "Two-factor challenge failed {n3} times for {u}", "Audit: secret key accessed by {u} outside change window", "Phishing URL {path} reported by {u}"],
 "Resource Usage": [
  "Load average {n3}.{n3} on {host}", "Available memory dropped to {n3}MB on {host}", "Disk write latency {ms}ms on {vol}", "Database connection pool at {pct}% for {db}",
  "Garbage collection overhead {pct}% in {svc}", "Cache hit ratio fell to {n3} percent on {host}", "Heap dump triggered: {svc} used {n3}GB",
  "Open file handles {n} approaching ulimit on {host}", "Throttling applied: CPU quota exceeded for container {svc}", "Storage volume {vol} is {pct}% full",
  "Queue backlog of {n} messages building in {q}", "Network packet drops {n} on eth0 of {host}", "Thread count {n3} exceeds soft limit in {svc}",
  "Temp directory consuming {n3}GB on {host}", "Burst credits exhausted on instance {host}"],
 "System Error": [
  "ConnectionResetError: [Errno 104] connection reset by peer while calling {svc}", "FATAL: password authentication failed for user app on {db}",
  "Process {proc} exited with signal SIGSEGV", "Out-of-bounds array access in {svc} at {file}:{n3}", "Failed to bind to port {port}: address already in use",
  "Deadlock detected while updating table {tbl}", "Read timeout from {db} after {ms}ms", "Disk {dev} reported SMART failure", "Could not load configuration file {file}: invalid YAML",
  "gRPC call to {svc} failed: UNAVAILABLE", "DNS resolution failed for host {host}", "Panic: runtime error: invalid memory address in {svc}",
  "Failed to start service {svc}: dependency {db} unavailable", "Transaction rolled back: constraint violation on {tbl}", "Broken pipe while writing response to {ip}"],
 "Workflow Error": [
  "Leave request {n} could not be routed to an approver", "Refund {n} failed at step {step}: payment provider rejected reversal", "Document signing flow {hex} expired before completion",
  "Customer sync job {job} aborted: duplicate keys in {tbl}", "Shipment {n} cannot be created: address validation failed", "Subscription renewal {n} failed during {step}",
  "Month-end close blocked: unreconciled entries in batch {n}", "Email campaign {n} paused: recipient list empty", "Contract {n} approval timed out waiting for {role}",
  "Data export {job} failed validation at stage {step}", "Lead {n} not converted: required field {col} missing", "Webhook workflow {hex} exceeded max retries",
  "Inventory reservation for order {n} failed: item {n2} out of stock", "Payroll run {job} halted: tax table not found", "Ticket {n} auto-close rule did not fire"],
 "Deprecation Warning": [
  "DeprecationWarning: {fn} is deprecated and will be removed in {ver}", "Warning: option {opt} has been superseded; update your config", "API version v1 sunset scheduled for {date}",
  "{lib} {ver} is end-of-life; upgrade to the latest release", "Node 14 runtime no longer supported after {date}", "Calling {fn}() without arguments is deprecated behaviour",
  "The {feat} module is legacy and slated for removal", "Plaintext password storage is deprecated; migrate to hashed credentials", "Python 2 style print statements are deprecated",
  "Obsolete header X-{cls} ignored; use standard header", "Driver {drv} is obsolete and unsupported on newer kernels", "Support for {lib} {ver} ends on {date}",
  "Old endpoint /{res} will stop responding after {date}", "Using insecure hash {fn}; deprecated, use SHA-256", "Legacy {feat} will be phased out in {ver}"],
 "Unknown": [
  "hmm {n3}", "what is this {hex}", "temp {n3}", "N/A", "kjsdhf {hex}", "check later {n3}", "Lorem ipsum {hex}", "... {n3}", "blah blah {n3}", "{u} says hi",
  "xxxxx {hex}", "stuff happened {n3}", "hello? {n3}", "TBD {hex}", "{n} {n2}"],
}
