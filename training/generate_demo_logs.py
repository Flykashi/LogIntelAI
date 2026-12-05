"""Generate data/samples/demo_incident_logs.csv: realistic correlated log sequences + benign noise (synthetic, seeded)."""
from __future__ import annotations

import random
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def build(seed: int = 7) -> pd.DataFrame:
    r = random.Random(seed)
    rows = []
    base = datetime(2026, 11, 20, 2, 0, 0)

    def add(t, svc, msg, level="INFO", trace=None, src="ModernCRM"):
        rows.append({"timestamp": t.strftime("%Y-%m-%d %H:%M:%S"), "source": src, "service": svc, "message": msg, "trace_id": trace or "", "level": level})

    # Incident A: database failure cascade 02:10
    t = base + timedelta(minutes=10)
    add(t, "postgres-primary", "Out of memory: Kill process 2211 (postgres) score 912 or sacrifice child", "CRITICAL")
    add(t + timedelta(seconds=4), "postgres-primary", "Database connection refused: could not connect to postgres-primary:5432", "ERROR")
    for i in range(6):
        tr = f"tr-{r.randint(10000, 99999)}"
        tt = t + timedelta(seconds=10 + i * 7)
        add(tt, "payment-service", "Connection to postgres-primary timed out after 30000ms", "ERROR", tr)
        add(tt + timedelta(seconds=2), "payment-service", "Connection pool exhausted: 50/50 connections in use for postgres-primary", "ERROR", tr)
        add(tt + timedelta(seconds=5), "order-service", "Upstream payment-service responded with status code 503", "ERROR", tr)
        add(tt + timedelta(seconds=6), "api-gateway", f"POST /api/v2/orders/{r.randint(1000, 9999)} HTTP/1.1 status: 503 len: 0 time: 31.0021", "ERROR", tr)
    add(t + timedelta(seconds=60), "order-service", "Circuit breaker opened for payment-service after 12 consecutive failures", "ERROR")
    # Incident B: memory leak report-service 03:30
    t = base + timedelta(minutes=90)
    for i, pct in enumerate([71, 78, 84, 91, 95, 98]):
        add(t + timedelta(minutes=5 * i), "report-service", f"Memory usage {pct}% exceeds threshold on node-017", "WARNING")
    add(t + timedelta(minutes=31), "report-service", "JVM heap usage 99% with GC pause 4200ms in report-service", "ERROR")
    add(t + timedelta(minutes=33), "report-service", "OOM killer terminated process java pid 4312", "CRITICAL")
    add(t + timedelta(minutes=34), "report-service", "Service report-service terminated unexpectedly with exit code 137", "ERROR")
    add(t + timedelta(minutes=35), "api-gateway", "GET /api/v2/reports/881 HTTP/1.1 status: 502 len: 0 time: 1.1200", "ERROR")
    # Incident C: brute force 04:20
    t = base + timedelta(minutes=140)
    for i in range(10):
        add(t + timedelta(seconds=i * 3), "auth-service", f"Multiple login failures occurred on user {r.randint(100, 999)} account", "WARNING")
        add(t + timedelta(seconds=i * 3 + 1), "auth-service", "Failed SSH login for root from 203.0.113.%d" % r.randint(2, 9), "WARNING")
    add(t + timedelta(seconds=40), "auth-service", "IP 203.0.113.7 blocked due to potential attack", "ERROR")
    add(t + timedelta(seconds=41), "auth-service", "Brute force attack suspected against account User77: 48 failed attempts", "ERROR")
    add(t + timedelta(seconds=45), "api-gateway", "POST /login HTTP/1.1 status: 429 len: 120 time: 0.0021", "WARNING")
    # Incident D: disk exhaustion 05:10
    t = base + timedelta(minutes=190)
    for i, pct in enumerate([88, 92, 96, 99]):
        add(t + timedelta(minutes=3 * i), "report-service", f"Disk /var usage at {pct}% on db-02", "WARNING")
    add(t + timedelta(minutes=14), "report-service", "Failed to write to disk /dev/sdb1: input/output error", "ERROR")
    add(t + timedelta(minutes=15), "report-service", "Batch import export_204.csv rejected: schema mismatch on column amount", "ERROR")
    # Noise
    t = base
    for i in range(30):
        tt = t + timedelta(minutes=r.randint(0, 300), seconds=r.randint(0, 59))
        kind = r.choice(["ua", "ua", "note", "dep", "http"])
        if kind == "ua":
            add(tt, "auth-service", f"User User{r.randint(1, 500)} logged in from 10.0.{r.randint(0, 9)}.{r.randint(1, 250)}")
        elif kind == "note":
            add(tt, "notification-service", r.choice(["Backup completed successfully.", "Disk cleanup completed successfully.", f"System updated to version 4.{r.randint(0, 9)}.{r.randint(0, 9)}"]))
        elif kind == "dep":
            add(tt, "api-gateway", "Legacy endpoint /v1/orders is deprecated, migrate to /v2/orders", "WARNING")
        else:
            add(tt, "api-gateway", f"GET /api/v2/items/{r.randint(1, 999)} HTTP/1.1 status: 200 len: {r.randint(200, 9000)} time: 0.0{r.randint(10, 99)}")
    add(base + timedelta(minutes=5), "order-service", "hmm 42")
    df = pd.DataFrame(rows).sort_values("timestamp").reset_index(drop=True)
    return df


if __name__ == "__main__":
    df = build()
    out = ROOT / "data" / "samples" / "demo_incident_logs.csv"
    df.to_csv(out, index=False)
    (ROOT / "data" / "samples" / "demo_incident_logs.json").write_text(df.to_json(orient="records", indent=1))
    (ROOT / "data" / "samples" / "demo_incident_logs.log").write_text("\n".join(f"{r.timestamp} {r.level} {r.service} - {r.message}" for r in df.itertuples()))
    print(len(df), "rows ->", out)
