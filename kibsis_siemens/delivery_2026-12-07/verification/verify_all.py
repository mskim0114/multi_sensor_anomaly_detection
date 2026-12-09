"""Verify every Parquet file the receiver wrote (payload hash + ML-DSA signature).
Reuses the helpers in Siemens' inspect_latest_parquet.py. Run from store_data/."""
import base64, json, sys
from pathlib import Path
import pyarrow.parquet as pq
from cryptography import x509
sys.path.insert(0, str(Path.cwd()))
from inspect_latest_parquet import build_payload_hash, canonical_json_bytes

files = sorted(Path("parquet_data").glob("*.parquet"), key=lambda p: p.stat().st_mtime)
bad, rows_total, first, last, names, hosts, peers = [], 0, None, None, set(), set(), set()
for f in files:
    md = pq.read_schema(f).metadata or {}
    t = pq.read_table(f)
    rows = t.to_pylist()
    man = json.loads(md[b"kibsis.manifest.json"])
    ok_hash = man["payload_hash_sha256"] == build_payload_hash(rows)
    try:
        x509.load_pem_x509_certificate(md[b"kibsis.signer.cert.pem"]).public_key().verify(
            base64.b64decode(md[b"kibsis.signature.value"]), canonical_json_bytes(man))
        ok_sig = True
    except Exception:
        ok_sig = False
    if not (ok_hash and ok_sig):
        bad.append((f.name, ok_hash, ok_sig))
    rows_total += len(rows)
    ts = [r["timestamp_unix_ns"] for r in rows]
    first = min(ts) if first is None else min(first, min(ts))
    last = max(ts) if last is None else max(last, max(ts))
    for r in rows:
        names.add(r["metric_name"]); peers.add(r["source_peer_common_name"])
        hosts.add(json.loads(r["resource_attributes"]).get("host.name"))
from datetime import datetime, timezone
iso = lambda ns: datetime.fromtimestamp(ns / 1e9, tz=timezone.utc).isoformat() if ns else None
print(f"files: {len(files)}  rows: {rows_total}")
print(f"first point: {iso(first)}  last point: {iso(last)}")
print(f"host.name: {sorted(map(str, hosts))}  peer CN: {sorted(peers)}")
print(f"metric names ({len(names)}): {' '.join(sorted(names))}")
print(f"files failing hash/signature: {len(bad)}")
for b in bad[:20]:
    print("  BAD", b)
sys.exit(1 if bad else 0)
