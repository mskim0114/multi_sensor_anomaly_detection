# Confidential - Siemens AG
# Disclosed under the KIbSIS/AIADWS NDA.
# Provided solely for the joint demonstrator activities.

import base64
import argparse
import hashlib
import json
import signal
import subprocess
import sys
import threading
import time
import uuid
from concurrent import futures
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import grpc
from opentelemetry.proto.collector.metrics.v1 import (
    metrics_service_pb2,
    metrics_service_pb2_grpc,
)

# ─────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────
GRPC_PORT           = 4317
PARQUET_DIR         = Path("./parquet_data")
FLUSH_INTERVAL_SEC  = 60        # Write a new Parquet file every N seconds (or earlier, if MAX_ROWS_PER_FILE is reached)
MAX_ROWS_PER_FILE   = 10_000    # Maximum rows per Parquet file
GRPC_MAX_WORKERS    = 4         # Parallel gRPC worker threads
TLS_CA_CERT         = Path("../certs/test/ca/ca.crt")
TLS_SERVER_CERT     = Path("../certs/test/raspi-b/server.crt")
TLS_SERVER_KEY      = Path("../certs/test/raspi-b/server.key")
SIGNING_CERT        = Path("../certs/test/raspi-b/signing.crt")
SIGNING_KEY         = Path("../certs/test/raspi-b/signing.key")
SIGNATURE_ALGORITHM = "ml-dsa-65"
MANIFEST_VERSION    = 1

# ─────────────────────────────────────────────
# Parquet Schema
# ─────────────────────────────────────────────
SCHEMA = pa.schema([
    ("timestamp_unix_ns",   pa.int64()),
    ("timestamp_utc",       pa.string()),
    ("metric_name",         pa.string()),
    ("metric_description",  pa.string()),
    ("metric_unit",         pa.string()),
    ("value_double",        pa.float64()),
    ("value_int",           pa.int64()),
    ("attributes",          pa.string()),   # JSON string
    ("resource_attributes", pa.string()),   # JSON string
    ("service_name",        pa.string()),
    ("source_peer_subject", pa.string()),
    ("source_peer_common_name", pa.string()),
    ("source_peer_san",     pa.string()),   # JSON string
    ("source_peer_identity_key", pa.string()),
])

# ─────────────────────────────────────────────
# Global buffer
# ─────────────────────────────────────────────
buffer_lock: threading.Lock = threading.Lock()
data_buffer: list[dict]     = []
write_lock = threading.Lock()
stop_event = threading.Event()
run_start_ns: int | None = None
rejected_old_rows = 0
capture_status_lock = threading.Lock()
last_received_ns = None
latest_measurement_ns = None
last_peer_common_name = None
capture_ready = False
capture_error = None

# ─────────────────────────────────────────────
# Helper functions
# ─────────────────────────────────────────────
def extract_attributes(attributes) -> str:
    """Convert an OTel KeyValue list to a JSON string."""
    result = {}
    for kv in attributes:
        val = kv.value
        if val.HasField("string_value"):
            result[kv.key] = val.string_value
        elif val.HasField("double_value"):
            result[kv.key] = val.double_value
        elif val.HasField("int_value"):
            result[kv.key] = val.int_value
        elif val.HasField("bool_value"):
            result[kv.key] = val.bool_value
    return json.dumps(result)

def get_service_name(resource) -> str:
    """Extract the service.name attribute from a resource."""
    for kv in resource.attributes:
        if kv.key == "service.name":
            return kv.value.string_value
    return "unknown"

def ns_to_iso(unix_ns: int) -> str:
    """Convert a Unix nanosecond timestamp to an ISO 8601 UTC string."""
    return datetime.fromtimestamp(unix_ns / 1e9, tz=timezone.utc).isoformat()


def canonical_json_bytes(value: Any) -> bytes:
    """Serialize a JSON-compatible structure in a deterministic form."""
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")


def normalize_auth_values(values) -> list[str]:
    """Convert gRPC auth context values into a plain string list."""
    return [
        value.decode("utf-8", errors="replace")
        if isinstance(value, bytes)
        else str(value)
        for value in values
    ]


def extract_peer_identity(context: grpc.ServicerContext) -> dict[str, Any]:
    """Extract the authenticated peer identity from the gRPC context."""
    auth_context = context.auth_context()
    subject_alt_names = normalize_auth_values(
        auth_context.get("x509_subject_alternative_name", [])
    )
    peer_dns = normalize_auth_values(auth_context.get("peer_dns", []))
    peer_ip = normalize_auth_values(auth_context.get("peer_ip", []))
    x509_subject = normalize_auth_values(auth_context.get("x509_subject", []))
    x509_common_name = normalize_auth_values(auth_context.get("x509_common_name", []))
    transport_security_type = normalize_auth_values(
        auth_context.get("transport_security_type", [])
    )
    security_level = normalize_auth_values(auth_context.get("security_level", []))
    ssl_session_reused = normalize_auth_values(auth_context.get("ssl_session_reused", []))
    peer_identities = normalize_auth_values(context.peer_identities() or [])
    return {
        "peer": context.peer(),
        "identity_key": context.peer_identity_key() or "unknown",
        "identities": peer_identities,
        "x509_subject": x509_subject[0] if x509_subject else "",
        "x509_common_name": x509_common_name[0] if x509_common_name else "",
        "x509_subject_alternative_name": subject_alt_names,
        "peer_dns": peer_dns,
        "peer_ip": peer_ip,
        "transport_security_type": transport_security_type[0]
        if transport_security_type
        else "",
        "security_level": security_level[0] if security_level else "",
        "ssl_session_reused": ssl_session_reused[0] if ssl_session_reused else "",
    }


def build_row(
    unix_ns:        int,
    name:           str,
    description:    str,
    unit:           str,
    value_double:   float,
    value_int:      int,
    attributes:     str,
    resource_attrs: str,
    service_name:   str,
    source_peer_subject: str,
    source_peer_common_name: str,
    source_peer_san: str,
    source_peer_identity_key: str,
) -> dict:
    """Build a single row dict that matches SCHEMA."""
    return {
        "timestamp_unix_ns":   unix_ns,
        "timestamp_utc":       ns_to_iso(unix_ns),
        "metric_name":         name,
        "metric_description":  description,
        "metric_unit":         unit,
        "value_double":        value_double,
        "value_int":           value_int,
        "attributes":          attributes,
        "resource_attributes": resource_attrs,
        "service_name":        service_name,
        "source_peer_subject": source_peer_subject,
        "source_peer_common_name": source_peer_common_name,
        "source_peer_san":     source_peer_san,
        "source_peer_identity_key": source_peer_identity_key,
    }

def parse_metrics(request, peer_identity: dict[str, Any]) -> list[dict]:
    """
    Extract all metric data points from an ExportMetricsServiceRequest
    and return them as a list of row dicts.
    """
    rows = []
    source_peer_subject = peer_identity["x509_subject"]
    source_peer_common_name = peer_identity["x509_common_name"]
    source_peer_san = json.dumps(peer_identity["x509_subject_alternative_name"])
    source_peer_identity_key = peer_identity["identity_key"]

    for resource_metrics in request.resource_metrics:
        resource_attrs = extract_attributes(resource_metrics.resource.attributes)
        service_name   = get_service_name(resource_metrics.resource)

        for scope_metrics in resource_metrics.scope_metrics:
            for metric in scope_metrics.metrics:
                name        = metric.name
                description = metric.description
                unit        = metric.unit

                # ── Gauge & Sum ──────────────────────────────────────────
                if metric.HasField("gauge"):
                    data_points = metric.gauge.data_points
                elif metric.HasField("sum"):
                    data_points = metric.sum.data_points
                else:
                    data_points = None

                if data_points is not None:
                    for dp in data_points:
                        value_double = dp.as_double if dp.HasField("as_double") else 0.0
                        value_int    = dp.as_int    if dp.HasField("as_int")    else 0
                        rows.append(build_row(
                            dp.time_unix_nano, name, description, unit,
                            value_double, value_int,
                            extract_attributes(dp.attributes),
                            resource_attrs, service_name,
                            source_peer_subject,
                            source_peer_common_name,
                            source_peer_san,
                            source_peer_identity_key,
                        ))
                    continue

                # ── Histogram (stored as two rows: .sum and .count) ──────
                if metric.HasField("histogram"):
                    for dp in metric.histogram.data_points:
                        attrs = extract_attributes(dp.attributes)
                        rows.append(build_row(
                            dp.time_unix_nano, name + ".sum", description, unit,
                            dp.sum, 0, attrs, resource_attrs, service_name,
                            source_peer_subject,
                            source_peer_common_name,
                            source_peer_san,
                            source_peer_identity_key,
                        ))
                        rows.append(build_row(
                            dp.time_unix_nano, name + ".count", description, unit,
                            0.0, dp.count, attrs, resource_attrs, service_name,
                            source_peer_subject,
                            source_peer_common_name,
                            source_peer_san,
                            source_peer_identity_key,
                        ))

    return rows

def format_peer_identity(peer_identity: dict[str, Any]) -> str:
    """Build a compact log string for the authenticated gRPC peer."""
    auth_context = {
        "transport_security_type": [peer_identity["transport_security_type"]],
        "x509_subject": [peer_identity["x509_subject"]],
        "x509_common_name": [peer_identity["x509_common_name"]],
        "x509_subject_alternative_name": peer_identity["x509_subject_alternative_name"],
        "peer_dns": peer_identity["peer_dns"],
        "peer_ip": peer_identity["peer_ip"],
        "security_level": [peer_identity["security_level"]],
        "ssl_session_reused": [peer_identity["ssl_session_reused"]],
    }
    return (
        f"peer={peer_identity['peer']} | identity_key={peer_identity['identity_key']} | "
        f"identities={peer_identity['identities'] or ['none']} | auth={auth_context}"
    )


def build_payload_hash(rows: list[dict[str, Any]]) -> str:
    """Hash the logical parquet payload in a deterministic form."""
    return hashlib.sha256(canonical_json_bytes(rows)).hexdigest()


def build_manifest(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Create the signed manifest for one parquet file."""
    first_row = rows[0]
    source_peers = sorted(
        {
            canonical_json_bytes(
                {
                    "subject": row["source_peer_subject"],
                    "common_name": row["source_peer_common_name"],
                    "san": json.loads(row["source_peer_san"]),
                    "identity_key": row["source_peer_identity_key"],
                }
            ).decode("utf-8")
            for row in rows
        }
    )
    return {
        "manifest_version": MANIFEST_VERSION,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "row_count": len(rows),
        "first_timestamp_unix_ns": first_row["timestamp_unix_ns"],
        "last_timestamp_unix_ns": rows[-1]["timestamp_unix_ns"],
        "source_peer_count": len(source_peers),
        "source_peers": [json.loads(peer_json) for peer_json in source_peers],
        "payload_hash_sha256": build_payload_hash(rows),
    }


def sign_manifest(manifest: dict[str, Any]) -> str:
    """Sign the manifest using raspi-B's ML-DSA signing key."""
    if SIGNATURE_ALGORITHM != "ml-dsa-65":
        raise ValueError(f"Unsupported signing algorithm: {SIGNATURE_ALGORITHM}")

    with TemporaryDirectory() as temp_dir:
        temp_path = Path(temp_dir)
        manifest_path = temp_path / "manifest.json"
        signature_path = temp_path / "signature.bin"
        manifest_path.write_bytes(canonical_json_bytes(manifest))
        try:
            subprocess.run(
                [
                    "openssl",
                    "pkeyutl",
                    "-sign",
                    "-inkey",
                    str(SIGNING_KEY),
                    "-in",
                    str(manifest_path),
                    "-out",
                    str(signature_path),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
        except subprocess.CalledProcessError as exc:
            detail = (exc.stderr or exc.stdout or "OpenSSL signing failed").strip()
            raise RuntimeError(detail) from exc
        signature = signature_path.read_bytes()
    return base64.b64encode(signature).decode("ascii")


def build_parquet_metadata(rows: list[dict[str, Any]]) -> dict[bytes, bytes]:
    """Build signed metadata embedded into the parquet schema."""
    manifest = build_manifest(rows)
    return {
        b"kibsis.manifest.version": str(MANIFEST_VERSION).encode("utf-8"),
        b"kibsis.manifest.json": canonical_json_bytes(manifest),
        b"kibsis.signature.algorithm": SIGNATURE_ALGORITHM.encode("utf-8"),
        b"kibsis.signature.value": sign_manifest(manifest).encode("utf-8"),
        b"kibsis.signer.cert.pem": SIGNING_CERT.read_bytes(),
    }


# ─────────────────────────────────────────────
# gRPC service
# ─────────────────────────────────────────────
class MetricsReceiver(metrics_service_pb2_grpc.MetricsServiceServicer):
    """Receives OTLP metric exports and appends them to the global buffer."""

    def Export(self, request, context):
        global rejected_old_rows, last_received_ns, latest_measurement_ns, last_peer_common_name
        peer_identity = extract_peer_identity(context)
        peer_info = format_peer_identity(peer_identity)
        rows = parse_metrics(request, peer_identity)
        with buffer_lock:
            if run_start_ns is not None:
                current_rows = [row for row in rows if row["timestamp_unix_ns"] >= run_start_ns]
                rejected_old_rows += len(rows) - len(current_rows)
                rows = current_rows
            data_buffer.extend(rows)
            if rows:
                last_received_ns = time.time_ns()
                latest_measurement_ns = max(row["timestamp_unix_ns"] for row in rows)
                last_peer_common_name = peer_identity.get("x509_common_name", "")
        if rows and run_start_ns is not None:
            write_capture_status(False)
        print(f"[TLS]     {peer_info}")
        print(f"[gRPC]    {len(rows):>6} data points received  |  "
              f"buffer size: {len(data_buffer)}")
        return metrics_service_pb2.ExportMetricsServiceResponse()

# ─────────────────────────────────────────────
# Parquet writer
# ─────────────────────────────────────────────
def write_parquet_now() -> None:
    """Flush up to MAX_ROWS_PER_FILE rows from the buffer to a Parquet file."""
    with write_lock:
        with buffer_lock:
            if not data_buffer:
                return
            to_write = data_buffer[:MAX_ROWS_PER_FILE]

        timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        filepath = PARQUET_DIR / f"metrics_{timestamp}_{uuid.uuid4().hex}.parquet"
        metadata = build_parquet_metadata(to_write)
        schema_with_metadata = SCHEMA.with_metadata(metadata)
        table = pa.Table.from_pylist(to_write, schema=schema_with_metadata)
        tmp = filepath.with_suffix(".tmp")
        pq.write_table(table, tmp, compression="snappy")
        tmp.rename(filepath)
        with buffer_lock:
            del data_buffer[:len(to_write)]
        print(f"[Parquet] {len(to_write):>6} rows  →  {filepath}")

def flush_loop() -> None:
    """Background thread: write Parquet files every FLUSH_INTERVAL_SEC
    or earlier if the buffer reaches MAX_ROWS_PER_FILE rows.
    """
    global data_buffer, capture_error
    last_flush = time.monotonic()
    while not stop_event.is_set():
        should_flush = False
        now = time.monotonic()
        with buffer_lock:
            if len(data_buffer) >= MAX_ROWS_PER_FILE:
                should_flush = True
            elif data_buffer and (now - last_flush) >= FLUSH_INTERVAL_SEC:
                should_flush = True
        if should_flush:
            try:
                write_parquet_now()
            except Exception as exc:
                print(f"[Parquet] Schreibfehler: {exc}", file=sys.stderr)
                capture_error = str(exc)
                if run_start_ns is not None:
                    write_capture_status(False)
            last_flush = time.monotonic()
            continue
        stop_event.wait(1)

# ─────────────────────────────────────────────
# Graceful shutdown
# ─────────────────────────────────────────────
grpc_server: grpc.Server | None = None

def shutdown(sig, frame) -> None:
    """Request shutdown from the main thread."""
    stop_event.set()


def write_capture_status(receiver_drained: bool) -> None:
    with capture_status_lock:
        status = {
            "run_start_ns": run_start_ns,
            "receiver_drained": receiver_drained,
            "collector_queue": "unconfirmed",
            "complete": False,
            "rejected_old_rows": rejected_old_rows,
            "ready": capture_ready,
            "last_received_ns": last_received_ns,
            "latest_measurement_ns": latest_measurement_ns,
            "last_peer_common_name": last_peer_common_name,
            "error": capture_error,
        }
        if run_start_ns is not None:
            status_path = PARQUET_DIR / "capture_status.json"
            temporary_path = status_path.with_suffix(".tmp")
            temporary_path.write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
            temporary_path.replace(status_path)


def finish_capture(server, executor, writer) -> None:
    try:
        server.stop(grace=5).wait()
        executor.shutdown(wait=True)
        writer.join()
        while data_buffer:
            write_parquet_now()
    except Exception:
        write_capture_status(False)
        raise
    write_capture_status(True)

# ─────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────
def main() -> None:
    global grpc_server, PARQUET_DIR, run_start_ns, capture_ready

    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--start-ns", type=int)
    args = parser.parse_args()
    if (args.run_dir is None) != (args.start_ns is None) or (args.start_ns is not None and args.start_ns <= 0):
        parser.error("--run-dir and a positive --start-ns must be supplied together")
    if args.run_dir is not None:
        args.run_dir.mkdir(parents=True, exist_ok=False)
        PARQUET_DIR = args.run_dir
        run_start_ns = args.start_ns
        write_capture_status(False)
    else:
        PARQUET_DIR.mkdir(parents=True, exist_ok=True)

    signal.signal(signal.SIGINT,  shutdown)
    signal.signal(signal.SIGTERM, shutdown)

    # Start gRPC server
    executor = futures.ThreadPoolExecutor(max_workers=GRPC_MAX_WORKERS)
    grpc_server = grpc.server(executor)
    metrics_service_pb2_grpc.add_MetricsServiceServicer_to_server(
        MetricsReceiver(), grpc_server
    )
    server_cert = TLS_SERVER_CERT.read_bytes()
    server_key = TLS_SERVER_KEY.read_bytes()
    client_ca = TLS_CA_CERT.read_bytes()
    server_credentials = grpc.ssl_server_credentials(
        [(server_key, server_cert)],
        root_certificates=client_ca,
        require_client_auth=True,
    )
    if grpc_server.add_secure_port(f"[::]:{GRPC_PORT}", server_credentials) == 0:
        raise RuntimeError(f"Cannot bind gRPC port {GRPC_PORT}")
    grpc_server.start()
    capture_ready = True
    if run_start_ns is not None:
        write_capture_status(False)
    print(f"[gRPC]    Listening on port {GRPC_PORT}")

    # Start background flush thread
    writer = threading.Thread(target=flush_loop)
    writer.start()
    print(f"[Parquet] Flushing every {FLUSH_INTERVAL_SEC}s "
          f"or at {MAX_ROWS_PER_FILE} rows per file")

    print("[Main]    Ready – waiting for data  (Ctrl+C to quit)")
    stop_event.wait()
    try:
        finish_capture(grpc_server, executor, writer)
    except Exception as exc:
        print(f"[Main] Incomplete: buffer flush failed: {exc}", file=sys.stderr)
        raise
    print(f"[Main] Receiver drained; rejected old points: {rejected_old_rows}. "
          "Collector queue completion is unconfirmed; capture is incomplete until independently verified.")

if __name__ == "__main__":
    main()