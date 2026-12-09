# Confidential - Siemens AG
# Disclosed under the KIbSIS/AIADWS NDA.
# Provided solely for the joint demonstrator activities.

import base64
import hashlib
import json
from pathlib import Path

import pyarrow.parquet as pq
from cryptography import x509
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import padding


PARQUET_DIR = Path(__file__).resolve().parent / "parquet_data"
METADATA_KEYS = [
    b"kibsis.manifest.version",
    b"kibsis.manifest.json",
    b"kibsis.signature.algorithm",
    b"kibsis.signature.value",
    b"kibsis.signer.cert.pem",
]


def canonical_json_bytes(value) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")


def build_payload_hash(rows: list[dict]) -> str:
    return hashlib.sha256(canonical_json_bytes(rows)).hexdigest()


def get_latest_parquet_path() -> Path:
    files = sorted(
        PARQUET_DIR.glob("*.parquet"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    if not files:
        raise SystemExit(f"Keine Parquet-Dateien in {PARQUET_DIR} gefunden.")
    return files[0]


def print_metadata(metadata: dict[bytes, bytes]) -> None:
    for key in METADATA_KEYS:
        print(f"== {key.decode()} ==")
        value = metadata.get(key)
        if value is None:
            print("NICHT VORHANDEN\n")
            continue

        text = value.decode(errors="replace")
        if key == b"kibsis.manifest.json":
            try:
                print(json.dumps(json.loads(text), indent=2, ensure_ascii=False))
            except json.JSONDecodeError:
                print(text)
        else:
            print(text)
        print()


def verify_embedded_signature(metadata: dict[bytes, bytes], rows: list[dict]) -> None:
    print("== Verifikation ==")
    manifest_bytes = metadata.get(b"kibsis.manifest.json")
    signature_bytes = metadata.get(b"kibsis.signature.value")
    cert_bytes = metadata.get(b"kibsis.signer.cert.pem")
    algorithm_bytes = metadata.get(b"kibsis.signature.algorithm")

    missing = [
        key.decode()
        for key, value in {
            b"kibsis.manifest.json": manifest_bytes,
            b"kibsis.signature.value": signature_bytes,
            b"kibsis.signer.cert.pem": cert_bytes,
            b"kibsis.signature.algorithm": algorithm_bytes,
        }.items()
        if value is None
    ]
    if missing:
        print(f"FEHLT: {', '.join(missing)}\n")
        return

    manifest = json.loads(manifest_bytes.decode("utf-8"))
    expected_payload_hash = manifest.get("payload_hash_sha256", "")
    actual_payload_hash = build_payload_hash(rows)
    if expected_payload_hash == actual_payload_hash:
        print("Payload-Hash: OK")
    else:
        print("Payload-Hash: NICHT OK")
        print(f"  erwartet: {expected_payload_hash}")
        print(f"  erhalten: {actual_payload_hash}")

    algorithm = algorithm_bytes.decode("utf-8")
    if algorithm not in {"rsa-pss-sha256", "ml-dsa-65"}:
        print(f"Signatur: NICHT OK (unbekannter Algorithmus: {algorithm})\n")
        return

    certificate = x509.load_pem_x509_certificate(cert_bytes)
    public_key = certificate.public_key()
    signature = base64.b64decode(signature_bytes)
    try:
        if algorithm == "ml-dsa-65":
            public_key.verify(signature, canonical_json_bytes(manifest))
        else:
            public_key.verify(
                signature,
                canonical_json_bytes(manifest),
                padding.PSS(
                    mgf=padding.MGF1(hashes.SHA256()),
                    salt_length=padding.PSS.MAX_LENGTH,
                ),
                hashes.SHA256(),
            )
    except InvalidSignature:
        print("Signatur: NICHT OK\n")
        return

    print("Signatur: OK")
    print(f"Signer-Zertifikat Subject: {certificate.subject.rfc4514_string()}\n")


def print_sample_rows(path: Path, limit: int = 5) -> None:
    rows = pq.read_table(path).slice(0, limit).to_pylist()
    if not rows:
        print("Keine Datenzeilen vorhanden.")
        return
    for index, row in enumerate(rows, start=1):
        print(f"[{index}]")
        print(json.dumps(row, indent=2, ensure_ascii=False))


def main() -> None:
    path = get_latest_parquet_path()
    print(f"Neueste Datei: {path}\n")

    schema = pq.read_schema(path)
    metadata = schema.metadata or {}
    print_metadata(metadata)
    rows = pq.read_table(path).to_pylist()
    verify_embedded_signature(metadata, rows)

    print("== Schema fields ==")
    for field in schema:
        print(f"- {field.name}: {field.type}")

    print("\n== Erste 5 Zeilen ==")
    print_sample_rows(path)


if __name__ == "__main__":
    main()
