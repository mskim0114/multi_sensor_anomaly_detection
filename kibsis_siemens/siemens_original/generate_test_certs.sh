#!/usr/bin/env bash

# Confidential - Siemens AG
# Disclosed under the KIbSIS/AIADWS NDA.
# Provided solely for the joint demonstrator activities.

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
BASE_DIR="${BASE_DIR:-$SCRIPT_DIR/test}"

CA_DIR="$BASE_DIR/ca"
A_DIR="$BASE_DIR/raspi-a"
B_DIR="$BASE_DIR/raspi-b"

DAYS_CA="${DAYS_CA:-3650}"
DAYS_CERT="${DAYS_CERT:-825}"
PQC_ALGORITHM="${PQC_ALGORITHM:-ML-DSA-65}"

COUNTRY="${COUNTRY:-DE}"
ORG="${ORG:-KIbSIS Test}"
CA_CN="${CA_CN:-KIbSIS Test Root CA}"
A_CN="${A_CN:-raspi-a}"
B_CN="${B_CN:-raspi-b}"
SIGNING_CN="${SIGNING_CN:-raspi-B Parquet Signer}"

A_DNS_NAMES="${A_DNS_NAMES:-raspi-a localhost}"
A_IPS="${A_IPS:-127.0.0.1}"
B_DNS_NAMES="${B_DNS_NAMES:-raspi-b localhost}"
B_IPS="${B_IPS:-127.0.0.1}"

ensure_openssl() {
  if ! command -v openssl >/dev/null 2>&1; then
    echo 'openssl not found in PATH' >&2
    exit 1
  fi
}

ensure_pqc_algorithm() {
  if ! openssl genpkey -algorithm "$PQC_ALGORITHM" -out /dev/null >/dev/null 2>&1; then
    echo "OpenSSL does not support the requested key algorithm: $PQC_ALGORITHM" >&2
    exit 1
  fi
}

append_subject_alt_names() {
  local dns_names="$1"
  local ip_names="$2"
  local first_entry=1
  local name

  printf 'subjectAltName='

  for name in $dns_names; do
    if [[ $first_entry -eq 0 ]]; then
      printf ','
    fi
    printf 'DNS:%s' "$name"
    first_entry=0
  done

  for name in $ip_names; do
    if [[ $first_entry -eq 0 ]]; then
      printf ','
    fi
    printf 'IP:%s' "$name"
    first_entry=0
  done

  printf '\n'
}

write_client_ext() {
  local target_file="$1"
  {
    echo 'basicConstraints=CA:FALSE'
    echo 'keyUsage=digitalSignature,keyEncipherment'
    echo 'extendedKeyUsage=clientAuth'
    append_subject_alt_names "$A_DNS_NAMES" "$A_IPS"
  } > "$target_file"
}

write_server_ext() {
  local target_file="$1"
  {
    echo 'basicConstraints=CA:FALSE'
    echo 'keyUsage=digitalSignature,keyEncipherment'
    echo 'extendedKeyUsage=serverAuth'
    append_subject_alt_names "$B_DNS_NAMES" "$B_IPS"
  } > "$target_file"
}

write_signing_ext() {
  local target_file="$1"
  {
    echo 'basicConstraints=CA:FALSE'
    echo 'keyUsage=digitalSignature'
    echo 'extendedKeyUsage=codeSigning'
  } > "$target_file"
}

generate_root_ca() {
  echo 'Creating new RSA Root CA...'
  openssl genrsa -out "$CA_DIR/ca.key" 4096
  openssl req -x509 -new -nodes \
    -key "$CA_DIR/ca.key" \
    -sha256 \
    -days "$DAYS_CA" \
    -out "$CA_DIR/ca.crt" \
    -subj "/C=$COUNTRY/O=$ORG/CN=$CA_CN"
}

sign_certificate() {
  local csr_file="$1"
  local cert_file="$2"
  local ext_file="$3"

  local serial_args=("-CAserial" "$CA_DIR/ca.srl")
  if [[ ! -e "$CA_DIR/ca.srl" ]]; then
    serial_args+=("-CAcreateserial")
  fi

  openssl x509 -req \
    -in "$csr_file" \
    -CA "$CA_DIR/ca.crt" \
    -CAkey "$CA_DIR/ca.key" \
    "${serial_args[@]}" \
    -out "$cert_file" \
    -days "$DAYS_CERT" \
    -sha256 \
    -extfile "$ext_file"
}

generate_client_cert() {
  local ext_file="$A_DIR/client.ext"

  echo 'Creating RSA TLS client certificate for raspi-A...'
  openssl genrsa -out "$A_DIR/client.key" 4096
  openssl req -new \
    -key "$A_DIR/client.key" \
    -out "$A_DIR/client.csr" \
    -subj "/C=$COUNTRY/O=$ORG/CN=$A_CN"

  write_client_ext "$ext_file"
  sign_certificate "$A_DIR/client.csr" "$A_DIR/client.crt" "$ext_file"
  rm -f "$A_DIR/client.csr" "$ext_file"
}

generate_server_cert() {
  local ext_file="$B_DIR/server.ext"

  echo 'Creating RSA TLS server certificate for raspi-B...'
  openssl genrsa -out "$B_DIR/server.key" 4096
  openssl req -new \
    -key "$B_DIR/server.key" \
    -out "$B_DIR/server.csr" \
    -subj "/C=$COUNTRY/O=$ORG/CN=$B_CN"

  write_server_ext "$ext_file"
  sign_certificate "$B_DIR/server.csr" "$B_DIR/server.crt" "$ext_file"
  rm -f "$B_DIR/server.csr" "$ext_file"
}

generate_signing_cert() {
  local ext_file="$B_DIR/signing.ext"

  echo "Creating $PQC_ALGORITHM Parquet signing certificate for raspi-B..."
  openssl genpkey -algorithm "$PQC_ALGORITHM" -out "$B_DIR/signing.key"
  openssl req -new \
    -key "$B_DIR/signing.key" \
    -out "$B_DIR/signing.csr" \
    -subj "/C=$COUNTRY/O=$ORG/CN=$SIGNING_CN"

  write_signing_ext "$ext_file"
  sign_certificate "$B_DIR/signing.csr" "$B_DIR/signing.crt" "$ext_file"
  rm -f "$B_DIR/signing.csr" "$ext_file"
}

verify_certificates() {
  echo 'Verifying all certificates against the new Root CA...'
  openssl verify -CAfile "$CA_DIR/ca.crt" "$A_DIR/client.crt"
  openssl verify -CAfile "$CA_DIR/ca.crt" "$B_DIR/server.crt"
  openssl verify -CAfile "$CA_DIR/ca.crt" "$B_DIR/signing.crt"
}

print_summary() {
  cat <<EOF

Generated test certificates in:
  CA cert:       $CA_DIR/ca.crt
  CA key:        $CA_DIR/ca.key
  A cert:        $A_DIR/client.crt
  A key:         $A_DIR/client.key
  B cert:        $B_DIR/server.crt
  B key:         $B_DIR/server.key
  B signing cert: $B_DIR/signing.crt
  B signing key:  $B_DIR/signing.key

Root CA:
  Subject:       /C=$COUNTRY/O=$ORG/CN=$CA_CN
  Validity:      $DAYS_CA days

Parquet signing algorithm: $PQC_ALGORITHM
  Signing CN:    $SIGNING_CN

Current SAN configuration:
  A DNS:         $A_DNS_NAMES
  A IPs:         $A_IPS
  B DNS:         $B_DNS_NAMES
  B IPs:         $B_IPS

Set BASE_DIR explicitly to use another output directory, for example:
  BASE_DIR="$SCRIPT_DIR/test" ./generate_test_certs.sh
EOF
}

main() {
  ensure_openssl
  ensure_pqc_algorithm

  mkdir -p "$CA_DIR" "$A_DIR" "$B_DIR"
  umask 077

  if [[ -e "$CA_DIR/ca.key" || -e "$A_DIR/client.key" || -e "$B_DIR/server.key" || -e "$B_DIR/signing.key" ]]; then
    echo "Target directory already contains key material: $BASE_DIR" >&2
    echo 'Remove it first or choose another BASE_DIR.' >&2
    exit 1
  fi

  generate_root_ca
  generate_client_cert
  generate_server_cert
  generate_signing_cert
  verify_certificates
  print_summary
}

main "$@"
