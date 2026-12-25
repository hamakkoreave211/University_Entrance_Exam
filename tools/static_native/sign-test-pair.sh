#!/usr/bin/env bash
set -euo pipefail
# CI-only test certificate; never use or load a production/user signing key.
key="$RUNNER_TEMP/isolated-storage-test.p12"
rm -f -- "$key"
keytool -genkeypair -alias synthetic -keyalg RSA -keysize 2048 -validity 7 \
  -keystore "$key" -storetype PKCS12 -storepass android -keypass android \
  -dname 'CN=Synthetic Android storage test' -noprompt
signer="$ANDROID_HOME/build-tools/35.0.0/apksigner"
for pair in 1 2; do
  if [[ "$pair" == 1 ]]; then input="$1"; output="$2"; else input="$3"; output="$4"; fi
  test -s "$input"
  "$signer" sign --ks "$key" --ks-type PKCS12 --ks-key-alias synthetic --ks-pass pass:android --out "$output" "$input"
  "$signer" verify --print-certs "$output" > "$output.certificate.txt"
done
a=$(grep 'certificate SHA-256 digest:' "$2.certificate.txt")
b=$(grep 'certificate SHA-256 digest:' "$4.certificate.txt")
test -n "$a" && test "$a" = "$b"
rm -f -- "$key"
