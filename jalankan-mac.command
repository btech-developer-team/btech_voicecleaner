#!/bin/bash
# Dobel klik file ini di Finder untuk membuka aplikasi.

tahan() {
  echo
  read -r -p "Tekan Enter untuk menutup..." _
  exit 1
}

gagal() {
  echo
  echo "Pemasangan gagal. Kirim tulisan error di atas untuk dicek."
  tahan
}

# Deteksi Apple Silicon vs Intel
if [ "$(sysctl -n hw.optional.arm64 2>/dev/null)" = "1" ]; then
  TARGET_ARCH="arm64"
  # Terminal yang berjalan lewat Rosetta akan memasang paket Intel, jadi pindah dulu ke arm64.
  if [ "$(uname -m)" != "arm64" ]; then
    exec arch -arm64 /bin/bash "$0"
  fi
else
  TARGET_ARCH="x86_64"
fi

# Cek versi minimum macOS (10.15 Catalina)
MACOS="$(sw_vers -productVersion)"
MACOS_MAJOR="${MACOS%%.*}"
MACOS_MINOR="$(echo "$MACOS" | cut -d. -f2)"
if [ "$MACOS_MAJOR" -lt 10 ] || { [ "$MACOS_MAJOR" -eq 10 ] && [ "${MACOS_MINOR:-0}" -lt 15 ]; }; then
  echo "Aplikasi ini butuh macOS 10.15 (Catalina) ke atas. Mac ini memakai macOS $MACOS."
  tahan
fi

cd "$(dirname "$0")" || tahan
PATH="$PATH:/opt/homebrew/bin:/usr/local/bin"

# Pilih profil requirements dan versi Python sesuai arsitektur & versi macOS
if [ "$TARGET_ARCH" = "x86_64" ]; then
  REQ_FILE="requirements.txt"
  PY_VERSIONS="3.12 3.11 3.10"
  PY_HINT="Python 3.10 sampai 3.12 (disarankan 3.12)"
  PROFILE_LABEL="Intel x86_64 (macOS $MACOS)"
elif [ "$MACOS_MAJOR" -lt 14 ]; then
  REQ_FILE="requirements-mac-legacy.txt"
  PY_VERSIONS="3.12 3.11 3.10 3.13"
  PY_HINT="Python 3.10 sampai 3.12 (disarankan 3.12)"
  PROFILE_LABEL="Apple Silicon arm64 legacy (macOS $MACOS)"
else
  REQ_FILE="requirements.txt"
  PY_VERSIONS="3.13 3.14 3.12 3.11 3.10"
  PY_HINT="Python 3.10 sampai 3.14 (disarankan 3.13)"
  PROFILE_LABEL="Apple Silicon arm64 (macOS $MACOS)"
fi

echo "Profil terdeteksi: $PROFILE_LABEL"

# Pastikan venv-app ada dan sesuai arsitektur target
NEED_VENV=0
if ! venv-app/bin/python -m pip --version >/dev/null 2>&1; then
  NEED_VENV=1
elif ! venv-app/bin/python -c "import platform, sys; sys.exit(platform.machine() != '$TARGET_ARCH')" >/dev/null 2>&1; then
  echo "Environment sebelumnya berbeda arsitektur, membuat ulang venv-app..."
  NEED_VENV=1
fi

if [ "$NEED_VENV" -eq 1 ]; then
  PY=""
  for v in $PY_VERSIONS; do
    for calon in "python$v" "/Library/Frameworks/Python.framework/Versions/$v/bin/python$v"; do
      if "$calon" -c "import platform, sys; sys.exit(platform.machine() != '$TARGET_ARCH')" >/dev/null 2>&1; then
        PY="$calon"
        break 2
      fi
    done
  done
  if [ -z "$PY" ]; then
    echo "Python yang cocok belum ada. Untuk Mac ini butuh $PY_HINT."
    echo "Halaman unduhan akan dibuka. Pasang Python yang sesuai, lalu dobel klik file ini lagi."
    open "https://www.python.org/downloads/macos/"
    tahan
  fi
  echo "Memakai $("$PY" --version)"
  "$PY" -m venv --clear venv-app || gagal
fi

# Tandai profil + isi requirements supaya otomatis install ulang jika profil/paket berubah
STAMP_FILE="venv-app/terpasang.txt"
CURRENT_STAMP="$(printf '%s:%s\n' "$TARGET_ARCH" "$REQ_FILE"; cat "$REQ_FILE")"
if [ ! -f "$STAMP_FILE" ] || [ "$(cat "$STAMP_FILE")" != "$CURRENT_STAMP" ]; then
  echo "Mengunduh paket ($REQ_FILE). Pertama kali bisa lama, tergantung internet..."
  venv-app/bin/python -m pip install --disable-pip-version-check --upgrade pip >/dev/null 2>&1 || true
  venv-app/bin/python -m pip install --disable-pip-version-check -r "$REQ_FILE" || gagal
  printf '%s' "$CURRENT_STAMP" > "$STAMP_FILE"
fi

echo "Membuka aplikasi. Jangan tutup jendela ini selama dipakai."
venv-app/bin/python app.py || {
  echo
  echo "Aplikasi berhenti. Kalau ada error di atas, kirim tulisannya untuk dicek."
  tahan
}
