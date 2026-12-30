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

if [ "$(sysctl -n hw.optional.arm64 2>/dev/null)" != "1" ]; then
  echo "Aplikasi ini butuh Mac Apple Silicon (M1 ke atas). Mac Intel belum didukung."
  tahan
fi
# Terminal yang berjalan lewat Rosetta akan memasang paket Intel, jadi pindah dulu ke arm64.
if [ "$(uname -m)" != "arm64" ]; then
  exec arch -arm64 /bin/bash "$0"
fi
MACOS="$(sw_vers -productVersion)"
if [ "${MACOS%%.*}" -lt 14 ]; then
  echo "Aplikasi ini butuh macOS 14 ke atas. Mac ini memakai macOS $MACOS."
  tahan
fi

cd "$(dirname "$0")" || tahan
PATH="$PATH:/opt/homebrew/bin:/usr/local/bin"

if ! venv-app/bin/python -m pip --version >/dev/null 2>&1; then
  PY=""
  for v in 3.13 3.14 3.12 3.11 3.10; do
    for calon in "python$v" "/Library/Frameworks/Python.framework/Versions/$v/bin/python$v"; do
      if "$calon" -c 'import platform, sys; sys.exit(platform.machine() != "arm64")' >/dev/null 2>&1; then
        PY="$calon"
        break 2
      fi
    done
  done
  if [ -z "$PY" ]; then
    echo "Python yang cocok belum ada. Aplikasi ini butuh Python 3.10 sampai 3.14."
    echo "Halaman unduhan akan dibuka. Pasang Python 3.13, lalu dobel klik file ini lagi."
    open "https://www.python.org/downloads/macos/"
    tahan
  fi
  echo "Memakai $("$PY" --version)"
  "$PY" -m venv --clear venv-app || gagal
fi

if ! cmp -s requirements.txt venv-app/terpasang.txt; then
  echo "Mengunduh paket. Pertama kali bisa lama, tergantung internet..."
  venv-app/bin/python -m pip install --disable-pip-version-check -r requirements.txt || gagal
  cp requirements.txt venv-app/terpasang.txt
fi

echo "Membuka aplikasi. Jangan tutup jendela ini selama dipakai."
venv-app/bin/python app.py || {
  echo
  echo "Aplikasi berhenti. Kalau ada error di atas, kirim tulisannya untuk dicek."
  tahan
}
