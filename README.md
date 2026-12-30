---
title: BTech Voice Cleaner
emoji: 🎙️
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: "6.34.0"
python_version: "3.11"
app_file: app.py
pinned: false
---

# BTech Voice Cleaner

Mengambil suara ucapan dari video atau audio, lalu membersihkan musik, noise, dan jeda. Semua diproses di laptop sendiri.

Butuh Python 3.10 sampai 3.14 (disarankan 3.13). Saat pertama kali dibuka, aplikasi mengunduh paket dan model, jadi perlu internet dan bisa lama.

## Mac

Mendukung Apple Silicon maupun Intel dengan profil otomatis:

| Perangkat & OS | Python yang dipakai | Catatan |
|---|---|---|
| Apple Silicon (M1+) & macOS 14+ | 3.10–3.14 (disarankan 3.13) | Paket terbaru |
| Apple Silicon (M1+) & macOS 11–13 | 3.10–3.12 (disarankan 3.12) | Profil `requirements-mac-legacy.txt` |
| Intel (`x86_64`) & macOS 10.15+ | 3.10–3.12 (disarankan 3.12) | Otomatis pin `torch==2.2.2` & `ctranslate2<=4.3.1` |

Peredam noise: Apple Silicon dengan macOS 14+ memakai `pyrnnoise`. Mac Intel dan macOS 11–13 memakai filter `arnndn` dari FFmpeg bawaan aplikasi, karena `pyrnnoise` tidak tersedia di sana. Modelnya, `model/sh.rnnn`, berasal dari [GregorR/rnnoise-models](https://github.com/GregorR/rnnoise-models) (somnolent-hogwash).

1. Ambil aplikasinya lewat `git clone` atau ZIP dari GitHub, lalu ekstrak.
2. Dobel klik `jalankan-mac.command`.
3. Kalau Python belum ada, halaman unduhannya terbuka sendiri. Pasang versi Python yang sesuai, lalu dobel klik lagi.

Kalau macOS memblokir file ini, buka **System Settings > Privacy & Security**, klik **Open Anyway**, lalu setujui. Cukup sekali.

Kalau muncul pesan tidak punya izin (biasanya karena file disalin langsung dari Windows), buka Terminal, ketik `chmod +x ` diikuti spasi, seret file `jalankan-mac.command` ke Terminal, lalu tekan Enter.

## Windows

Dobel klik `jalankan-windows.bat`.

## Selama dipakai

Aplikasi terbuka di browser. Jangan tutup jendela Terminal atau Command Prompt selama dipakai. Hasil tersimpan di folder `hasil`.
