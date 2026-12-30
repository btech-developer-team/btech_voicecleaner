# BTech Voice Cleaner

Mengambil suara ucapan dari video atau audio, lalu membersihkan musik, noise, dan jeda. Semua diproses di laptop sendiri.

Butuh Python 3.10 sampai 3.14 (disarankan 3.13). Saat pertama kali dibuka, aplikasi mengunduh paket dan model, jadi perlu internet dan bisa lama.

## Mac

Butuh Apple Silicon (M1 ke atas) dan macOS 14 ke atas.

1. Ambil aplikasinya lewat `git clone` atau ZIP dari GitHub, lalu ekstrak.
2. Dobel klik `jalankan-mac.command`.
3. Kalau Python belum ada, halaman unduhannya terbuka sendiri. Pasang Python 3.13, lalu dobel klik lagi.

Kalau macOS memblokir file ini, buka **System Settings > Privacy & Security**, klik **Open Anyway**, lalu setujui. Cukup sekali.

Kalau muncul pesan tidak punya izin (biasanya karena file disalin langsung dari Windows), buka Terminal, ketik `chmod +x ` diikuti spasi, seret file `jalankan-mac.command` ke Terminal, lalu tekan Enter.

## Windows

Dobel klik `jalankan-windows.bat`.

## Selama dipakai

Aplikasi terbuka di browser. Jangan tutup jendela Terminal atau Command Prompt selama dipakai. Hasil tersimpan di folder `hasil`.
