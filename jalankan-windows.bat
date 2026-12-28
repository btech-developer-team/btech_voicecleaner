@echo off
cd /d "%~dp0"
if exist venv-app\Scripts\python.exe goto pasang

set VERSI=
for %%v in (3.10 3.11 3.12 3.14 3.13) do (
  py -%%v -c "import sys" >nul 2>&1 && set VERSI=%%v
)
if "%VERSI%"=="" goto tanpa_python
echo Memakai Python %VERSI%
py -%VERSI% -m venv venv-app || goto gagal

:pasang
fc /b requirements.txt venv-app\terpasang.txt >nul 2>&1 && goto buka
echo Mengunduh paket. Pertama kali bisa lama, tergantung internet...
venv-app\Scripts\python -m pip install --disable-pip-version-check -r requirements.txt || goto gagal
copy /y requirements.txt venv-app\terpasang.txt >nul

:buka
echo Membuka aplikasi. Jangan tutup jendela ini selama dipakai.
venv-app\Scripts\python app.py
pause
exit /b

:tanpa_python
echo.
echo Python yang cocok belum ada. Aplikasi ini butuh Python 3.10 sampai 3.14.
echo Python 3.15 belum didukung salah satu paketnya.
echo Pasang dengan perintah ini, lalu jalankan file ini lagi:
echo.
echo     winget install -e --id Python.Python.3.13
echo.
pause
exit /b 1

:gagal
echo.
echo Pemasangan gagal. Kirim tulisan error di atas untuk dicek.
pause
exit /b 1
