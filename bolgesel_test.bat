@echo off
setlocal
set PYTHONUTF8=1
set "LIST=%~dp0video-testleri\liste.csv"
if not "%~1"=="" set "LIST=%~f1"
if not exist "%LIST%" (
    echo Liste bulunamadi. docs\VIDEO_TEST.md dosyasina bakin.
    pause
    exit /b 1
)
cd /d "%~dp0backend"
echo R3D-18 - Bolgesel analiz (2/4). Videolar gercek hizinda oynatilacak. Kamera acilmayacak.
python -B -u replay_test.py "%LIST%" --regional --open
if errorlevel 1 (
    echo Test tamamlanamadi. Yukaridaki hatayi kontrol edin.
    pause
    exit /b 1
)
