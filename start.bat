@echo off
setlocal
chcp 65001 >nul
title AR 喪屍圍城 — 啟動器

cd /d "%~dp0"

echo.
echo   ==============================================
echo      AR 喪屍圍城  Upper-Body Immersive Siege
echo      多方向體感閃避 x 事件觸發式情緒遙測
echo   ==============================================
echo.

rem ── 找 Node.js ────────────────────────────────
where node >nul 2>nul
if errorlevel 1 (
  echo   [!] 找不到 Node.js。
  echo.
  echo   本專案需要一個本地 HTTP 伺服器，原因有二：
  echo     1. ES module 在 file:// 下會被瀏覽器封鎖
  echo     2. 鏡頭 getUserMedia 只允許 https 或 http://localhost
  echo.
  echo   請先安裝 Node.js: https://nodejs.org/  然後重新執行本檔案。
  echo.
  pause
  exit /b 1
)

set PORT=8080

echo   [1/2] 啟動本地伺服器（port %PORT%）…
start "ARZS-Server" /min cmd /c "node serve.js %PORT%"

rem 給伺服器一點時間綁定 port
timeout /t 2 /nobreak >nul

echo   [2/2] 開啟瀏覽器…
echo.
echo   網址：http://localhost:%PORT%/
echo   停止：關閉 "ARZS-Server" 視窗，或在此按 Ctrl+C
echo.

start "" "http://localhost:%PORT%/"

echo   服務持續執行中。按任意鍵結束並關閉伺服器。
pause >nul

taskkill /FI "WINDOWTITLE eq ARZS-Server*" /T /F >nul 2>nul
endlocal
