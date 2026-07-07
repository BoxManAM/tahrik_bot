@echo off
chcp 65001 >nul
title Тахрик — бот запущен
cd /d "%~dp0"

echo === Tahrik bot: запуск ===

where python >nul 2>nul
if errorlevel 1 (
    where py >nul 2>nul
    if errorlevel 1 (
        echo.
        echo Python не найден на компьютере.
        echo Скачай и установи Python 3.10 или новее с https://www.python.org/downloads/
        echo При установке обязательно поставь галочку "Add python.exe to PATH".
        echo После установки запусти этот файл (start.bat) ещё раз.
        echo.
        pause
        exit /b 1
    )
    set PY=py
) else (
    set PY=python
)

echo.
echo Устанавливаю зависимости (это может занять минуту при первом запуске)...
%PY% -m pip install --upgrade pip >nul
%PY% -m pip install -r requirements.txt
if errorlevel 1 (
    echo.
    echo Не получилось поставить зависимости. Смотри ошибку выше.
    pause
    exit /b 1
)

echo.
echo Запускаю бота...
echo При первом запуске Telegram попросит номер телефона и код из приложения — это нормально, вводи их прямо в это окно.
echo После входа тут появятся строки "Telegram: вошёл как..." и "Группа найдена..." — если обе зелёные (✅), бот реально работает.
echo НЕ ЗАКРЫВАЙ это окно, пока хочешь чтобы бот работал.
echo.
%PY% main.py

echo.
echo Бот остановлен.
pause
