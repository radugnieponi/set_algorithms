@echo off
chcp 65001 > nul

echo Сборка C++ части в main.exe с OpenMP...
g++ main.cpp -O2 -std=c++17 -fopenmp -DUSE_OPENMP -o main.exe

if errorlevel 1 (
    echo Ошибка сборки. Проверьте, что MinGW g++ с OpenMP установлен и добавлен в PATH.
    pause
    exit /b 1
)

echo Готово: main.exe создан.
echo Запуск интерфейса...
python main.py
pause
