@echo off
chcp 65001 >nul
REM 用 demo 数据跑通训练流程：生成数据 -> 训练 -> 评估 -> 单条预测

set PYTHON=C:\ProgramData\miniconda3\envs\yolov8\python.exe
cd /d "%~dp0"

echo === 1. generate demo data ===
"%PYTHON%" demo_data.py || goto :error

echo.
echo === 2. train ===
"%PYTHON%" -m src.train --train data\train.csv --dev data\dev.csv --test data\test.csv ^
    --pretrained bert-base-chinese --max_len 128 --batch_size 16 --epochs 3 --lr 2e-5 ^
    --output_dir checkpoints || goto :error

echo.
echo === 3. evaluate on test set ===
"%PYTHON%" -m src.evaluate --data data\test.csv --checkpoint checkpoints\best.pt || goto :error

echo.
echo === 4. predict a single sentence ===
"%PYTHON%" -m src.predict --checkpoint checkpoints\best.pt --text "这部电影剧情扎实、演员演技在线，强烈推荐！" || goto :error

echo.
echo DONE.
exit /b 0

:error
echo FAILED.
exit /b 1
