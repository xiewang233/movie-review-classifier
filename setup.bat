@echo off
chcp 65001 >nul
REM 一键补装 movie-review-classifier 所需依赖（在已有的 yolov8 conda 环境里）
REM 不创建新环境，所有包都装到 yolov8 里。

set PYTHON=C:\ProgramData\miniconda3\envs\yolov8\python.exe

echo === check python ===
"%PYTHON%" --version || goto :error

echo.
echo === torch / cuda check ===
"%PYTHON%" -c "import torch; print('torch:', torch.__version__); print('cuda available:', torch.cuda.is_available()); print('device:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU only')"

echo.
echo === pip install transformers etc. ===
"%PYTHON%" -m pip install -r requirements.txt || goto :error

echo.
echo === verify ===
"%PYTHON%" -c "import transformers, sklearn, pandas, tqdm; print('transformers:', transformers.__version__); print('sklearn:', sklearn.__version__); print('pandas:', pandas.__version__)"

echo.
echo DONE.
exit /b 0

:error
echo FAILED, see messages above.
exit /b 1
