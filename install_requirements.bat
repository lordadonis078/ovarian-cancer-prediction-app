@echo off
echo ================================================
echo Installing Ovarian Cancer ML Dependencies
echo ================================================
echo.

python -m pip install --upgrade pip
python -m pip install numpy pandas scikit-learn xgboost matplotlib seaborn tqdm
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu

echo.
echo ================================================
echo ✅ Installation Complete!
echo ================================================
echo.
python -c "import numpy, pandas, sklearn, xgboost, torch; print('✅ All packages ready!')"
pause
