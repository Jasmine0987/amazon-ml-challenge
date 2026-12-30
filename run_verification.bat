@echo off
cd C:\Users\LENOVO\amazon-ml-challenge

echo.
echo ===== STEP 1: Run all pytest tests =====
python -m pytest tests\ -v --tb=short
set ERRORLEVEL1=%ERRORLEVEL%

echo.
echo ===== STEP 2: Verify Phase 2 candidate generation =====
python -c "from src.candidate_generation import run_phase2; run_phase2()"
set ERRORLEVEL2=%ERRORLEVEL%

echo.
echo ===== STEP 3: Run Phase 6 final validation =====
python phase6_final_validation.py
set ERRORLEVEL3=%ERRORLEVEL%

echo.
if %ERRORLEVEL1%==0 if %ERRORLEVEL2%==0 if %ERRORLEVEL3%==0 (
    echo.
    echo ===== ALL 3 STEPS PASSED =====
    echo.
    echo Project is complete and submission-ready.
    echo.
    echo "Output files:"
    echo  - output/matching_results.tsv
    echo  - output/candidate_pairs.tsv
    echo  - reports/summary.json
) else (
    echo.
    echo ===== SOME STEPS FAILED =====
    echo Step 1 (tests): ERRORLEVEL=%ERRORLEVEL1%
    echo Step 2 (Phase 2): ERRORLEVEL=%ERRORLEVEL2%
    echo Step 3 (Phase 6): ERRORLEVEL=%ERRORLEVEL3%
)