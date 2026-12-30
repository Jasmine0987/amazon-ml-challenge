#!/usr/bin/env python3
"""Verification script: run all 3 checks for project completion."""
import subprocess
import sys

def run_step(name, cmd):
    print(f"\n===== {name} =====")
    result = subprocess.run(cmd, shell=True, capture_output=True, text=True, cwd=r"C:\Users\LENOVO\amazon-ml-challenge")
    print(result.stdout[-500:] if len(result.stdout) > 500 else result.stdout)
    print(result.stderr[-500:] if len(result.stderr) > 500 else result.stderr)
    return result.returncode == 0

print("=" * 60)
print("PROJECT VERIFICATION - 3 STEPS")
print("=" * 60)

# Step 1: All tests pass
step1 = run_step(
    "STEP 1: Run all pytest tests",
    "python -m pytest tests\\ -v --tb=short"
)

# Step 2: Phase 2 candidate generation
step2 = run_step(
    "STEP 2: Verify Phase 2 candidate generation",
    "python -c \"from src.candidate_generation import run_phase2; run_phase2()\""
)

# Step 3: Phase 6 final validation
step3 = run_step(
    "STEP 3: Run Phase 6 final validation",
    "python phase6_final_validation.py"
)

print("\n" + "=" * 60)
if step1 and step2 and step3:
    print("✅ ALL 3 STEPS PASSED")
    print("Project is complete and submission-ready.")
    print("\nOutput files:")
    print("  - output/matching_results.tsv")
    print("  - output/candidate_pairs.tsv")
    print("  - reports/summary.json")
else:
    print("⚠️  SOME STEPS FAILED")
    if not step1: print("  - Step 1 (tests) failed")
    if not step2: print("  - Step 2 (Phase 2) failed")
    if not step3: print("  - Step 3 (Phase 6) failed")
print("=" * 60)