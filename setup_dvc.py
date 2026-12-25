#!/usr/bin/env python3
"""
DVC Data Versioning Setup Script.

Run this ONCE to initialize DVC and version your dataset.
Then every time data changes, run it again to track the new version.

Usage:
    python setup_dvc.py
"""

import os
import subprocess
import sys


def run_cmd(cmd: str, description: str) -> bool:
    """Run a shell command and print result."""
    print(f"\n{description}")
    print(f"   $ {cmd}")
    result = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    if result.returncode == 0:
        print(f"   Success")
        if result.stdout.strip():
            print(f"   {result.stdout.strip()}")
    else:
        print(f"   Error: {result.stderr.strip()}")
    return result.returncode == 0


def main():
    print("=" * 60)
    print("  DVC Data Versioning Setup — Heart Disease MLOps")
    print("=" * 60)

    # Check data exists
    if not os.path.exists("data/raw/heart.csv"):
        print("\nERROR: data/raw/heart.csv not found!")
        print("   Please download from Kaggle first.")
        sys.exit(1)

    # Initialize git if not already done
    if not os.path.exists(".git"):
        run_cmd("git init", "Initialize Git repository")

    # Initialize DVC
    run_cmd("dvc init", "Initialize DVC")

    # Track the dataset
    run_cmd("dvc add data/raw/heart.csv", "Track dataset with DVC (v1)")

    # Add .gitignore from DVC
    run_cmd("git add data/raw/.gitignore data/raw/heart.csv.dvc", "Stage DVC files")
    run_cmd('git commit -m "data: track heart.csv v1 with DVC"', "Commit data tracking")

    # Track processed data after pipeline runs
    if os.path.exists("data/processed/heart_cleaned.csv"):
        run_cmd("dvc add data/processed/heart_cleaned.csv", "Track processed data")
        run_cmd("git add data/processed/", "Stage processed data DVC files")
        run_cmd(
            'git commit -m "data: track processed data with DVC"',
            "Commit processed data",
        )

    if os.path.exists("data/features/heart_features.csv"):
        run_cmd("dvc add data/features/heart_features.csv", "Track feature data")
        run_cmd("git add data/features/", "Stage feature data DVC files")
        run_cmd(
            'git commit -m "data: track engineered features with DVC"',
            "Commit features",
        )

    print("\n" + "=" * 60)
    print("DVC Setup Complete!")
    print("\nUseful DVC commands:")
    print("  dvc status          — check if data has changed")
    print("  dvc repro           — reproduce the pipeline")
    print("  git log --oneline   — see data version history")
    print("=" * 60)


if __name__ == "__main__":
    main()
