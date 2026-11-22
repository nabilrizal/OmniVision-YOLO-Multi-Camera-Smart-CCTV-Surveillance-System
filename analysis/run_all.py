import os
import subprocess
import sys

BASE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(BASE)
PYTHON = os.path.join(ROOT, "yolo-arc", "bin", "python")


def run(script, *args):
    cmd = [PYTHON, os.path.join(BASE, script), *args]
    print("\n" + "=" * 80)
    print(" ".join(cmd))
    print("=" * 80)
    subprocess.run(cmd, check=False, cwd=ROOT)


def main():
    run("simulate_filters.py")
    run("analyze_speed_log.py", "analysis/output/synthetic_speed_log.csv", "--track-id", "1", "--fs", "10", "--cutoff", "1.0")
    run("sweep_filters.py", "analysis/output/synthetic_speed_log.csv", "--track-id", "1", "--fs", "10", "--cutoff", "1.0")
    run("traffic_flicker.py", "analysis/output/synthetic_traffic_log.csv")
    run("analyze_image_preprocessing.py")
    run("analyze_sampling_aliasing.py", "analysis/output/synthetic_speed_log.csv", "--track-id", "1")
    print("\nAll requested analysis scripts have been executed.")


if __name__ == "__main__":
    main()
