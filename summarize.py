"""Summarize the archived simulation or a fresh evaluation."""
import csv
from statistics import mean
import sys

with open(sys.argv[1] if len(sys.argv) > 1 else "evidence/episode_summary.csv") as stream:
    rows = list(csv.DictReader(stream))
print("Successes", sum(int(r["success"]) for r in rows), "of", len(rows))
for key in ("final_error", "min_error", "allocation_ratio", "episode_length"):
    print(key, round(mean(float(r[key]) for r in rows), 4))
