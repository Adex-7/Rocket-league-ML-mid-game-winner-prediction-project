"""
Batch-run rl_feature_extractor.py over a folder of rattletrap JSON replays
and write one CSV with one row per replay.

Usage:
    python batch_extract.py /path/to/replays_folder output_features.csv 150

The third arg (target elapsed seconds) is optional, defaults to 150 (2:30).
"""
import sys
import os
import csv
import traceback

from rl_feature_extractor import extract_features


def main(folder, out_csv, target_elapsed_seconds=150):
    files = [f for f in os.listdir(folder) if f.lower().endswith(".json")]
    print(f"Found {len(files)} json files in {folder}")

    rows = []
    errors = []
    for i, fname in enumerate(files):
        path = os.path.join(folder, fname)
        try:
            feats = extract_features(path, target_elapsed_seconds=target_elapsed_seconds)
            feats["replay_file"] = fname
            rows.append(feats)
        except Exception as e:
            errors.append((fname, str(e)))
            traceback.print_exc()
        if (i + 1) % 50 == 0:
            print(f"  processed {i+1}/{len(files)}")

    if not rows:
        print("No rows extracted, nothing to write.")
        return

    fieldnames = list(rows[0].keys())
    with open(out_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nWrote {len(rows)} rows to {out_csv}")
    if errors:
        print(f"{len(errors)} files failed:")
        for fname, err in errors[:20]:
            print(f"  {fname}: {err}")
        if len(errors) > 20:
            print(f"  ... and {len(errors) - 20} more")


if __name__ == "__main__":
    folder = sys.argv[1] if len(sys.argv) > 1 else "."
    out_csv = sys.argv[2] if len(sys.argv) > 2 else "features.csv"
    target = int(sys.argv[3]) if len(sys.argv) > 3 else 150
    main(folder, out_csv, target)
