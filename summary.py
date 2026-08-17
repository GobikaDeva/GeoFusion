#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
GeoFusionNet Fusion Log Analyzer

Reads the original inference log and generates

1. fusion_summary.csv
2. fusion_statistics.txt
3. fusion_analysis.json

The original log file is NEVER modified.
"""

import re
import csv
import json
import argparse
from pathlib import Path
from statistics import mean


def parse_log(log_file):

    scans = {}

    current_scan = None

    with open(log_file, "r", encoding="utf-8", errors="ignore") as f:

        for line in f:

            ##########################################################
            # Detect scan
            ##########################################################

            m = re.search(r"scan(\d+)", line)

            if m:
                current_scan = f"scan{m.group(1)}"

                if current_scan not in scans:
                    scans[current_scan] = {
                        "initial_valid": None,
                        "after_depth": None,
                        "after_reprojection": None,
                        "after_depth_error": None,
                        "after_occlusion": None,
                        "after_normal": None,
                        "confidence_mean": None,
                        "top1_mean": None,
                        "top2_mean": None,
                        "entropy": None,
                        "saved_points": None
                    }

            if current_scan is None:
                continue

            ##########################################################
            # Filtering stages
            ##########################################################

            if "Initial valid:" in line:
                scans[current_scan]["initial_valid"] = int(line.split(":")[-1])

            elif "After depth:" in line:
                scans[current_scan]["after_depth"] = int(line.split(":")[-1])

            elif "After reprojection:" in line:
                scans[current_scan]["after_reprojection"] = int(line.split(":")[-1])

            elif "After depth error:" in line:
                scans[current_scan]["after_depth_error"] = int(line.split(":")[-1])

            elif "After occlusion:" in line:
                scans[current_scan]["after_occlusion"] = int(line.split(":")[-1])

            elif "After normal:" in line:
                scans[current_scan]["after_normal"] = int(line.split(":")[-1])

            ##########################################################
            # Confidence
            ##########################################################

            elif "Top1 Mean" in line:
                scans[current_scan]["top1_mean"] = float(line.split(":")[-1])

            elif "Top2 Mean" in line:
                scans[current_scan]["top2_mean"] = float(line.split(":")[-1])

            elif "Confidence Mean" in line:
                scans[current_scan]["confidence_mean"] = float(line.split(":")[-1])

            elif "Entropy:" in line:
                scans[current_scan]["entropy"] = float(line.split(":")[-1])

            ##########################################################
            # Final points
            ##########################################################

            elif "[SUCCESS] Saved" in line:

                m = re.search(r"Saved\s+(\d+)\s+points", line)

                if m:
                    scans[current_scan]["saved_points"] = int(m.group(1))

    return scans


##########################################################
# CSV
##########################################################

def save_csv(scans, output):

    fields = [
        "scan",
        "initial_valid",
        "after_depth",
        "after_reprojection",
        "after_depth_error",
        "after_occlusion",
        "after_normal",
        "top1_mean",
        "top2_mean",
        "confidence_mean",
        "entropy",
        "saved_points"
    ]

    with open(output, "w", newline="") as f:

        writer = csv.DictWriter(f, fieldnames=fields)

        writer.writeheader()

        for scan in sorted(scans):

            row = {"scan": scan}
            row.update(scans[scan])

            writer.writerow(row)


##########################################################
# Statistics
##########################################################

def save_statistics(scans, outfile):

    saved = [v["saved_points"] for v in scans.values()
             if v["saved_points"] is not None]

    conf = [v["confidence_mean"] for v in scans.values()
            if v["confidence_mean"] is not None]

    top = max(scans.items(),
              key=lambda x: x[1]["saved_points"] or 0)

    bottom = min(scans.items(),
                 key=lambda x: x[1]["saved_points"]
                 if x[1]["saved_points"] is not None else 99999999)

    with open(outfile, "w") as f:

        f.write("=" * 60 + "\n")
        f.write("GeoFusionNet Fusion Summary\n")
        f.write("=" * 60 + "\n\n")

        f.write(f"Total scans           : {len(scans)}\n")

        if saved:
            f.write(f"Average points        : {mean(saved):.1f}\n")
            f.write(f"Maximum points        : {max(saved)}\n")
            f.write(f"Minimum points        : {min(saved)}\n")

        if conf:
            f.write(f"Average confidence    : {mean(conf):.4f}\n")

        f.write("\n")

        f.write(f"Best scan             : {top[0]} ({top[1]['saved_points']})\n")
        f.write(f"Worst scan            : {bottom[0]} ({bottom[1]['saved_points']})\n")

        f.write("\n")

        f.write("=" * 60 + "\n")
        f.write("Low Reconstruction Scans (<20k)\n")
        f.write("=" * 60 + "\n")

        for scan in sorted(scans):

            pts = scans[scan]["saved_points"]

            if pts is not None and pts < 20000:
                f.write(f"{scan:10s} {pts:8d}\n")


##########################################################
# JSON
##########################################################

def save_json(scans, outfile):

    with open(outfile, "w") as f:
        json.dump(scans, f, indent=4)


##########################################################
# Main
##########################################################

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--log",
        required=True,
        help="Original inference log"
    )

    parser.add_argument(
        "--output_dir",
        default="fusion_report"
    )

    args = parser.parse_args()

    out = Path(args.output_dir)
    out.mkdir(exist_ok=True)

    scans = parse_log(args.log)

    save_csv(
        scans,
        out / "fusion_summary.csv"
    )

    save_statistics(
        scans,
        out / "fusion_statistics.txt"
    )

    save_json(
        scans,
        out / "fusion_analysis.json"
    )

    print("\nAnalysis completed.")
    print(f"Reports written to {out}")


if __name__ == "__main__":
    main()