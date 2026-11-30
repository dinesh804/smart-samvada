#!/usr/bin/env python3
"""Build a cautious, read-only draft annotation manifest for Smart Samvada.

Scans dataset/A for video files and writes two new files under metadata/A:
  - annotation_manifest_draft.csv
  - annotation_manifest_summary.json

Original videos and existing metadata are not modified.
Filename-derived labels are suggestions only and require human verification.
"""

from __future__ import annotations

import csv
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from config import PROJECT_ROOT, LETTER_A_VIDEO_DIR, ANNOTATION_MANIFEST_PATH

VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
VARIANT_RE = re.compile(r"^(?P<label>.+)_\(Sign_(?P<number>\d+)\)$", re.IGNORECASE)
CONTENT_SUFFIXES = (
    ("_(Sign_and_Explanation)", "sign_and_explanation"),
    ("_(Explanation)", "explanation"),
)
QUALIFIER_RE = re.compile(r"^(?P<base>.+)_\((?P<qualifier>[^()]+)\)$")


def parse_filename(stem: str) -> dict[str, str]:
    """Extract conservative filename hints without discarding raw naming."""
    candidate_label = stem
    content_type = "unspecified"
    variant_number = ""
    qualifier = ""

    variant_match = VARIANT_RE.match(candidate_label)
    if variant_match:
        candidate_label = variant_match.group("label")
        variant_number = variant_match.group("number")
        content_type = "sign_variant"
    else:
        for suffix, parsed_type in CONTENT_SUFFIXES:
            if candidate_label.lower().endswith(suffix.lower()):
                candidate_label = candidate_label[: -len(suffix)]
                content_type = parsed_type
                break

    # Record any remaining trailing parenthetical qualifier, but keep it in
    # candidate_label. It may be meaningful to the sign name (e.g. AAP/Math).
    qualifier_match = QUALIFIER_RE.match(candidate_label)
    if qualifier_match:
        qualifier = qualifier_match.group("qualifier")

    return {
        "candidate_label": candidate_label,
        "candidate_content_type": content_type,
        "sign_variant_number": variant_number,
        "filename_qualifier": qualifier,
    }


def main() -> int:
    project_root = PROJECT_ROOT
    dataset_dir = LETTER_A_VIDEO_DIR
    output_dir = ANNOTATION_MANIFEST_PATH.parent

    if not dataset_dir.is_dir():
        print(f"ERROR: Dataset folder not found: {dataset_dir}", file=sys.stderr)
        print("Run this script from the Smart Samvada project root.", file=sys.stderr)
        return 2

    videos = sorted(
        path for path in dataset_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in VIDEO_EXTENSIONS
    )

    rows: list[dict[str, str]] = []
    label_counts: Counter[str] = Counter()
    content_counts: Counter[str] = Counter()
    variant_counts: Counter[str] = Counter()
    grouped_files: dict[str, list[str]] = defaultdict(list)

    for video in videos:
        parsed = parse_filename(video.stem)
        label = parsed["candidate_label"]
        label_counts[label] += 1
        content_counts[parsed["candidate_content_type"]] += 1
        if parsed["sign_variant_number"]:
            variant_counts[parsed["sign_variant_number"]] += 1
        grouped_files[label].append(video.name)

        rows.append({
            "relative_video_path": str(video.relative_to(project_root)),
            "filename": video.name,
            "raw_stem": video.stem,
            **parsed,
            "signer_id": "",
            "verified_label": "",
            "annotation_status": "needs_human_verification",
        })

    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = ANNOTATION_MANIFEST_PATH
    json_path = output_dir / "annotation_manifest_summary.json"

    fieldnames = [
        "relative_video_path", "filename", "raw_stem", "candidate_label",
        "candidate_content_type", "sign_variant_number", "filename_qualifier",
        "signer_id", "verified_label", "annotation_status",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    repeated_groups = {
        label: names for label, names in sorted(grouped_files.items())
        if len(names) > 1
    }
    summary = {
        "dataset_directory": str(dataset_dir.relative_to(project_root)),
        "video_file_count": len(videos),
        "unique_candidate_label_count": len(label_counts),
        "candidate_content_type_counts": dict(sorted(content_counts.items())),
        "sign_variant_number_counts": dict(sorted(variant_counts.items())),
        "repeated_candidate_label_groups": repeated_groups,
        "important_note": (
            "All labels are filename-derived suggestions, not verified ISL annotations. "
            "Signer IDs are blank because they cannot safely be inferred from filenames. "
            "Original videos and existing metadata were not modified."
        ),
        "manifest_csv": str(csv_path.relative_to(project_root)),
    }
    json_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print("Draft annotation manifest created.")
    print(f"Video files scanned: {len(videos)}")
    print(f"Unique candidate labels: {len(label_counts)}")
    print("Content-type counts:")
    for key, value in sorted(content_counts.items()):
        print(f"  {key}: {value}")
    print("Sign-variant counts:")
    if variant_counts:
        for key, value in sorted(variant_counts.items(), key=lambda item: int(item[0])):
            print(f"  Sign_{key}: {value}")
    else:
        print("  none detected")
    print(f"CSV: {csv_path}")
    print(f"Summary: {json_path}")
    print("Reminder: candidate labels are unverified; inspect videos before training.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
