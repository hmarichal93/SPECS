from __future__ import annotations

import csv
import json
import subprocess
from subprocess import CalledProcessError
import sys
from pathlib import Path

import pandas as pd


def download_image(preview_url: str, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists() and output_path.stat().st_size > 0:
        return

    subprocess.run(
        ["wget", "-q", "-O", str(output_path), preview_url],
        check=True,
    )

def compute_relevancy_score(*, image_path: Path, description_path: str, backend: str) -> float:
    command: list[str] = [
        sys.executable,
        "scripts/run_readme_example.py",
        "--backend",
        backend,
        "--image-path",
        str(image_path),
        "--texts-file",
        str(description_path),
        "--output",
        "json",
    ]
    if backend == "clip":
        command.extend(["--clip-model", "ViT-B/32"])

    # Ensure the entire (possibly multi-line) description is treated as ONE caption.
    #print the command as a string
    command_string = " ".join(str(c) for c in command)
    print(command_string)
    proc = subprocess.run(
        command,
        capture_output=True,
        text=True,
        check=True
    )
    payload = json.loads(proc.stdout)
    return float(payload["mean"])


def write_description(description: str, output_path: Path) -> None:
    #remove the newlines from the description
    description = description.replace("\n", ".")
    description = description.replace("\t", " ")

    with open(output_path, "w") as f:
        f.write(description)
    return 

def _load_completed_project_ids(output_csv: Path) -> set[str]:
    if not output_csv.exists():
        return set()
    with output_csv.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None or "project_id" not in reader.fieldnames:
            return set()
        return {row["project_id"] for row in reader if row.get("project_id")}

def main(dataset_path: Path, *, limit: int | None = None) -> None:
    # CSV already includes a header row: project_id,description,preview_url
    df = pd.read_csv(dataset_path)
    if limit is not None:
        df = df.head(limit)
    images_path = Path("dataset/images")
    descriptions_path = Path("dataset/descriptions")
    images_path.mkdir(parents=True, exist_ok=True)
    descriptions_path.mkdir(parents=True, exist_ok=True)

    output_csv = Path("dataset/project-image-desc-scores.csv")
    completed = _load_completed_project_ids(output_csv)

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    file_exists = output_csv.exists()
    with output_csv.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["project_id", "specs_score", "clip_score", "longclip_openai_score"],
        )
        if not file_exists:
            writer.writeheader()
            f.flush()
        for _, row in df.iterrows():
            try: 
                project_id = row["project_id"]
                if project_id in completed:
                    continue
                description = row["description"]
                preview_url = row["preview_url"]
                output_image_path = images_path / f"{project_id}.jpg"
                description_path = descriptions_path / f"{project_id}.txt"
                download_image(preview_url, output_image_path)
                write_description(description, description_path)

                specs_score = compute_relevancy_score(
                    image_path=output_image_path, description_path=description_path, backend="specs"
                )
                clip_score = compute_relevancy_score(
                    image_path=output_image_path, description_path=description_path, backend="clip"
                )
                longclip_openai_score = compute_relevancy_score(
                    image_path=output_image_path,
                    description_path=description_path,
                    backend="longclip_openai",
                )

                writer.writerow(
                    {
                        "project_id": project_id,
                        "specs_score": specs_score,
                        "clip_score": clip_score,
                        "longclip_openai_score": longclip_openai_score,
                    }
                )
                f.flush()
                completed.add(project_id)
            except CalledProcessError as e:
                print(f"Error processing project {project_id}: {e}")
                continue
    return


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("dataset_path", nargs="?", default="dataset/project-image-desc.csv")
    parser.add_argument("--limit", type=int, default=None, help="Process only the first N rows (useful for smoke tests).")
    args = parser.parse_args()
    main(Path(args.dataset_path), limit=args.limit)