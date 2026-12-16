"""Extract Task002_Pancreas (CT.zip and GroundTruth) from archive (1).zip quickly."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import os
from pathlib import Path
from typing import List, Optional, Set, Tuple
import zipfile

from tqdm import tqdm


def _extract_single_ct(args: Tuple[str, str, str, int]) -> str:
    """Worker to extract one .nii/.nii.gz entry from CT.zip."""
    ct_zip_str, member_name, target_str, expected_size = args
    target = Path(target_str)
    if target.exists() and target.stat().st_size == expected_size:
        return target.name

    with zipfile.ZipFile(ct_zip_str, "r") as zf:
        with zf.open(member_name, "r") as src, open(target, "wb") as dst:
            while True:
                chunk = src.read(8 * 1024 * 1024)
                if not chunk:
                    break
                dst.write(chunk)
    return target.name


def _extract_ct_zip(
    ct_zip_path: Path,
    ct_out_dir: Path,
    matched_stems: Optional[Set[str]] = None,
    max_cases: Optional[int] = None,
    workers: int = 0,
) -> int:
    """Extract .nii/.nii.gz CT scans in parallel while skipping .keepkaggle."""
    ct_out_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(ct_zip_path, "r") as zf:
        members = [
            info
            for info in zf.infolist()
            if not info.is_dir() and not info.filename.endswith(".keepkaggle")
        ]

    if matched_stems is not None:
        members = [
            info
            for info in members
            if Path(info.filename).name.replace(".nii.gz", "").replace(".nii", "") in matched_stems
        ]

    members.sort(key=lambda i: Path(i.filename).name)
    if max_cases is not None:
        members = members[:max_cases]

    if not members:
        return 0

    tasks: List[Tuple[str, str, str, int]] = [
        (
            str(ct_zip_path),
            info.filename,
            str(ct_out_dir / Path(info.filename).name),
            info.file_size,
        )
        for info in members
    ]

    if workers <= 0:
        workers = min(6, max(1, (os.cpu_count() or 2) // 2))

    if workers == 1 or len(tasks) <= 2:
        for task in tqdm(tasks, desc="Extracting CT volumes"):
            _extract_single_ct(task)
        return len(tasks)

    extracted = 0
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(_extract_single_ct, task) for task in tasks]
        for fut in tqdm(as_completed(futures), total=len(futures), desc=f"Extracting CT volumes ({workers} workers)"):
            fut.result()
            extracted += 1
    return extracted


def extract_task002_pancreas(
    archive_path: Optional[Path],
    output_dir: Path,
    task_prefix: str = "Task002_Pancreas",
    keep_ct_zip: bool = False,
    matched_only: bool = True,
    max_cases: Optional[int] = None,
    workers: int = 0,
) -> Path:
    """Extract Task002_Pancreas CT volumes and GroundTruth .pkl masks."""
    task_dir = Path(output_dir) / task_prefix
    gt_dir = task_dir / "GroundTruth"
    ct_dir = task_dir / "CT"
    gt_dir.mkdir(parents=True, exist_ok=True)
    ct_dir.mkdir(parents=True, exist_ok=True)

    ct_zip_target = task_dir / "CT.zip"

    if archive_path is not None and Path(archive_path).exists():
        archive_path = Path(archive_path)
        with zipfile.ZipFile(archive_path, "r") as outer:
            gt_prefix = f"{task_prefix}/GroundTruth/"
            ct_zip_entry = f"{task_prefix}/CT.zip"
            meta_entries = [
                f"{task_prefix}/Readme.md",
                f"{task_prefix}/metadata.json",
            ]

            gt_members = [
                info
                for info in outer.infolist()
                if info.filename.startswith(gt_prefix) and not info.is_dir()
            ]
            for info in tqdm(gt_members, desc="Extracting GroundTruth .pkl"):
                target = gt_dir / Path(info.filename).name
                if not (target.exists() and target.stat().st_size == info.file_size):
                    with outer.open(info, "r") as src, open(target, "wb") as dst:
                        dst.write(src.read())

            for meta_name in meta_entries:
                if meta_name in outer.namelist():
                    target = task_dir / Path(meta_name).name
                    if not target.exists():
                        with outer.open(meta_name, "r") as src, open(target, "wb") as dst:
                            dst.write(src.read())

            if ct_zip_entry in outer.namelist():
                ct_info = outer.getinfo(ct_zip_entry)
                if not (ct_zip_target.exists() and ct_zip_target.stat().st_size == ct_info.file_size):
                    print(f"Streaming {ct_zip_entry} ({ct_info.file_size / (1024**3):.2f} GB)...")
                    with outer.open(ct_info, "r") as src, open(ct_zip_target, "wb") as dst:
                        pbar = tqdm(
                            total=ct_info.file_size,
                            unit="B",
                            unit_scale=True,
                            desc="Extracting CT.zip",
                        )
                        while True:
                            chunk = src.read(8 * 1024 * 1024)
                            if not chunk:
                                break
                            dst.write(chunk)
                            pbar.update(len(chunk))
                        pbar.close()
            elif not ct_zip_target.exists():
                raise FileNotFoundError(f"{ct_zip_entry} not found inside {archive_path}")

    if not ct_zip_target.exists():
        raise FileNotFoundError(f"CT.zip not found at {ct_zip_target} and --archive not provided.")

    matched_stems: Optional[Set[str]] = None
    if matched_only:
        gt_files = [p for p in gt_dir.iterdir() if p.is_file() and p.suffix == ".pkl"]
        if gt_files:
            matched_stems = {p.stem for p in gt_files}
            print(f"Filtering CT extraction to {len(matched_stems)} GroundTruth-matched volumes.")

    count = _extract_ct_zip(
        ct_zip_target,
        ct_dir,
        matched_stems=matched_stems,
        max_cases=max_cases,
        workers=workers,
    )
    print(f"Extracted {count} CT files into {ct_dir}")
    if not keep_ct_zip and ct_zip_target.exists():
        ct_zip_target.unlink()

    return task_dir


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract Task002_Pancreas CT and GroundTruth from archive (1).zip."
    )
    parser.add_argument("--archive", type=Path, default=None, help="Path to archive (1).zip")
    parser.add_argument("--out-dir", type=Path, default=Path("data/raw"), help="Output directory")
    parser.add_argument("--keep-ct-zip", action="store_true", help="Keep intermediate CT.zip")
    parser.add_argument("--all-ct", action="store_true", help="Extract all CT volumes, not just GT-matched")
    parser.add_argument("--max-cases", type=int, default=None, help="Optional limit on CT volumes")
    parser.add_argument("--workers", type=int, default=0, help="Parallel decompression workers (0=auto)")
    args = parser.parse_args()

    task_dir = extract_task002_pancreas(
        archive_path=args.archive,
        output_dir=args.out_dir,
        keep_ct_zip=args.keep_ct_zip,
        matched_only=not args.all_ct,
        max_cases=args.max_cases,
        workers=args.workers,
    )
    print(f"Done. Task directory ready at: {task_dir}")


if __name__ == "__main__":
    main()
