# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""PR & local benchmark regression gate for speed, quality, splat count, and VRAM.

Runs the full 9-scene Mip-NeRF 360 suite by default across ultrafast, balanced,
and quality (27 runs), and compares results against either:
  - the checked-in docs/data CSV for the active GPU (default),
  - a saved baseline JSON/CSV (--baseline), or
  - a live A/B run of a Git ref such as master in a temporary worktree (--base).

Named ``--scenes`` suites: ``mipnerf360`` (default, 9 scenes), ``all`` (all 13
scenes: Mip-NeRF 360 + Tanks & Temples + Deep Blending), ``tandt`` (2), ``db``
(2), and ``quick`` (``bicycle,kitchen``).

Examples:
  python scripts/running/benchmark_check.py
  python scripts/running/benchmark_check.py --base master
  python scripts/running/benchmark_check.py --scenes all --base master
  python scripts/running/benchmark_check.py --scenes quick
  python scripts/running/benchmark_check.py --scenes stump --presets ultrafast
  python scripts/running/benchmark_check.py --save-baseline outputs/benchmarks/base.json
  python scripts/running/benchmark_check.py --compare base.json head.json
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import fmean
from typing import Literal, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
DATASET_ROOTS = ("360_v2", "360_extra_scenes", "tandt", "db")
MIPNERF360_SCENES = (
    "bicycle", "flowers", "garden", "stump", "treehill",
    "bonsai", "counter", "kitchen", "room",
)
TANDT_SCENES = ("train", "truck")
DB_SCENES = ("drjohnson", "playroom")
ALL_SCENES = MIPNERF360_SCENES + TANDT_SCENES + DB_SCENES
QUICK_SCENES = ("bicycle", "kitchen")
SCENE_SUITES: dict[str, tuple[str, ...]] = {
    "mipnerf360": MIPNERF360_SCENES,
    "tandt": TANDT_SCENES,
    "db": DB_SCENES,
    "all": ALL_SCENES,
    "quick": QUICK_SCENES,
}
DEFAULT_SCENES = MIPNERF360_SCENES
DEFAULT_PRESETS = ("ultrafast", "balanced", "quality")

Status = Literal["PASS", "WARN", "FAIL"]
_STATUS_ORDER = {"PASS": 0, "WARN": 1, "FAIL": 2}
_GIB = float(1024 ** 3)
_MIB = float(1024 ** 2)

# Maps exact adapter names to their checked-in baseline CSV under docs/data/.
_KNOWN_GPU_BASELINES = {
    "NVIDIA GeForce RTX 4090": "NVIDIA_GeForce_RTX_4090_presets_current.csv",
    "NVIDIA GeForce RTX 4080": "NVIDIA_GeForce_RTX_4080_presets.csv",
    "AMD Radeon RX 7900 XT": "AMD_Radeon_RX_7900_XT_presets.csv",
    "NVIDIA GeForce RTX 4050 Laptop GPU": "NVIDIA_GeForce_RTX_4050_Laptop_GPU_benchmarks.csv",
}


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class BenchmarkRow:
    preset: str
    scene: str
    train_loop_s: float
    psnr_db: float
    ssim: float
    final_gaussians: int
    vram_bytes: int | None = None
    sort_overflows: int = 0
    heldout_sort_overflows: int = 0
    steps: int = 0
    gpu: str = ""

    @property
    def key(self) -> tuple[str, str]:
        return (self.preset, self.scene)

    @property
    def vram_gib(self) -> float | None:
        return None if self.vram_bytes is None else self.vram_bytes / _GIB


@dataclass(frozen=True)
class Thresholds:
    """Regression gates per (preset, scene). Negative quality deltas mean worse."""

    time_warn_pct: float = 3.0
    time_fail_pct: float = 6.0
    psnr_warn_db: float = -0.05
    psnr_fail_db: float = -0.10
    ssim_warn: float = -0.0015
    ssim_fail: float = -0.0030
    splats_warn_pct: float = 5.0
    splats_fail_pct: float = 10.0
    vram_warn_mib: float = 64.0
    vram_fail_mib: float = 128.0


@dataclass(frozen=True)
class RowVerdict:
    preset: str
    scene: str
    baseline: BenchmarkRow
    candidate: BenchmarkRow
    time_delta_pct: float
    psnr_delta_db: float
    ssim_delta: float
    splats_delta_pct: float
    vram_delta_mib: float | None
    status: Status
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class ComparisonReport:
    verdicts: tuple[RowVerdict, ...]
    missing_in_baseline: tuple[tuple[str, str], ...]
    status: Status


# ---------------------------------------------------------------------------
# Loading, saving & GPU baseline discovery
# ---------------------------------------------------------------------------

def _optional_int(value: object) -> int | None:
    if value is None or value == "":
        return None
    return int(float(str(value)))


def load_rows(path: Path) -> list[BenchmarkRow]:
    """Load BenchmarkRows from either a checked-in CSV or a saved JSON snapshot."""
    if path.suffix.lower() == ".json":
        payload = json.loads(path.read_text(encoding="utf-8"))
        entries = payload["rows"] if isinstance(payload, dict) else payload
        return [
            BenchmarkRow(
                preset=str(r["preset"]),
                scene=str(r["scene"]),
                train_loop_s=float(r["train_loop_s"]),
                psnr_db=float(r["psnr_db"]),
                ssim=float(r["ssim"]),
                final_gaussians=int(r["final_gaussians"]),
                vram_bytes=_optional_int(r.get("vram_bytes")),
                sort_overflows=int(r.get("sort_overflows", 0)),
                heldout_sort_overflows=int(r.get("heldout_sort_overflows", 0)),
                steps=int(r.get("steps", 0)),
                gpu=str(r.get("gpu", "")),
            )
            for r in entries
        ]

    rows: list[BenchmarkRow] = []
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for r in csv.DictReader(stream):
            if not r.get("train_loop_s") or not r.get("psnr_db"):
                continue
            rows.append(
                BenchmarkRow(
                    preset=r["preset"].strip(),
                    scene=r["scene"].strip(),
                    train_loop_s=float(r["train_loop_s"]),
                    psnr_db=float(r["psnr_db"]),
                    ssim=float(r["ssim"]),
                    final_gaussians=int(float(r["final_gaussians"])),
                    vram_bytes=_optional_int(r.get("vram_usage_bytes")),
                    steps=int(float(r.get("steps", 0) or 0)),
                    gpu=r.get("gpu", "").strip(),
                )
            )
    return rows


def save_snapshot(path: Path, rows: Sequence[BenchmarkRow], metadata: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema": 1,
        "metadata": metadata,
        "rows": [asdict(row) for row in rows],
    }
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def find_default_baseline_csv(gpu_name: str, repo_root: Path = REPO_ROOT) -> Path | None:
    """Match an adapter name to its checked-in CSV under ``docs/data/``."""
    data_dir = repo_root / "docs" / "data"
    mapped = _KNOWN_GPU_BASELINES.get(gpu_name)
    if mapped and (data_dir / mapped).is_file():
        return data_dir / mapped
    tag = re.sub(r"[^A-Za-z0-9]+", "_", gpu_name).strip("_")
    for pattern in (f"{tag}_presets_current.csv", f"{tag}_presets.csv", f"{tag}_benchmarks.csv"):
        candidate = data_dir / pattern
        if candidate.is_file():
            return candidate
    return None


# ---------------------------------------------------------------------------
# Evaluation (pure logic)
# ---------------------------------------------------------------------------

def _worst(*statuses: Status) -> Status:
    return max(statuses, key=lambda s: _STATUS_ORDER[s])


def evaluate_row(
    baseline: BenchmarkRow,
    candidate: BenchmarkRow,
    thresholds: Thresholds = Thresholds(),
) -> RowVerdict:
    time_pct = (candidate.train_loop_s - baseline.train_loop_s) / baseline.train_loop_s * 100.0
    psnr_db = candidate.psnr_db - baseline.psnr_db
    ssim_delta = candidate.ssim - baseline.ssim
    splats_pct = (
        (candidate.final_gaussians - baseline.final_gaussians)
        / max(1, baseline.final_gaussians)
        * 100.0
    )
    vram_mib = (
        (candidate.vram_bytes - baseline.vram_bytes) / _MIB
        if baseline.vram_bytes is not None and candidate.vram_bytes is not None
        else None
    )

    status: Status = "PASS"
    reasons: list[str] = []

    if candidate.sort_overflows > 0 or candidate.heldout_sort_overflows > 0:
        status = "FAIL"
        reasons.append(
            f"sort overflows (train={candidate.sort_overflows}, heldout={candidate.heldout_sort_overflows})"
        )

    if time_pct > thresholds.time_fail_pct:
        status = _worst(status, "FAIL")
        reasons.append(f"train time {time_pct:+.1f}% (limit +{thresholds.time_fail_pct:g}%)")
    elif time_pct > thresholds.time_warn_pct:
        status = _worst(status, "WARN")
        reasons.append(f"train time {time_pct:+.1f}% (warn +{thresholds.time_warn_pct:g}%)")

    if psnr_db < thresholds.psnr_fail_db:
        status = _worst(status, "FAIL")
        reasons.append(f"PSNR {psnr_db:+.3f} dB (limit {thresholds.psnr_fail_db:+.2f} dB)")
    elif psnr_db < thresholds.psnr_warn_db:
        status = _worst(status, "WARN")
        reasons.append(f"PSNR {psnr_db:+.3f} dB (warn {thresholds.psnr_warn_db:+.2f} dB)")

    if ssim_delta < thresholds.ssim_fail:
        status = _worst(status, "FAIL")
        reasons.append(f"SSIM {ssim_delta:+.4f} (limit {thresholds.ssim_fail:+.4f})")
    elif ssim_delta < thresholds.ssim_warn:
        status = _worst(status, "WARN")
        reasons.append(f"SSIM {ssim_delta:+.4f} (warn {thresholds.ssim_warn:+.4f})")

    if abs(splats_pct) > thresholds.splats_fail_pct:
        status = _worst(status, "FAIL")
        reasons.append(f"splats {splats_pct:+.1f}% (limit +/-{thresholds.splats_fail_pct:g}%)")
    elif abs(splats_pct) > thresholds.splats_warn_pct:
        status = _worst(status, "WARN")
        reasons.append(f"splats {splats_pct:+.1f}% (warn +/-{thresholds.splats_warn_pct:g}%)")

    if vram_mib is not None:
        if vram_mib > thresholds.vram_fail_mib:
            status = _worst(status, "FAIL")
            reasons.append(f"VRAM {vram_mib:+.0f} MiB (limit +{thresholds.vram_fail_mib:g} MiB)")
        elif vram_mib > thresholds.vram_warn_mib:
            status = _worst(status, "WARN")
            reasons.append(f"VRAM {vram_mib:+.0f} MiB (warn +{thresholds.vram_warn_mib:g} MiB)")

    return RowVerdict(
        preset=candidate.preset,
        scene=candidate.scene,
        baseline=baseline,
        candidate=candidate,
        time_delta_pct=time_pct,
        psnr_delta_db=psnr_db,
        ssim_delta=ssim_delta,
        splats_delta_pct=splats_pct,
        vram_delta_mib=vram_mib,
        status=status,
        reasons=tuple(reasons),
    )


def compare_rows(
    baseline: Sequence[BenchmarkRow],
    candidate: Sequence[BenchmarkRow],
    thresholds: Thresholds = Thresholds(),
) -> ComparisonReport:
    base_by_key = {row.key: row for row in baseline}
    verdicts: list[RowVerdict] = []
    missing: list[tuple[str, str]] = []
    for row in candidate:
        ref = base_by_key.get(row.key)
        if ref is None:
            missing.append(row.key)
            continue
        verdicts.append(evaluate_row(ref, row, thresholds))

    overall: Status = "PASS"
    for verdict in verdicts:
        overall = _worst(overall, verdict.status)
    if not verdicts:
        overall = "FAIL"
    return ComparisonReport(
        verdicts=tuple(verdicts),
        missing_in_baseline=tuple(missing),
        status=overall,
    )


# ---------------------------------------------------------------------------
# Execution (subprocess training runs & optional git worktree A/B)
# ---------------------------------------------------------------------------

def scene_downsample(scene: str) -> int:
    if scene in ("drjohnson", "playroom"):
        return 1
    if scene in ("bonsai", "counter", "kitchen", "room", "train", "truck"):
        return 2
    return 4


def find_scene_dir(scene: str, repo_root: Path = REPO_ROOT) -> Path:
    for group in DATASET_ROOTS:
        candidate = repo_root / "datasets" / group / scene
        if candidate.is_dir():
            return candidate
    searched = ", ".join(f"datasets/{g}/{scene}" for g in DATASET_ROOTS)
    raise FileNotFoundError(f"Scene {scene!r} not found (searched: {searched})")


def source_fingerprint(repo_root: Path) -> tuple[str, str]:
    """Return ``(short_git_rev, short_source_sha256)`` for ``src/trainer`` and ``shaders``."""
    rev = subprocess.check_output(
        ["git", "rev-parse", "--short=10", "HEAD"], cwd=repo_root, text=True
    ).strip()
    tracked = subprocess.check_output(
        ["git", "ls-files", "-co", "--exclude-standard", "-z", "--", "src/trainer", "shaders"],
        cwd=repo_root,
    )
    digest = hashlib.sha256()
    for raw in sorted(filter(None, tracked.split(b"\x00"))):
        path = repo_root / raw.decode("utf-8")
        if path.is_file():
            digest.update(raw + b"\x00" + hashlib.sha256(path.read_bytes()).digest())
    return rev, digest.hexdigest()[:10]


def probe_gpu(backend: str, python_exe: str = sys.executable) -> str:
    code = (
        "import sys; from trainer.backend.compute.device import create_device; "
        "d = create_device(backend=sys.argv[1]); print(d.info.adapter_name); d.close()"
    )
    out = subprocess.check_output([python_exe, "-c", code, backend], text=True)
    return out.strip().splitlines()[-1].strip()


def _wait_for_cooldown(max_celsius: float | None, timeout_s: float = 300.0) -> None:
    if max_celsius is None:
        return
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            out = subprocess.run(
                ["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=10, check=False,
            )
            temp = float(out.stdout.split()[0])
        except (OSError, ValueError, IndexError, subprocess.SubprocessError):
            return
        if temp <= max_celsius:
            return
        time.sleep(5.0)


def _row_from_run_dir(run_dir: Path, preset: str, scene: str) -> BenchmarkRow:
    report = json.loads((run_dir / "run_report.json").read_text(encoding="utf-8"))
    psnr_json = json.loads((run_dir / "test_psnr.json").read_text(encoding="utf-8"))
    quality = report["quality"]
    return BenchmarkRow(
        preset=preset,
        scene=scene,
        train_loop_s=float(report["timing"]["train_wall_s"]),
        psnr_db=float(quality["psnr_srgb"]),
        ssim=float(quality["ssim_srgb"]),
        final_gaussians=int(report["model"]["n_gaussians"]),
        vram_bytes=_optional_int(psnr_json.get("vram_usage_bytes")),
        sort_overflows=int(psnr_json.get("sort_overflows", 0)),
        heldout_sort_overflows=int(psnr_json.get("heldout_sort_overflows", 0)),
        steps=int(report["iters_completed"]),
        gpu=str(report.get("device", {}).get("adapter_name", "")),
    )


def _ensure_src_on_path() -> None:
    src_dir = str((REPO_ROOT / "src").resolve())
    if src_dir not in sys.path:
        sys.path.insert(0, src_dir)


def _preset_uses_stbn(preset: str) -> bool:
    _ensure_src_on_path()
    from trainer.frontend.settings import PRESETS

    return float(PRESETS.get(preset, {}).get("stbn_pixel_fraction", 1.0)) < 1.0


def ensure_stbn_assets(dataset_root: Path = REPO_ROOT, code_root: Path | None = None) -> Path:
    """Ensure NVIDIA's STBN volume exists in ``dataset_root/.stbn`` (downloading if absent)
    and mirror ``.stbn`` into ``code_root`` when running from a detached git worktree."""
    _ensure_src_on_path()
    from trainer.backend.render.stbn_table import nvidia_volume_path
    from trainer.frontend.stbn_download import ensure_nvidia_volume, is_valid_nvidia_volume

    src_stbn = dataset_root / ".stbn"
    volume_path = ensure_nvidia_volume(src_stbn)
    if code_root is not None and code_root.resolve() != dataset_root.resolve():
        dst_stbn = code_root / ".stbn"
        if not is_valid_nvidia_volume(nvidia_volume_path(dst_stbn)):
            shutil.copytree(src_stbn, dst_stbn, dirs_exist_ok=True)
    return volume_path


def run_suite(
    code_root: Path,
    scenes: Sequence[str],
    presets: Sequence[str],
    *,
    dataset_root: Path = REPO_ROOT,
    backend: str = "vulkan",
    seed: int = 42,
    force: bool = False,
    cooldown_c: float | None = None,
    python_exe: str = sys.executable,
) -> tuple[list[BenchmarkRow], str]:
    """Run ``presets x scenes`` headless using the trainer at ``code_root``."""
    rev, src_hash = source_fingerprint(code_root)
    tag = f"{rev}_{src_hash}"
    env = dict(os.environ)
    src_dir = str((code_root / "src").resolve())
    existing_pypath = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{src_dir}{os.pathsep}{existing_pypath}" if existing_pypath else src_dir

    stbn_ready = False
    rows: list[BenchmarkRow] = []
    for preset in presets:
        for scene in scenes:
            scene_dir = find_scene_dir(scene, dataset_root)
            run_name = f"benchcheck_{tag}_{backend}_{preset}_{scene}_s{seed}"
            run_dir = dataset_root / "outputs" / "train" / run_name
            report_file = run_dir / "run_report.json"
            psnr_file = run_dir / "test_psnr.json"

            if not (report_file.is_file() and psnr_file.is_file()) or force:
                if not stbn_ready and _preset_uses_stbn(preset):
                    ensure_stbn_assets(dataset_root=dataset_root, code_root=code_root)
                    stbn_ready = True
                _wait_for_cooldown(cooldown_c)
                print(f"[benchmark_check] running {preset}/{scene} ({tag}, {backend})...", flush=True)
                cmd = [
                    python_exe, "-m", "trainer.frontend.app",
                    "--scene", str(scene_dir),
                    "--downsample", str(scene_downsample(scene)),
                    "--preset", preset,
                    "--backend", backend,
                    "--seed", str(seed),
                    "--no-viewer",
                    "--evaluation",
                    "--final-test-psnr",
                    "--log-every", "0",
                    "--eval-every", "0",
                    "--preview-every", "0",
                    "--no-write-ground-truths",
                    "--run-report",
                    "--run-name", run_name,
                ]
                proc = subprocess.run(cmd, cwd=dataset_root, env=env, check=False)
                if proc.returncode != 0 or not report_file.is_file() or not psnr_file.is_file():
                    raise RuntimeError(
                        f"Training run failed for {preset}/{scene} (exit={proc.returncode})"
                    )
            else:
                print(f"[benchmark_check] cached  {preset}/{scene} ({tag}, {backend})", flush=True)

            rows.append(_row_from_run_dir(run_dir, preset, scene))
    return rows, f"{rev} ({src_hash})"


def run_git_ref(
    ref: str,
    scenes: Sequence[str],
    presets: Sequence[str],
    *,
    repo_root: Path = REPO_ROOT,
    backend: str = "vulkan",
    seed: int = 42,
    force: bool = False,
    cooldown_c: float | None = None,
    python_exe: str = sys.executable,
) -> tuple[list[BenchmarkRow], str]:
    """Check out ``ref`` into a temporary git worktree, run the sentinel suite, then remove it."""
    tmp_dir = Path(tempfile.mkdtemp(prefix="perfgs-bench-base-"))
    worktree = tmp_dir / "wt"
    try:
        subprocess.run(
            ["git", "worktree", "add", "--detach", str(worktree), ref],
            cwd=repo_root, check=True,
        )
        rows, tag = run_suite(
            worktree, scenes, presets,
            dataset_root=repo_root, backend=backend, seed=seed,
            force=force, cooldown_c=cooldown_c, python_exe=python_exe,
        )
        wt_cache = worktree / ".stbn" / "cache"
        if wt_cache.is_dir():
            shutil.copytree(wt_cache, repo_root / ".stbn" / "cache", dirs_exist_ok=True)
        return rows, f"{ref} @ {tag}"
    finally:
        subprocess.run(
            ["git", "worktree", "remove", "--force", str(worktree)],
            cwd=repo_root, check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        shutil.rmtree(tmp_dir, ignore_errors=True)


# ---------------------------------------------------------------------------
# Reporting (Markdown for terminal + PR comments)
# ---------------------------------------------------------------------------

def _fmt_splats(count: int) -> str:
    return f"{count / 1e6:.2f}M"


def _fmt_vram(row: BenchmarkRow, delta_mib: float | None) -> str:
    if row.vram_gib is None:
        return "-"
    if delta_mib is None:
        return f"{row.vram_gib:.2f} GiB"
    return f"{row.vram_gib:.2f} GiB ({delta_mib:+.0f} MiB)"


def format_markdown(
    report: ComparisonReport,
    *,
    baseline_label: str,
    candidate_label: str,
    gpu: str = "",
    backend: str = "",
) -> str:
    lines: list[str] = []
    meta_parts = [p for p in (gpu, backend) if p]
    meta = f" ({', '.join(meta_parts)})" if meta_parts else ""
    lines.append(f"### Benchmark Gate: **{report.status}**{meta}")
    lines.append("")
    lines.append(f"- **Baseline:** `{baseline_label}`")
    lines.append(f"- **Candidate:** `{candidate_label}`")
    lines.append("")
    lines.append(
        "| Preset | Scene | Time | PSNR | SSIM | Splats | VRAM | Status |"
    )
    lines.append("| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |")

    by_preset: dict[str, list[RowVerdict]] = defaultdict(list)
    for v in report.verdicts:
        by_preset[v.preset].append(v)
        c = v.candidate
        lines.append(
            f"| {v.preset} | {v.scene} "
            f"| {c.train_loop_s:.2f} s ({v.time_delta_pct:+.1f}%) "
            f"| {c.psnr_db:.2f} dB ({v.psnr_delta_db:+.2f}) "
            f"| {c.ssim:.4f} ({v.ssim_delta:+.4f}) "
            f"| {_fmt_splats(c.final_gaussians)} ({v.splats_delta_pct:+.1f}%) "
            f"| {_fmt_vram(c, v.vram_delta_mib)} "
            f"| **{v.status}** |"
        )

    # Preset summary rows when a preset covers multiple scenes.
    for preset, items in by_preset.items():
        if len(items) < 2:
            continue
        mean_t = fmean(v.candidate.train_loop_s for v in items)
        mean_dt = fmean(v.time_delta_pct for v in items)
        mean_p = fmean(v.candidate.psnr_db for v in items)
        mean_dp = fmean(v.psnr_delta_db for v in items)
        mean_s = fmean(v.candidate.ssim for v in items)
        mean_ds = fmean(v.ssim_delta for v in items)
        mean_g = int(round(fmean(v.candidate.final_gaussians for v in items)))
        mean_dg = fmean(v.splats_delta_pct for v in items)
        vrams = [v.vram_delta_mib for v in items if v.vram_delta_mib is not None]
        vram_cell = "-"
        if all(v.candidate.vram_gib is not None for v in items):
            mean_v = fmean(v.candidate.vram_gib for v in items if v.candidate.vram_gib is not None)
            vram_cell = (
                f"{mean_v:.2f} GiB ({fmean(vrams):+.0f} MiB)" if vrams else f"{mean_v:.2f} GiB"
            )
        p_status = _worst(*(v.status for v in items))
        lines.append(
            f"| **{preset}** | *mean ({len(items)})* "
            f"| **{mean_t:.2f} s ({mean_dt:+.1f}%)** "
            f"| **{mean_p:.2f} dB ({mean_dp:+.2f})** "
            f"| **{mean_s:.4f} ({mean_ds:+.4f})** "
            f"| **{_fmt_splats(mean_g)} ({mean_dg:+.1f}%)** "
            f"| **{vram_cell}** "
            f"| **{p_status}** |"
        )

    issues = [v for v in report.verdicts if v.reasons]
    if issues:
        lines.append("")
        lines.append("**Flags:**")
        for v in issues:
            lines.append(f"- `{v.preset}/{v.scene}` (**{v.status}**): {'; '.join(v.reasons)}")

    if report.missing_in_baseline:
        missing_str = ", ".join(f"{p}/{s}" for p, s in report.missing_in_baseline)
        lines.append("")
        lines.append(f"*Note: skipped {missing_str} (not present in baseline).*")

    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _split_csv_arg(value: str) -> list[str]:
    return [part.strip() for part in value.split(",") if part.strip()]


def resolve_scenes(value: str) -> list[str]:
    """Expand suite names (``mipnerf360``, ``all``, ``tandt``, ``db``, ``quick``) and deduplicate."""
    resolved: list[str] = []
    for token in _split_csv_arg(value):
        suite = SCENE_SUITES.get(token.lower())
        if suite is not None:
            resolved.extend(suite)
        else:
            resolved.append(token)
    return list(dict.fromkeys(resolved))


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Check speed, quality, splat count, and VRAM regressions against a baseline.",
    )
    ap.add_argument(
        "--scenes",
        default="mipnerf360",
        help=(
            "Comma-separated scene names or suites: mipnerf360 (default, 9 scenes), "
            "all (13 scenes across Mip-NeRF 360 + T&T + DB), tandt, db, quick (bicycle,kitchen)."
        ),
    )
    ap.add_argument(
        "--presets",
        default=",".join(DEFAULT_PRESETS),
        help=f"Comma-separated presets (default: {','.join(DEFAULT_PRESETS)}).",
    )
    ap.add_argument("--backend", default="vulkan", choices=("vulkan", "d3d12"))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--base", default=None, help="Git ref (e.g. master) for live same-GPU A/B comparison.")
    ap.add_argument("--baseline", type=Path, default=None, help="Baseline CSV or JSON snapshot to compare against.")
    ap.add_argument("--save-baseline", type=Path, default=None, help="Save current run as a JSON baseline and exit.")
    ap.add_argument(
        "--compare",
        nargs=2,
        type=Path,
        metavar=("BASELINE", "CANDIDATE"),
        help="Offline comparison of two existing CSV/JSON files (no GPU runs).",
    )
    ap.add_argument("--markdown", type=Path, default=None, help="Optional file path to write the Markdown report.")
    ap.add_argument("--force", action="store_true", help="Re-run scenes even if cached under outputs/train/.")
    ap.add_argument("--cooldown-c", type=float, default=None, help="Wait for GPU temp <= C before each run (NVIDIA).")
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    thresholds = Thresholds()

    # Mode 1: offline diff between two files.
    if args.compare is not None:
        base_path, cand_path = args.compare
        base_rows = load_rows(base_path)
        cand_rows = load_rows(cand_path)
        report = compare_rows(base_rows, cand_rows, thresholds)
        gpu = next((r.gpu for r in cand_rows if r.gpu), "")
        md = format_markdown(
            report, baseline_label=str(base_path), candidate_label=str(cand_path), gpu=gpu,
        )
        print(md, end="")
        if args.markdown is not None:
            args.markdown.parent.mkdir(parents=True, exist_ok=True)
            args.markdown.write_text(md, encoding="utf-8")
        return 0 if report.status != "FAIL" else 1

    scenes = resolve_scenes(args.scenes)
    presets = _split_csv_arg(args.presets)
    gpu = probe_gpu(args.backend)

    # Mode 2: save a fresh baseline snapshot.
    if args.save_baseline is not None:
        rows, tag = run_suite(
            REPO_ROOT, scenes, presets,
            backend=args.backend, seed=args.seed, force=args.force, cooldown_c=args.cooldown_c,
        )
        save_snapshot(
            args.save_baseline,
            rows,
            {"gpu": gpu, "backend": args.backend, "seed": args.seed, "source": tag},
        )
        print(f"[benchmark_check] saved {len(rows)} rows -> {args.save_baseline}")
        return 0

    # Mode 3 / 4: live run vs --base worktree, explicit --baseline, or auto-detected GPU CSV.
    if args.base is not None:
        base_rows, base_label = run_git_ref(
            args.base, scenes, presets,
            backend=args.backend, seed=args.seed, force=args.force, cooldown_c=args.cooldown_c,
        )
    else:
        baseline_path = args.baseline or find_default_baseline_csv(gpu)
        if baseline_path is None:
            print(
                f"error: no checked-in baseline CSV matches GPU {gpu!r}. "
                "Run with --base master or create one with --save-baseline.",
                file=sys.stderr,
            )
            return 2
        base_rows = load_rows(baseline_path)
        try:
            base_label = baseline_path.resolve().relative_to(REPO_ROOT).as_posix()
        except ValueError:
            base_label = str(baseline_path)
        base_keys = {row.key for row in base_rows}
        missing_keys = [(p, s) for p in presets for s in scenes if (p, s) not in base_keys]
        if missing_keys:
            missing_scenes = list(dict.fromkeys(s for _, s in missing_keys))
            if len(missing_keys) == len(missing_scenes) * len(presets):
                missing_desc = f"scene(s): {', '.join(missing_scenes)}"
            else:
                missing_desc = ", ".join(f"{p}/{s}" for p, s in missing_keys)
            print(
                f"error: baseline {base_label!r} is missing {missing_desc}. "
                "Use --base master for a live A/B comparison, or --scenes mipnerf360.",
                file=sys.stderr,
            )
            return 2

    cand_rows, cand_tag = run_suite(
        REPO_ROOT, scenes, presets,
        backend=args.backend, seed=args.seed, force=args.force, cooldown_c=args.cooldown_c,
    )
    report = compare_rows(base_rows, cand_rows, thresholds)
    md = format_markdown(
        report,
        baseline_label=base_label,
        candidate_label=f"HEAD @ {cand_tag}",
        gpu=gpu,
        backend=args.backend,
    )
    print("\n" + md, end="")
    if args.markdown is not None:
        args.markdown.parent.mkdir(parents=True, exist_ok=True)
        args.markdown.write_text(md, encoding="utf-8")
    return 0 if report.status != "FAIL" else 1


if __name__ == "__main__":
    raise SystemExit(main())
