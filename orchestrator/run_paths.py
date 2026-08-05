"""
Shared run-directory helpers for the dual-scene demo.

The default run root is:
    outputs/demo_runs/<run_id>/

If --output-root is supplied it is treated as the selected run directory. A
literal "{run_id}" token inside the supplied path is expanded.
"""

from pathlib import Path


DEFAULT_RUN_ID = "jason_dual_scene_v1"


def repo_root():
    return Path(__file__).resolve().parents[1]


def resolve_run_root(run_id=DEFAULT_RUN_ID, output_root=None):
    run_id = run_id or DEFAULT_RUN_ID
    if output_root:
        raw = str(output_root).replace("{run_id}", run_id)
        path = Path(raw)
    else:
        path = repo_root() / "outputs" / "demo_runs" / run_id
    if not path.is_absolute():
        path = repo_root() / path
    return path.resolve()


def ensure_run_tree(run_root):
    run_root = Path(run_root)
    dirs = {
        "overview_trajectory": run_root / "overview" / "trajectory",
        "overview_frames": run_root / "overview" / "frames",
        "relative_trajectory": run_root / "relative" / "trajectory",
        "relative_frames": run_root / "relative" / "frames",
        "relative_perception": run_root / "relative" / "perception",
        "demo": run_root / "demo",
        "logs": run_root / "logs",
        "metadata": run_root / "metadata",
    }
    for path in dirs.values():
        path.mkdir(parents=True, exist_ok=True)
    return dirs


def stage_paths(run_root):
    run_root = Path(run_root)
    return {
        "overview_npz": run_root / "overview" / "trajectory" / "overview_scenario.npz",
        "overview_frames": run_root / "overview" / "frames",
        "overview_video": run_root / "overview" / "orbital_overview.mp4",
        "overview_preview_video": run_root / "overview" / "orbital_overview_preview.mp4",
        "relative_npz": run_root / "relative" / "trajectory" / "scenario.npz",
        "relative_frames": run_root / "relative" / "frames",
        "relative_labels": run_root / "relative" / "frames" / "labels.json",
        "relative_perception": run_root / "relative" / "perception",
        "acquisition_video": run_root / "demo" / "long_range.mp4",
        "camera_pov_video": run_root / "demo" / "camera_pov.mp4",
        "perception_outputs_video": run_root / "demo" / "perception_outputs.mp4",
        "final_story_video": run_root / "demo" / "final_story.mp4",
        "final_story_preview_video": run_root / "demo" / "final_story_preview.mp4",
        "thumbnail": run_root / "demo" / "final_story_thumbnail.png",
        "manifest": run_root / "metadata" / "run_manifest.json",
    }
