#!/usr/bin/env python3
"""Visualize the MicroDuck apartment scene.

Two modes are supported:
- simple motion test: no policy, just a small scripted gait
- policy test: pass a local checkpoint .pt and the script will export it to ONNX,
  then launch the project's `scripts/infer_policy.py` directly against the apartment.

Examples:
    uv run python scripts/view_apartment.py --mode walk
    uv run python scripts/view_apartment.py --pt logs/rsl_rl/velocity/model_3000.pt --task velocity --lin-vel-x 0.25
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import mujoco
import mujoco.viewer

ROOT = Path(__file__).resolve().parents[1]
XML_PATH = ROOT / "src/mjlab_microduck/robot/microduck/scene_apartment.xml"


def export_checkpoint_to_onnx(task: str, checkpoint_path: str | Path, output_path: str | Path) -> Path:
    """Export a local .pt checkpoint to ONNX through the repo's export pipeline."""
    checkpoint_path = Path(checkpoint_path)
    output_path = Path(output_path)
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    from mjlab_microduck.export import ExportConfig, run_export

    cfg = ExportConfig(
        onnx_file=str(output_path),
        agent="trained",
        checkpoint_file=str(checkpoint_path),
        device="cpu",
    )
    result = run_export(task, cfg)
    return result.onnx_path


def run_policy_from_pt(
    checkpoint_path: str | Path,
    task: str,
    lin_vel_x: float = 0.25,
    lin_vel_y: float = 0.0,
    ang_vel_z: float = 0.0,
) -> None:
    """Export a .pt checkpoint to ONNX, then launch the normal policy inference viewer."""
    checkpoint_path = Path(checkpoint_path)
    with tempfile.TemporaryDirectory(prefix="microduck_export_") as tmpdir:
        onnx_path = Path(tmpdir) / "policy_walk.onnx"
        onnx_path = export_checkpoint_to_onnx(task, checkpoint_path, onnx_path)
        print(f"[view_apartment] Exported ONNX: {onnx_path}")

        cmd = [
            sys.executable,
            str(ROOT / "scripts" / "infer_policy.py"),
            "--walking",
            str(onnx_path),
            "--scene",
            str(XML_PATH),
            "--new-cmd-obs",
            "--lin-vel-x",
            str(lin_vel_x),
            "--lin-vel-y",
            str(lin_vel_y),
            "--ang-vel-z",
            str(ang_vel_z),
        ]
        print("[view_apartment] Launching inference:")
        print(" ".join(cmd))
        subprocess.run(cmd, check=True)


def set_stand_pose(model: mujoco.MjModel, data: mujoco.MjData) -> None:
    """Initialize the robot in a standing-like pose."""
    try:
        key_id = model.key_name2id("STAND")
        data.qpos[:] = model.key_qpos[key_id]
        if model.nu > 0:
            data.ctrl[:] = model.key_ctrl[key_id]
        mujoco.mj_forward(model, data)
        return
    except Exception:
        pass

    data.qpos[:] = 0.0
    data.qpos[2] = 0.12
    data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    if model.nu > 0:
        data.ctrl[:] = 0.0
    mujoco.mj_forward(model, data)


def test_motion(model: mujoco.MjModel, data: mujoco.MjData, mode: str) -> None:
    """Apply a small scripted gait for quick visual testing."""
    if mode == "stand":
        data.ctrl[:] = 0.0
        return

    t = data.time
    phase = 2.0 * np.pi * (t * 1.2)

    ctrl = np.zeros(model.nu)
    left = np.zeros(5)
    right = np.zeros(5)

    left[2] = -0.65 + 0.25 * np.sin(phase)
    left[3] = 0.80 + 0.25 * np.sin(phase + np.pi / 2.0)
    left[4] = -0.25 - 0.25 * np.sin(phase)

    right[2] = -0.65 + 0.25 * np.sin(phase + np.pi)
    right[3] = 0.80 + 0.25 * np.sin(phase + 3.0 * np.pi / 2.0)
    right[4] = -0.25 - 0.25 * np.sin(phase + np.pi)

    ctrl[5:9] = [0.05 * np.sin(phase), 0.0, 0.0, 0.0]
    ctrl[0:5] = left
    ctrl[9:14] = right

    data.ctrl[:] = ctrl[: model.nu]


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch the apartment scene and test robot motion or a local PT checkpoint.")
    parser.add_argument("--mode", choices=["stand", "walk"], default="walk", help="Simple scripted motion mode when no policy checkpoint is used.")
    parser.add_argument("--task", type=str, default="velocity", help="Task registry name used when exporting a local .pt checkpoint (default: velocity).")
    parser.add_argument("--pt", type=str, default=None, help="Path to a local checkpoint .pt to export and run as a policy in the apartment.")
    parser.add_argument("--lin-vel-x", type=float, default=0.25, help="Initial forward velocity command for a policy test.")
    parser.add_argument("--lin-vel-y", type=float, default=0.0, help="Initial lateral velocity command for a policy test.")
    parser.add_argument("--ang-vel-z", type=float, default=0.0, help="Initial yaw velocity command for a policy test.")
    args = parser.parse_args()

    if args.pt is not None:
        run_policy_from_pt(
            checkpoint_path=args.pt,
            task=args.task,
            lin_vel_x=args.lin_vel_x,
            lin_vel_y=args.lin_vel_y,
            ang_vel_z=args.ang_vel_z,
        )
        return

    model = mujoco.MjModel.from_xml_path(str(XML_PATH))
    data = mujoco.MjData(model)
    set_stand_pose(model, data)

    with mujoco.viewer.launch_passive(model, data) as viewer:
        viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        viewer.cam.lookat[:] = [0.0, 0.0, 0.55]
        viewer.cam.distance = 2.5
        viewer.cam.elevation = -20
        viewer.cam.azimuth = 150

        while viewer.is_running():
            test_motion(model, data, args.mode)
            mujoco.mj_step(model, data)
            viewer.sync()


if __name__ == "__main__":
    main()
