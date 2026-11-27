"""Isolated Python-3.10 Headless LIBERO MuJoCo Worker (invoked via `uv run --python 3.10`).

Communicates with the parent PyTorch/CUDA process via line-delimited JSON commands on stdin/stdout and binary `.npz`
frame buffers in `/tmp`, avoiding any `robosuite==1.4` / `numpy<2` conflicts with Colab's Python 3.12 environment.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")


def _ensure_libero_config(libero_repo_root: Path) -> None:
    cfg_dir = Path.home() / ".libero"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    cfg_file = cfg_dir / "config.yaml"
    base = libero_repo_root / "libero" / "libero"
    datasets_dir = libero_repo_root / "datasets"
    datasets_dir.mkdir(parents=True, exist_ok=True)
    cfg_text = (
        f"benchmark_root: {base}\n"
        f"bddl_files: {base / 'bddl_files'}\n"
        f"init_states: {base / 'init_files'}\n"
        f"datasets: {datasets_dir}\n"
        f"assets: {base / 'assets'}\n"
    )
    cfg_file.write_text(cfg_text)


def main() -> None:
    libero_root = Path(sys.argv[1]).resolve()
    _ensure_libero_config(libero_root)
    sys.path.insert(0, str(libero_root))

    import numpy as np
    from libero.libero import benchmark
    from libero.libero.envs import OffScreenRenderEnv

    env = None
    bench_dict = benchmark.get_benchmark_dict()

    def _obs_payload(obs: dict, out_npz: str) -> dict:
        # Flip vertically (`[::-1]`) so images are upright matching `LIBERO-Cosmos-Policy`
        prim = np.ascontiguousarray(obs["agentview_image"][::-1])
        wrist = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1])
        gripper_qpos = np.asarray(obs["robot0_gripper_qpos"], dtype=np.float32)
        eef_pos = np.asarray(obs["robot0_eef_pos"], dtype=np.float32)
        eef_quat = np.asarray(obs["robot0_eef_quat"], dtype=np.float32)
        proprio = np.concatenate([gripper_qpos, eef_pos, eef_quat], axis=0).astype(np.float32)
        sim_state = env.sim.get_state().flatten().astype(np.float64)
        np.savez(out_npz, prim=prim, wrist=wrist, proprio=proprio, sim_state=sim_state)
        return {"ok": True, "npz": out_npz, "success": bool(env.check_success())}

    # Signal readiness on stdout (use a unique prefix so robosuite startup logs are ignored)
    print("MUJOCO_READY", flush=True)

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        req = json.loads(line)
        cmd = req["cmd"]
        if cmd == "quit":
            if env is not None:
                env.close()
            print("MUJOCO_MSG:" + json.dumps({"ok": True}), flush=True)
            break
        elif cmd == "init_task":
            if env is not None:
                env.close()
            suite_name = req["suite"]
            task_id = int(req.get("task_id", 0))
            init_idx = int(req.get("init_idx", 0))
            task_suite = bench_dict[suite_name]()
            task = task_suite.get_task(task_id)
            bddl_file = libero_root / "libero" / "libero" / "bddl_files" / task.problem_folder / task.bddl_file
            env = OffScreenRenderEnv(
                bddl_file_name=str(bddl_file),
                camera_heights=256,
                camera_widths=256,
            )
            env.seed(0)
            env.reset()
            init_states = task_suite.get_task_init_states(task_id)
            obs = env.set_init_state(init_states[init_idx % len(init_states)])
            # Let objects settle for 5 zero-action physics steps per official LIBERO eval
            for _ in range(5):
                obs, _, _, _ = env.step([0.0] * 6 + [-1.0])
            res = _obs_payload(obs, req["out_npz"])
            res["instruction"] = task.language
            print("MUJOCO_MSG:" + json.dumps(res), flush=True)
        elif cmd == "set_state":
            st_data = np.load(req["in_npz"])["sim_state"]
            env.sim.set_state_from_flattened(st_data)
            env.sim.forward()
            obs = env.env._get_observations()
            res = _obs_payload(obs, req["out_npz"])
            print("MUJOCO_MSG:" + json.dumps(res), flush=True)
        elif cmd == "step_chunk":
            acts = np.load(req["in_npz"])["actions"]
            prims, wrists, proprios = [], [], []
            obs = None
            for a in acts:
                obs, _, _, _ = env.step(a.tolist())
                prims.append(np.ascontiguousarray(obs["agentview_image"][::-1]))
                wrists.append(np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1]))
                proprios.append(
                    np.concatenate(
                        [obs["robot0_gripper_qpos"], obs["robot0_eef_pos"], obs["robot0_eef_quat"]], axis=0
                    ).astype(np.float32)
                )
            sim_state = env.sim.get_state().flatten().astype(np.float64)
            np.savez(
                req["out_npz"],
                prims=np.stack(prims, axis=0),
                wrists=np.stack(wrists, axis=0),
                proprios=np.stack(proprios, axis=0),
                prim=prims[-1],
                wrist=wrists[-1],
                proprio=proprios[-1],
                sim_state=sim_state,
            )
            print("MUJOCO_MSG:" + json.dumps({"ok": True, "npz": req["out_npz"], "success": bool(env.check_success())}), flush=True)
        else:
            print("MUJOCO_MSG:" + json.dumps({"ok": False, "error": f"unknown cmd {cmd}"}), flush=True)


if __name__ == "__main__":
    main()
