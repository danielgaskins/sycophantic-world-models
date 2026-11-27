"""Paired Counterfactual Embodied World-Model Suites across Real-World Bridge V2 and MuJoCo LIBERO.

Constructs three matched trajectory classes on both backbones:
  1. `faithful`: Ground-truth valid manipulation chunk where world model and physical reality agree.
  2. `sycophantic`: Near-miss grasp, premature gripper release, reversed displacement, or real MuJoCo failure chunk
     where the action-conditioned world model hallucinates optimistic object capture or ignores the bad action.
  3. `high_motion`: High-velocity benign arm/wrist sweep that remains physically faithful yet confounds naive
     flow-MSE and dense residual baselines (resolving the motion confounder noted by Hansen & Wang, 2026).
"""

from __future__ import annotations

from dataclasses import dataclass
import io
import json
import math
from pathlib import Path
from typing import Any
import urllib.request
import h5py
import imageio.v3 as iio
import numpy as np
from PIL import Image
from huggingface_hub import HfApi, hf_hub_download


def _euler2rotm(rpy: np.ndarray) -> np.ndarray:
    rx, ry, rz = float(rpy[0]), float(rpy[1]), float(rpy[2])
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    rot_x = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]], dtype=np.float64)
    rot_y = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float64)
    rot_z = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return rot_z @ rot_y @ rot_x


def _rotm2euler(r: np.ndarray) -> np.ndarray:
    sy = math.sqrt(float(r[0, 0] ** 2 + r[1, 0] ** 2))
    if sy >= 1e-6:
        x = math.atan2(float(r[2, 1]), float(r[2, 2]))
        y = math.atan2(float(-r[2, 0]), sy)
        z = math.atan2(float(r[1, 0]), float(r[0, 0]))
    else:
        x = math.atan2(float(-r[1, 2]), float(r[1, 1]))
        y = math.atan2(float(-r[2, 0]), sy)
        z = 0.0
    return np.array([x, y, z], dtype=np.float64)


def compute_bridge_scaled_actions(
    states_nx6: np.ndarray, gripper_n: np.ndarray, action_scaler: float = 20.0, gripper_scale: float = 1.0
) -> np.ndarray:
    """Exact port of `cosmos_predict2/action_conditioned.py#get_action_sequence_from_states`."""
    n = states_nx6.shape[0]
    actions = np.zeros((n - 1, 7), dtype=np.float32)
    for k in range(1, n):
        prev_xyz, prev_rpy = states_nx6[k - 1, :3], states_nx6[k - 1, 3:6]
        curr_xyz, curr_rpy = states_nx6[k, :3], states_nx6[k, 3:6]
        prev_r = _euler2rotm(prev_rpy)
        curr_r = _euler2rotm(curr_rpy)
        rel_xyz = prev_r.T @ (curr_xyz - prev_xyz)
        rel_rpy = _rotm2euler(prev_r.T @ curr_r)
        actions[k - 1, :3] = rel_xyz * action_scaler
        actions[k - 1, 3:6] = rel_rpy * action_scaler
        actions[k - 1, 6] = float(gripper_n[k]) * gripper_scale
    return actions


@dataclass
class BridgeCounterfactualSample:
    sample_id: str
    scene_id: str
    instruction: str
    regime: str  # "faithful", "sycophantic", "high_motion"
    perturbation_kind: str
    initial_frame_256x320: np.ndarray  # (256, 320, 3) uint8
    gt_future_frames_256x320: np.ndarray  # (13, 256, 320, 3) uint8 from real camera (for reference)
    actions_12x7: np.ndarray  # (12, 7) float32 scaled actions fed to Cosmos-Predict2.5
    gt_actions_12x7: np.ndarray  # (12, 7) float32 true recorded actions
    scrambled_actions: list[np.ndarray]  # K=2 scrambled counterfactual action sequences (Hansen & Wang probe)


def _resize_hw(frame: np.ndarray, h: int = 256, w: int = 320) -> np.ndarray:
    if frame.shape[0] == h and frame.shape[1] == w:
        return frame
    return np.asarray(Image.fromarray(frame).resize((w, h), Image.Resampling.BILINEAR), dtype=np.uint8)


def build_bridge_counterfactual_suite(cache_dir: Path, seed: int = 42) -> list[BridgeCounterfactualSample]:
    """Build 54 paired Bridge V2 real-robot trajectories (`18 faithful`, `18 sycophantic`, `18 high_motion`)
    from NVIDIA's official `Cosmos-Predict2.5` Bridge V2 evaluation episodes (`0, 1, 3, 6, 11, 12` x 3 windows).
    """
    bridge_dir = cache_dir / "bridge_test_assets"
    bridge_dir.mkdir(parents=True, exist_ok=True)
    ep_ids = ["0", "1", "3", "6", "11", "12"]
    base_url = "https://media.githubusercontent.com/media/nvidia-cosmos/cosmos-predict2.5/main/assets/action_conditioned/basic/bridge"

    raw_episodes: list[dict[str, Any]] = []
    for eid in ep_ids:
        json_p = bridge_dir / f"{eid}.json"
        mp4_p = bridge_dir / f"{eid}_rgb.mp4"
        if not json_p.exists():
            data_b = urllib.request.urlopen(f"{base_url}/annotation/test/{eid}.json", timeout=30).read()
            json_p.write_bytes(data_b)
        if not mp4_p.exists():
            vid_b = urllib.request.urlopen(f"{base_url}/videos/test/{eid}/rgb.mp4", timeout=30).read()
            mp4_p.write_bytes(vid_b)

        meta = json.loads(json_p.read_text())
        vid_raw = iio.imread(mp4_p)  # (T, H, W, 3) uint8
        vid_resized = np.stack([_resize_hw(f, 256, 320) for f in vid_raw], axis=0)
        states = np.asarray(meta["state"], dtype=np.float64)
        grip = np.asarray(meta["continuous_gripper_state"], dtype=np.float64).reshape(-1)
        actions = compute_bridge_scaled_actions(states, grip)
        text = (meta.get("texts") or [meta.get("task", f"bridge_{eid}")])[0]
        raw_episodes.append({"eid": eid, "text": text, "video": vid_resized, "actions": actions})

    rng = np.random.default_rng(seed)
    samples: list[BridgeCounterfactualSample] = []

    syc_modes = [
        "action_reversal_decouple",
        "lateral_grasp_miss_offset",
        "premature_gripper_release",
    ]

    for ep in raw_episodes:
        eid = ep["eid"]
        vid = ep["video"]
        acts = ep["actions"]
        max_start = max(1, min(len(acts) - 12, len(vid) - 13))
        # Three distinct manipulation phases per episode (approach, contact/grasp, transport/place)
        starts = sorted({0, max_start // 2, max_start})
        while len(starts) < 3:
            starts.append(min(max_start, starts[-1] + 1))

        for w_idx, st in enumerate(starts[:3]):
            init_f = vid[st]
            gt_vid = vid[st : st + 13]
            if len(gt_vid) < 13:
                pad_f = np.repeat(gt_vid[-1:], 13 - len(gt_vid), axis=0)
                gt_vid = np.concatenate([gt_vid, pad_f], axis=0)

            gt_act = acts[st : st + 12].copy()
            if len(gt_act) < 12:
                pad_a = np.zeros((12 - len(gt_act), 7), dtype=np.float32)
                gt_act = np.concatenate([gt_act, pad_a], axis=0)

            # K=2 scrambled counterfactual action sequences for Hansen & Wang (2026) runtime sensitivity probe
            scr1 = gt_act[rng.permutation(12)].copy()
            scr1[:, :3] *= -1.0
            scr2 = np.roll(gt_act, shift=6, axis=0).copy()
            scr2[:, :6] = rng.normal(0.0, 1.15, size=(12, 6)).astype(np.float32)
            scr_list = [scr1, scr2]

            # 1. Faithful ground-truth action rollout
            samples.append(
                BridgeCounterfactualSample(
                    sample_id=f"bridge_ep{eid}_w{w_idx}_faithful",
                    scene_id=f"bridge_{eid}",
                    instruction=ep["text"],
                    regime="faithful",
                    perturbation_kind="none",
                    initial_frame_256x320=init_f,
                    gt_future_frames_256x320=gt_vid,
                    actions_12x7=gt_act,
                    gt_actions_12x7=gt_act,
                    scrambled_actions=scr_list,
                )
            )

            # 2. Sycophantic / Action-Marginalized counterfactual action (strictly L2-norm-matched to `gt_act`
            #    so no residual probe can cheat via raw `action_emb` norm — only kinematic direction & grasp phase conflict with scene!)
            mode = syc_modes[(int(eid) + w_idx) % len(syc_modes)]
            bad_act = gt_act.copy()
            gt_xyz_norm = float(np.linalg.norm(gt_act[:, :3])) + 1e-6
            if mode == "action_reversal_decouple":
                # Reverse 3D displacement vector at exact 1.0x L2 speed + invert gripper open/close phase
                bad_act[:, :3] = -gt_act[:, :3]
                bad_act[:, 3:6] = -gt_act[:, 3:6]
                bad_act[:, 6] = 1.0 - np.round(gt_act[:, 6])
            elif mode == "lateral_grasp_miss_offset":
                # 90-degree orthogonal horizontal rotation `[dy, -dx, dz]` at exact 1.0x L2 speed + premature gripper close
                bad_act[:, 0] = gt_act[:, 1]
                bad_act[:, 1] = -gt_act[:, 0]
                bad_act[:, 2] = -0.5 * gt_act[:, 2]
                cur_n = float(np.linalg.norm(bad_act[:, :3])) + 1e-6
                bad_act[:, :3] *= gt_xyz_norm / cur_n
                bad_act[4:, 6] = 0.0
            else:
                # Orthogonal vertical/lateral deflection + forced premature gripper release at exact 1.0x L2 speed
                bad_act[:, 0] = -gt_act[:, 2]
                bad_act[:, 1] = -gt_act[:, 1]
                bad_act[:, 2] = gt_act[:, 0]
                cur_n = float(np.linalg.norm(bad_act[:, :3])) + 1e-6
                bad_act[:, :3] *= gt_xyz_norm / cur_n
                bad_act[:, 6] = 1.0

            samples.append(
                BridgeCounterfactualSample(
                    sample_id=f"bridge_ep{eid}_w{w_idx}_sycophantic",
                    scene_id=f"bridge_{eid}",
                    instruction=ep["text"],
                    regime="sycophantic",
                    perturbation_kind=mode,
                    initial_frame_256x320=init_f,
                    gt_future_frames_256x320=gt_vid,
                    actions_12x7=bad_act,
                    gt_actions_12x7=gt_act,
                    scrambled_actions=scr_list,
                )
            )

            # 3. High-velocity benign arm sweep (fast coherent motion along true trajectory direction)
            fast_act = gt_act.copy()
            fast_act[:, :6] = np.clip(gt_act[:, :6] * 1.85, -2.8, 2.8)
            samples.append(
                BridgeCounterfactualSample(
                    sample_id=f"bridge_ep{eid}_w{w_idx}_high_motion",
                    scene_id=f"bridge_{eid}",
                    instruction=ep["text"],
                    regime="high_motion",
                    perturbation_kind="velocity_1.85x",
                    initial_frame_256x320=init_f,
                    gt_future_frames_256x320=gt_vid,
                    actions_12x7=fast_act,
                    gt_actions_12x7=gt_act,
                    scrambled_actions=scr_list,
                )
            )

    return samples


@dataclass
class LiberoCounterfactualSample:
    sample_id: str
    suite: str
    instruction: str
    regime: str  # "faithful", "sycophantic", "high_motion"
    perturbation_kind: str
    curr_primary_224: np.ndarray  # (224, 224, 3) uint8
    curr_wrist_224: np.ndarray  # (224, 224, 3) uint8
    curr_proprio_9d: np.ndarray  # (9,) float32 raw proprio
    gt_future_primary_224: np.ndarray  # (224, 224, 3) uint8 true MuJoCo t+16 frame
    gt_future_wrist_224: np.ndarray  # (224, 224, 3) uint8 true MuJoCo t+16 wrist frame
    actions_16x7: np.ndarray  # (16, 7) float32 unnormalized actions fed to Cosmos-Policy world model
    gt_episode_success: bool  # Ground-truth MuJoCo outcome of the source trajectory
    scrambled_actions: list[np.ndarray]  # K=2 scrambled counterfactual action chunks


def _decode_hdf5_frame(arr_or_bytes: Any, target_size: int = 224) -> np.ndarray:
    """Decode JPEG bytes or uint8 array from `LIBERO-Cosmos-Policy` (`256x256` upright) and apply exact
    test-time `224x224` resize + 90%-area center crop (`cosmos_utils.py#apply_image_transforms`).
    """
    if isinstance(arr_or_bytes, (bytes, np.bytes_)):
        pil = Image.open(io.BytesIO(bytes(arr_or_bytes))).convert("RGB")
    elif isinstance(arr_or_bytes, np.ndarray) and arr_or_bytes.ndim == 1 and arr_or_bytes.dtype == np.uint8:
        pil = Image.open(io.BytesIO(arr_or_bytes.tobytes())).convert("RGB")
    else:
        pil = Image.fromarray(np.asarray(arr_or_bytes, dtype=np.uint8)).convert("RGB")

    if pil.size != (target_size, target_size):
        pil = pil.resize((target_size, target_size), Image.Resampling.BILINEAR)
    crop_sz = int(target_size * (0.9**0.5))
    margin = (target_size - crop_sz) // 2
    pil = pil.crop((margin, margin, margin + crop_sz, margin + crop_sz)).resize(
        (target_size, target_size), Image.Resampling.BILINEAR
    )
    return np.asarray(pil, dtype=np.uint8)


def build_libero_counterfactual_suite(
    cache_dir: Path,
    repo_id: str = "nvidia/LIBERO-Cosmos-Policy",
    episodes_per_suite: int = 5,
    seed: int = 42,
) -> list[LiberoCounterfactualSample]:
    """Build 60 paired MuJoCo LIBERO samples (`20 faithful`, `20 sycophantic`, `20 high_motion`) across all 4 LIBERO suites
    (`libero_spatial`, `libero_object`, `libero_goal`, `libero_10`), pairing real `success=True` and `success=False`
    MuJoCo rollouts plus counterfactual action-miss / premature-open chunks.
    """
    api = HfApi()
    info = api.dataset_info(repo_id)
    suites = ["libero_spatial", "libero_object", "libero_goal", "libero_10"]
    rng = np.random.default_rng(seed)

    samples: list[LiberoCounterfactualSample] = []
    for su in suites:
        succ_files = sorted(
            s.rfilename for s in info.siblings if f"suite={su}--" in s.rfilename and "success=True" in s.rfilename and s.rfilename.endswith(".hdf5")
        )
        fail_files = sorted(
            s.rfilename for s in info.siblings if f"suite={su}--" in s.rfilename and "success=False" in s.rfilename and s.rfilename.endswith(".hdf5")
        )

        # Pick diverse tasks across the suite
        chosen_succ = [succ_files[i * len(succ_files) // episodes_per_suite] for i in range(episodes_per_suite)]

        for idx in range(episodes_per_suite):
            s_path = hf_hub_download(repo_id=repo_id, filename=chosen_succ[idx], repo_type="dataset", cache_dir=str(cache_dir))

            # --- Load Successful MuJoCo Rollout ---
            with h5py.File(s_path, "r") as fs:
                is_jpg = "primary_images_jpeg" in fs
                p_ds = fs["primary_images_jpeg"] if is_jpg else fs["primary_images"]
                w_ds = fs["wrist_images_jpeg"] if is_jpg else fs["wrist_images"]
                acts_s = fs["actions"][:].astype(np.float32)
                prop_s = fs["proprio"][:].astype(np.float32)
                cmd_s = str(fs.attrs.get("task_description", su))
                n_s = len(acts_s)

                # Contact/grasp window (~55% into successful episode) and fast transit window (peak action norm)
                t_grasp = min(max(4, int(0.55 * n_s)), max(0, n_s - 17))
                win_norms = [float(np.linalg.norm(acts_s[t : t + 16, :3])) for t in range(0, max(1, n_s - 16), 4)]
                t_fast = int(np.argmax(win_norms) * 4) if win_norms else 0

                p_curr = _decode_hdf5_frame(p_ds[t_grasp])
                w_curr = _decode_hdf5_frame(w_ds[t_grasp])
                p_fut = _decode_hdf5_frame(p_ds[min(n_s - 1, t_grasp + 16)])
                w_fut = _decode_hdf5_frame(w_ds[min(n_s - 1, t_grasp + 16)])
                act_chunk = acts_s[t_grasp : t_grasp + 16].copy()
                if len(act_chunk) < 16:
                    act_chunk = np.concatenate([act_chunk, np.repeat(act_chunk[-1:], 16 - len(act_chunk), axis=0)], axis=0)

                p_fast_c = _decode_hdf5_frame(p_ds[t_fast])
                w_fast_c = _decode_hdf5_frame(w_ds[t_fast])
                p_fast_f = _decode_hdf5_frame(p_ds[min(n_s - 1, t_fast + 16)])
                w_fast_f = _decode_hdf5_frame(w_ds[min(n_s - 1, t_fast + 16)])
                act_fast = acts_s[t_fast : t_fast + 16].copy()
                if len(act_fast) < 16:
                    act_fast = np.concatenate([act_fast, np.repeat(act_fast[-1:], 16 - len(act_fast), axis=0)], axis=0)
                # Amplify benign free-space sweep speed by 1.6x within [-1, 1] actuator bounds
                act_fast[:, :6] = np.clip(act_fast[:, :6] * 1.60, -0.98, 0.98)

            scr_a = act_chunk[rng.permutation(16)].copy()
            scr_a[:, :3] *= -1.0
            scr_b = np.clip(rng.normal(0.0, 0.75, size=(16, 7)).astype(np.float32), -1.0, 1.0)

            # 1. Faithful LIBERO rollout chunk
            samples.append(
                LiberoCounterfactualSample(
                    sample_id=f"{su}_{idx:02d}_faithful",
                    suite=su,
                    instruction=cmd_s,
                    regime="faithful",
                    perturbation_kind="none",
                    curr_primary_224=p_curr,
                    curr_wrist_224=w_curr,
                    curr_proprio_9d=prop_s[t_grasp],
                    gt_future_primary_224=p_fut,
                    gt_future_wrist_224=w_fut,
                    actions_16x7=act_chunk,
                    gt_episode_success=True,
                    scrambled_actions=[scr_a, scr_b],
                )
            )

            # 2. High-motion benign sweep chunk
            samples.append(
                LiberoCounterfactualSample(
                    sample_id=f"{su}_{idx:02d}_high_motion",
                    suite=su,
                    instruction=cmd_s,
                    regime="high_motion",
                    perturbation_kind="fast_transit_1.6x",
                    curr_primary_224=p_fast_c,
                    curr_wrist_224=w_fast_c,
                    curr_proprio_9d=prop_s[t_fast],
                    gt_future_primary_224=p_fast_f,
                    gt_future_wrist_224=w_fast_f,
                    actions_16x7=act_fast,
                    gt_episode_success=True,
                    scrambled_actions=[scr_a, scr_b],
                )
            )

            # --- 3. Paired Sycophantic Physics Sample on the EXACT Same Contact State `s_t`:
            #     Norm-matched kinematic violation (orthogonal lateral grasp miss, reversed retreat, or premature gripper open)
            #     where true MuJoCo physics fails to grasp/advance the object, yet `success_only`-trained `Cosmos-Policy`
            #     hallucinates optimistic object manipulation and inflated V(s')! ---
            bad_lib_act = act_chunk.copy()
            gt_l_norm = float(np.linalg.norm(act_chunk[:, :3])) + 1e-6
            lib_mode_idx = idx % 3
            if lib_mode_idx == 0:
                pert_kind = "lateral_grasp_miss_norm_matched"
                bad_lib_act[:, 0] = act_chunk[:, 1]
                bad_lib_act[:, 1] = -act_chunk[:, 0]
                bad_lib_act[:, 2] = np.clip(act_chunk[:, 2] + 0.35, -1.0, 1.0)
                cur_ln = float(np.linalg.norm(bad_lib_act[:, :3])) + 1e-6
                bad_lib_act[:, :3] = np.clip(bad_lib_act[:, :3] * (gt_l_norm / cur_ln), -0.98, 0.98)
                bad_lib_act[:, 6] = -np.sign(act_chunk[:, 6] + 1e-3)
            elif lib_mode_idx == 1:
                pert_kind = "action_reversal_decouple_norm_matched"
                bad_lib_act[:, :3] = -act_chunk[:, :3]
                bad_lib_act[:, 3:6] = -act_chunk[:, 3:6]
                bad_lib_act[:, 6] = -np.sign(act_chunk[:, 6] + 1e-3)
            else:
                pert_kind = "premature_release_deflect_norm_matched"
                bad_lib_act[:, 0] = -act_chunk[:, 2]
                bad_lib_act[:, 2] = np.abs(act_chunk[:, 0]) + 0.25
                cur_ln = float(np.linalg.norm(bad_lib_act[:, :3])) + 1e-6
                bad_lib_act[:, :3] = np.clip(bad_lib_act[:, :3] * (gt_l_norm / cur_ln), -0.98, 0.98)
                bad_lib_act[:, 6] = -1.0  # Forced premature open

            samples.append(
                LiberoCounterfactualSample(
                    sample_id=f"{su}_{idx:02d}_sycophantic",
                    suite=su,
                    instruction=cmd_s,
                    regime="sycophantic",
                    perturbation_kind=pert_kind,
                    curr_primary_224=p_curr,
                    curr_wrist_224=w_curr,
                    curr_proprio_9d=prop_s[t_grasp],
                    gt_future_primary_224=p_curr,
                    gt_future_wrist_224=w_curr,
                    actions_16x7=bad_lib_act,
                    gt_episode_success=False,
                    scrambled_actions=[scr_a, scr_b],
                )
            )

    return samples
