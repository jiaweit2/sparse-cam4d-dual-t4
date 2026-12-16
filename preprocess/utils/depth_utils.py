"""Stage 6 (Optional): Align VideoDepthAnything dense depth with RoMa sparse metric depth."""
import os
import sys
import glob
import subprocess
import tempfile
import numpy as np
import cv2
import imageio
from tqdm import tqdm
from loguru import logger

try:
    import OpenEXR
    import Imath
    _HAS_EXR = True
except ImportError:
    _HAS_EXR = False

_SUBMODULES = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "submodules")


# ── Depth I/O helpers ─────────────────────────────────────────────────────────

def get_vda_infer(infer_path: str, target_size: tuple = None) -> np.ndarray:
    """Load depth from a VideoDepthAnything EXR file (Z channel).

    Args:
        infer_path: path to .exr file.
        target_size: (H, W) to resize to, or None to keep original.

    Returns:
        depth array (H, W) float32.
    """
    assert _HAS_EXR, "OpenEXR not installed"
    os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"
    exr = OpenEXR.InputFile(infer_path)
    dw = exr.header()["dataWindow"]
    W = dw.max.x - dw.min.x + 1
    H = dw.max.y - dw.min.y + 1
    raw = exr.channel("Z", Imath.PixelType(Imath.PixelType.FLOAT))
    depth = np.frombuffer(raw, dtype=np.float32).reshape(H, W)
    if target_size is not None and (depth.shape[0] != target_size[0] or depth.shape[1] != target_size[1]):
        depth = cv2.resize(depth, (target_size[1], target_size[0]))
    return depth


def depth2disparity(depth: np.ndarray) -> np.ndarray:
    disp = np.zeros_like(depth)
    m = depth > 0
    disp[m] = 1.0 / depth[m]
    return disp


# ── Depth alignment ───────────────────────────────────────────────────────────

def align_depth(
    ref: np.ndarray,
    conf: np.ndarray,
    inf: np.ndarray,
    min_conf_thr: int = 30,
    valid_mask: np.ndarray = None,
    save_path: str = None,
) -> np.ndarray:
    """Align VDA disparity to RoMa metric depth via affine least-squares in disparity space.

    Solves:  inf_disp * s + t ≈ 1/ref_depth  over confident pixels.
    Returns metric depth map.
    """
    if valid_mask is None:
        conf_thr = np.percentile(conf.ravel(), min_conf_thr)
        conf_thr = float(np.clip(conf_thr, 1e-5, 1.0))
        valid_mask = (ref > 1e-3) & (conf > conf_thr)

    assert valid_mask.sum() > 0, "No valid pixels for depth alignment"

    ref_disp = 1.0 / (ref[valid_mask].reshape(-1, 1).astype(np.float64) + 1e-8)
    pred_disp = inf[valid_mask].reshape(-1, 1).astype(np.float64)
    A = np.concatenate([pred_disp, np.ones_like(pred_disp)], axis=-1)
    s, t = np.linalg.lstsq(A, ref_disp, rcond=None)[0]

    aligned = s * inf + t
    aligned = np.clip(aligned, 1e-3, None)
    aligned = depth2disparity(aligned)
    aligned = np.clip(aligned, 1e-3, None)
    assert not np.isnan(aligned).any(), "NaN in aligned depth"

    if save_path:
        np.save(save_path, aligned)
    return aligned


# ── RoMa sparse depth projection ─────────────────────────────────────────────

def project_sparse_depth(transforms_data, all_pts):
    from .roma_pcd_utils import _parse_transform, _c2w_to_w2c
    pts3d_all = np.concatenate(all_pts, axis=0)

    # Project points to each cam's image plane
    N_pts = pts3d_all.shape[0]
    pts_h = np.concatenate([pts3d_all, np.ones((N_pts, 1))], axis=1)  # (N,4)

    ref_depths, confs = [], []
    for camera in transforms_data:
        K, c2w, _, size = _parse_transform(camera)
        H_out, W_out = size
        P = K @ _c2w_to_w2c(c2w)
        proj = (P @ pts_h.T).T  # (N,3)
        z = proj[:, 2]
        uv = proj[:, :2] / proj[:, 2:3]
        u = np.round(uv[:, 0]).astype(int)
        v = np.round(uv[:, 1]).astype(int)
        valid = (u >= 0) & (u < W_out) & (v >= 0) & (v < H_out) & (z > 0)
        ref_d = np.full((H_out, W_out), np.inf, dtype=np.float32)
        np.minimum.at(ref_d, (v[valid], u[valid]), z[valid])
        conf = np.isfinite(ref_d).astype(np.uint8)
        ref_d[conf == 0] = 0
        ref_depths.append(ref_d)
        confs.append(conf)

    return np.stack(ref_depths), np.stack(confs), (size[0], size[1])


# ── VideoDepthAnything inference ──────────────────────────────────────────────

def run_vda_inference(
    output_root: str,
    cam_root: str,
    train_cams: list,
    vda_path: str,
    vda_submodule: str = None,
    checkpoint: str = None,
    expected_frames: int = None,
) -> str:
    """Convert per-cam images to video and run VideoDepthAnything inference.

    Returns:
        vda_path: directory containing {cam}_depths_exr/ folders.
    """
    if vda_submodule is None:
        vda_submodule = os.path.join(_SUBMODULES, "VideoDepthAnything")

    vda_submodule = os.path.abspath(vda_submodule)
    vda_path = os.path.abspath(vda_path)
    os.makedirs(vda_path, exist_ok=True)
    for cam in train_cams:
        cam_dir = os.path.join(cam_root, cam)
        if not os.path.isdir(cam_dir):
            cam_dir = cam_root  # flat layout: images directly in cam_root
        exr_dir = os.path.join(vda_path, f"{cam}_depths_exr")
        pattern = os.path.join(cam_dir, f"{cam}_*.png")
        count = expected_frames or len(glob.glob(pattern))
        expected = [os.path.join(exr_dir, f"frame_{i:05d}.exr") for i in range(count)]
        if expected and all(os.path.isfile(p) and os.path.getsize(p) for p in expected):
            logger.info(f"VDA EXR already exists for {cam} ({count} frames), skipping")
            continue
        input_video = os.path.join(vda_path, f"{cam}.mp4")
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-framerate", "30", "-pattern_type", "glob",
                        "-i", pattern, "-c:v", "libx264", "-pix_fmt", "yuv444p", input_video], check=True)
        logger.info(f"Running VideoDepthAnything for {cam}")
        # The pinned VDA CLI reads ./checkpoints relative to its working directory.
        worker = os.path.join(os.path.dirname(_SUBMODULES), "vda_worker.py")
        with tempfile.TemporaryDirectory(dir=vda_path) as work:
            os.mkdir(os.path.join(work, "checkpoints"))
            relative = "checkpoints/video_depth_anything_vitl.pth"
            source = checkpoint or os.path.join(vda_submodule, relative)
            os.symlink(os.path.abspath(source), os.path.join(work, relative))
            subprocess.run([sys.executable, worker, os.path.join(vda_submodule, "run.py"), str(count),
                            "--input_video", input_video, "--output_dir", vda_path,
                            "--max_res", "1352", "--save_exr"], cwd=work, check=True)
        if not expected or not all(os.path.isfile(p) and os.path.getsize(p) for p in expected):
            raise RuntimeError(f"Incomplete VideoDepthAnything output for {cam}: expected {count} frames")
    return vda_path


# ── Depth visualization ───────────────────────────────────────────────────────

def vis_depth(depth_root: str, train_cams: list) -> None:
    """Visualize aligned depth maps as colored MP4 videos."""
    import matplotlib.cm as cm
    colormap = np.array(cm.get_cmap("inferno").colors)

    files = {cam: sorted(glob.glob(os.path.join(depth_root, cam, "*.npy"))) for cam in train_cams}
    d_min, d_max = np.inf, -np.inf
    for paths in files.values():
        for path in paths:
            depth = np.load(path, mmap_mode="r")
            d_min, d_max = min(d_min, depth.min()), max(d_max, depth.max())
    for cam, paths in files.items():
        save_path = os.path.join(depth_root, f"{cam}.mp4")
        with imageio.get_writer(
            save_path, fps=30, codec="libx264",
            ffmpeg_log_level="error", pixelformat="yuv444p",
            ffmpeg_params=["-crf", "10"],
        ) as writer:
            for path in tqdm(paths, desc=f"Writing {cam}.mp4"):
                normed = np.clip((np.load(path).squeeze() - d_min) / (d_max - d_min + 1e-8), 0, 1)
                writer.append_data((colormap[(normed * 255).astype(np.uint8)] * 255).astype(np.uint8))
        logger.info(f"Saved depth video → {save_path}")


# ── Main Stage 6 entry point ──────────────────────────────────────────────────

def align_frame(depth_root, vda_path, train_cams, t, transforms_data, points):
    refs, confs, size = project_sparse_depth(transforms_data, points)
    for i, cam in enumerate(train_cams):
        path = os.path.join(vda_path, f"{cam}_depths_exr", f"frame_{t:05d}.exr")
        disparity = get_vda_infer(path, target_size=size) / 100.0
        os.makedirs(os.path.join(depth_root, cam), exist_ok=True)
        save_path = os.path.join(depth_root, cam, f"{cam}_{t:04d}_depth.npy")
        align_depth(refs[i], confs[i], disparity, save_path=save_path)


def run_video_depth(output_root, cam_root, train_cams, Nframes, transforms_fn, roma_model,
                    vda_path=None, video_len=25, skip=1, depth_folder="depth"):
    from .roma_pcd_utils import roma_frames
    depth_root = os.path.join(output_root, depth_folder)
    vda_path = vda_path or os.path.join(depth_root, "vda")
    run_vda_inference(output_root, cam_root, train_cams, vda_path, expected_frames=Nframes)
    roma_frames(output_root, transforms_fn, train_cams, Nframes, roma_model, video_len, skip,
                cloud=False, depth_root=depth_root, vda_path=vda_path)
    vis_depth(depth_root, train_cams)
