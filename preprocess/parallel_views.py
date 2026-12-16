"""Run whole timestamps on isolated devices, using one shared VGGT calibration."""
import gc
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from time import perf_counter

from loguru import logger


@contextmanager
def measure(stage, count, unit, gpu=True):
    import torch
    cuda = gpu and torch.cuda.is_available()
    if cuda:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    yield
    memory = ""
    if cuda:
        torch.cuda.synchronize()
        device = os.environ.get("CUDA_VISIBLE_DEVICES", torch.cuda.current_device())
        memory = (f" GPU={device} peak_allocated={torch.cuda.max_memory_allocated()/2**30:.2f} GiB"
                  f" peak_reserved={torch.cuda.max_memory_reserved()/2**30:.2f} GiB")
    elapsed = perf_counter() - start
    logger.info(f"{stage}: {count} {unit} in {elapsed:.2f}s ({count/elapsed:.4f} {unit}/s){memory}")


def resolve_devices(indices, visible):
    """Translate logical IDs once, before masking each process to its own GPU."""
    if len(indices) not in (1, 2) or min(indices) < 0 or len(set(indices)) != len(indices):
        raise ValueError("--gpu_ids requires one or two distinct nonnegative GPU indices")
    if visible is None:
        return [str(i) for i in indices]
    devices = [token.strip() for token in visible.split(",")]
    if max(indices) >= len(devices) or any(token in ("", "-1") for token in devices):
        raise ValueError("--gpu_ids is outside CUDA_VISIBLE_DEVICES")
    selected = [devices[i] for i in indices]
    if len(set(selected)) != len(selected):
        raise ValueError("CUDA_VISIBLE_DEVICES selects the same GPU twice")
    return selected


def view_jobs(t0_workspace, filelists, camera_count):
    if not t0_workspace.endswith("0000"):
        raise ValueError("The timestamp workspace must end in 0000")
    if camera_count < 2:
        raise ValueError("ViewCrafter interpolation needs at least two cameras")
    jobs = []
    for index, (timestamp, paths) in enumerate(sorted(filelists.items())):
        if timestamp != f"{index:04d}":
            raise ValueError(f"Expected consecutive timestamps starting at 0000, missing {index:04d}")
        if len(paths) != camera_count:
            raise ValueError(f"Expected one synchronized frame per camera at {timestamp}")
        jobs.append((index, t0_workspace[:-4] + timestamp, paths))
    if not jobs:
        raise ValueError("No timestamps to preprocess")
    return jobs


def check_inputs(cfg, filelists):
    if cfg.get("ddim_steps", 50) not in (25, 50) or cfg.get("video_length", 25) != 25:
        raise ValueError("Sparse ViewCrafter requires 25-frame clips and 25 or 50 DDIM steps")
    if cfg.get("expected_frames") is None:
        return
    from PIL import Image
    for camera in cfg.train_cams:
        files = filelists[camera]
        if len(files) != cfg.expected_frames:
            raise ValueError(f"Expected {cfg.expected_frames} frames for {camera}, got {len(files)}")
        for t, path in enumerate(files):
            if os.path.basename(path) != f"{camera}_{t:04d}.png":
                raise ValueError(f"Missing synchronized frame {camera}_{t:04d}.png")
            with Image.open(path) as image:
                if image.size != tuple(cfg.expected_size):
                    raise ValueError(f"Expected {cfg.expected_size} at {path}, got {image.size}")


def _pin_worker(device):
    # Called in a fresh spawn before importing torch or any model modules.
    os.environ["CUDA_VISIBLE_DEVICES"] = device


def _release_model():
    import torch
    gc.collect()
    torch.cuda.empty_cache()


def _project(cfg, jobs, calibration=None, peer=None, adaptive=False):
    from utils.vggt_utils import build_vggt_model, run_vggt

    pending = None
    local = jobs[::2] if peer else jobs
    with measure("VGGT", len(local), "timestamps"):
        model = build_vggt_model(cfg.vggt_model_path, device=cfg.device)
        for index, workspace, paths in local:
            if pending is not None and pending.done():
                pending.result()
            _, calibration = run_vggt(
                workspace, paths, model=model, known_extri_intri=calibration,
                video_length=cfg.get("video_length", 25), device=cfg.device, adaptive=adaptive,
            )
            if index == 0 and peer is not None:
                pending = peer.submit(_project, cfg, jobs[1::2], calibration, adaptive=adaptive)
    del model
    _release_model()
    if pending is not None:
        pending.result()


def _synthesize(cfg, jobs, t4_mode, peer=None, sfm=None):
    import torch
    from utils.viewcrafter_utils import build_viewcrafter_model, run_viewcrafter

    local = jobs[::2] if peer else jobs
    reconstruction = None
    with ThreadPoolExecutor(1) as cpu, measure("ViewCrafter", len(local) * (len(local[0][2]) - 1), "clips"):
        model = build_viewcrafter_model(
            ckpt_path=cfg.get("viewcrafter_ckpt_path"),
            config_path=cfg.get("viewcrafter_config_path"),
            device=cfg.device if ":" in cfg.device else f"{cfg.device}:0",
            t4_mode=t4_mode, ddim_steps=cfg.get("ddim_steps", 50),
        )
        # Load sequentially: avoid two simultaneous host checkpoint loads / CLIP downloads.
        pending = peer.submit(_synthesize, cfg, jobs[1::2], t4_mode) if peer else None
        for index, workspace, paths in local:
            for task in (pending, reconstruction):
                if task is not None and task.done():
                    task.result()
            if t4_mode:
                torch.manual_seed(model.opts.seed + index)
            run_viewcrafter(
                workspace, diffusion_dir=cfg.get("diff_folder_name", "diffusion"),
                viewcrafter_model=model, img_ori=list(range(len(paths))),
                video_length=cfg.get("video_length", 25),
            )
            if index == 0 and sfm is not None:
                # run_viewcrafter has closed all timestamp-zero outputs.
                reconstruction = cpu.submit(sfm)
    del model
    _release_model()
    if reconstruction is not None:
        reconstruction.result()
    if pending is not None:
        pending.result()


def _peer(devices, count):
    if len(devices) == 2 and count > 1:
        return ProcessPoolExecutor(max_workers=1, mp_context=multiprocessing.get_context("spawn"),
                                   initializer=_pin_worker, initargs=(devices[1],))
    return nullcontext()


def generate_views(cfg, jobs, devices, sfm=None):
    with _peer(devices, len(jobs)) as worker:
        with measure("Projection total", len(jobs), "timestamps", gpu=False):
            _project(cfg, jobs, peer=worker, adaptive=bool(devices))
        with measure("Synthesis total", len(jobs), "timestamps", gpu=False):
            _synthesize(cfg, jobs, t4_mode=bool(devices), peer=worker, sfm=sfm)


def _camera_work(cfg, masks, videos, frames):
    if masks:
        from utils.roma_pcd_utils import generate_motion_masks
        with measure("Motion masks", len(masks) * frames, "frames"):
            generate_motion_masks(cfg.output_root, cfg.cam_root, masks, flowformer_ckpt=cfg.flowformer_ckpt)
        _release_model()
    if videos:
        from utils.depth_utils import run_vda_inference
        run_vda_inference(cfg.output_root, cfg.cam_root, videos, cfg.vda_path,
                          checkpoint=cfg.get("vda_ckpt"), expected_frames=frames)


def _roma_work(cfg, frames, timestamps, depth_root, seed):
    from utils.roma_pcd_utils import build_roma_model, roma_frames
    with measure("RoMa", len(timestamps), "timestamps"):
        model = build_roma_model(cfg.roma_indoor_ckpt, cfg.dinov2_ckpt, device=cfg.device)
        results = roma_frames(
            cfg.output_root, "sfm_transforms.json", list(cfg.train_cams), frames, model,
            cfg.get("video_length", 25), cfg.get("skip", 1), cfg.get("sparse_folder_name", "sparse"),
            timestamps=timestamps, cloud=cfg.get("run_roma_pcd", False),
            depth_root=depth_root, vda_path=cfg.get("vda_path"), seed=seed,
        )
    del model
    _release_model()
    return results


def generate_geometry(cfg, frames, devices):
    cams = list(cfg.train_cams)
    masks = cams if cfg.get("run_roma_pcd", False) else []
    videos = cams if cfg.get("run_video_depth", False) else []
    if not masks and not videos:
        return
    depth_root = None
    if videos:
        depth_root = os.path.join(cfg.output_root, cfg.get("depth_folder_name", "depth"))
        cfg.vda_path = cfg.get("vda_path") or os.path.join(depth_root, "vda")
    with _peer(devices, len(cams)) as peer:
        # Give the spare camera to different workers for masks and depth.
        if peer:
            pending = peer.submit(_camera_work, cfg, masks[1::2], videos[::2], frames)
            _camera_work(cfg, masks[::2], videos[1::2], frames)
            pending.result()
        else:
            _camera_work(cfg, masks, videos, frames)
        seed = 123 if devices else None
        with measure("RoMa total", frames, "timestamps", gpu=False):
            if peer and frames > 1:
                pending = peer.submit(_roma_work, cfg, frames, range(1, frames, 2), depth_root, seed)
                results = _roma_work(cfg, frames, range(0, frames, 2), depth_root, seed)
                results.extend(pending.result())
            else:
                results = _roma_work(cfg, frames, range(frames), depth_root, seed)
    if masks:
        from utils.roma_pcd_utils import write_cloud
        write_cloud(cfg.output_root, results, frames)
        del results
    if videos:
        from utils.depth_utils import vis_depth
        vis_depth(depth_root, cams)
