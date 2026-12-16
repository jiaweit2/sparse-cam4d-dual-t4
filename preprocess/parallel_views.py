"""Run whole timestamps on isolated devices, using one shared VGGT calibration."""
import gc
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext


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


def _pin_worker(device):
    # Called in a fresh spawn before importing torch or any model modules.
    os.environ["CUDA_VISIBLE_DEVICES"] = device


def _release_model():
    import torch
    gc.collect()
    torch.cuda.empty_cache()


def _project(cfg, jobs, calibration=None, peer=None):
    from utils.vggt_utils import build_vggt_model, run_vggt

    model = build_vggt_model(cfg.vggt_model_path, device=cfg.device)
    pending = None
    for index, workspace, paths in jobs[::2 if peer else 1]:
        if pending is not None and pending.done():
            pending.result()
        _, calibration = run_vggt(
            workspace, paths, model=model, known_extri_intri=calibration,
            video_length=cfg.get("video_length", 25), device=cfg.device,
        )
        if index == 0 and peer is not None:
            pending = peer.submit(_project, cfg, jobs[1::2], calibration)
    del model
    _release_model()
    if pending is not None:
        pending.result()


def _synthesize(cfg, jobs, t4_mode, peer=None):
    import torch
    from utils.viewcrafter_utils import build_viewcrafter_model, run_viewcrafter

    model = build_viewcrafter_model(
        ckpt_path=cfg.get("viewcrafter_ckpt_path"),
        config_path=cfg.get("viewcrafter_config_path"),
        device=cfg.device if ":" in cfg.device else f"{cfg.device}:0",
        t4_mode=t4_mode,
    )
    # Load sequentially: avoid two simultaneous host checkpoint loads / CLIP downloads.
    pending = peer.submit(_synthesize, cfg, jobs[1::2], t4_mode) if peer else None
    for index, workspace, paths in jobs[::2 if peer else 1]:
        if pending is not None and pending.done():
            pending.result()
        if t4_mode:
            # Independent noise streams, invariant to the number of workers.
            torch.manual_seed(model.opts.seed + index)
        run_viewcrafter(
            workspace, diffusion_dir=cfg.get("diff_folder_name", "diffusion"),
            viewcrafter_model=model, img_ori=list(range(len(paths))),
            video_length=cfg.get("video_length", 25),
        )
    del model
    _release_model()
    if pending is not None:
        pending.result()


def generate_views(cfg, jobs, devices):
    peer = nullcontext()
    if len(devices) == 2 and len(jobs) > 1:
        peer = ProcessPoolExecutor(max_workers=1, mp_context=multiprocessing.get_context("spawn"),
                                   initializer=_pin_worker, initargs=(devices[1],))
    with peer as worker:
        _project(cfg, jobs, peer=worker)
        _synthesize(cfg, jobs, t4_mode=bool(devices), peer=worker)
