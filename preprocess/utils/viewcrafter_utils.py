"""Stage 2b: ViewCrafter wrapper — generate pseudo views per timestamp."""
import os
import sys
from concurrent.futures import ThreadPoolExecutor
import torch
import torchvision.transforms.functional as TF
from PIL import Image
from loguru import logger

from utils import load_submodule  # noqa: E402
from utils.workspace import available_workspace, attention_tokens, vae_frames

_SUBMODULES = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "submodules")
_VC_PATH = os.path.join(_SUBMODULES, "ViewCrafter")

# ViewCrafter's internal imports use `from utils.pvd_utils` / `from utils.diffusion_utils`.
# We must ensure ViewCrafter/ is in sys.path *before* the project root so that
# `utils` resolves to ViewCrafter/utils/ (which has __init__.py) for those imports.
if _VC_PATH not in sys.path:
    sys.path.insert(0, _VC_PATH)

_pvd = load_submodule("pvd_utils", os.path.join(_VC_PATH, "utils", "pvd_utils.py"))
save_render = _pvd.save_render
save_video = _pvd.save_video

# Also pre-load diffusion_utils so viewcrafter.py's `from utils.diffusion_utils` resolves
load_submodule("utils.diffusion_utils", os.path.join(_VC_PATH, "utils", "diffusion_utils.py"))
load_submodule("utils.pvd_utils", os.path.join(_VC_PATH, "utils", "pvd_utils.py"))

from viewcrafter import ViewCrafter  # noqa: E402


def build_viewcrafter_model(
    ckpt_path: str = None,
    config_path: str = None,
    device: str = "cuda:0",
    t4_mode: bool = False,
    ddim_steps: int = 50,
) -> ViewCrafter:
    """Instantiate ViewCrafter model (no save_dir yet; set per-workspace via set_save_dir)."""
    model = ViewCrafter(
        save_dir=None,
        mode="sparse",
        ckpt_path=ckpt_path,
        config_path=config_path,
        device=device,
        t4_mode=t4_mode,
        ddim_steps=ddim_steps,
    )
    logger.info(f"ViewCrafter model loaded: {ddim_steps} DDIM steps")
    return model


def _load_clip(folder, files):
    frames = []
    for fname in files:
        with Image.open(os.path.join(folder, fname)) as image:
            frames.append(TF.pil_to_tensor(image.convert("RGB")))
    return torch.stack(frames).permute(0, 2, 3, 1)


def run_viewcrafter(
    workspace: str,
    pts_render_dir: str = "pts_render",
    diffusion_dir: str = "diffusion",
    viewcrafter_model: ViewCrafter = None,
    img_ori: list = None,
    video_length: int = 25,
):
    """Run ViewCrafter on rendered point cloud images to generate pseudo views.

    Reads sorted PNGs from workspace/pts_render_dir, generates diffusion results
    in video_length-frame clips (one per adjacent camera pair), saves to workspace/diffusion_dir.

    Args:
        workspace: directory containing pts_render_dir and where diffusion_dir will be created.
        pts_render_dir: subdir with rendered point cloud frames.
        diffusion_dir: subdir to save generated pseudo-view frames.
        viewcrafter_model: pre-loaded ViewCrafter instance.
        img_ori: list of anchor frame indices (one per train cam); default [0,1,...,N-1].
        video_length: frames per interpolation clip (default 25).
    """
    assert viewcrafter_model is not None, "Pass a pre-loaded ViewCrafter model"
    assert os.path.isdir(workspace), f"workspace does not exist: {workspace}"

    viewcrafter_model.set_save_dir(workspace)

    # Load rendered point cloud images
    render_files = sorted(
        f for f in os.listdir(os.path.join(workspace, pts_render_dir)) if f.endswith(".png")
    )
    if img_ori is None:
        # One anchor per train cam: 0, video_length-1, 2*(video_length-1), ...
        n_clips = (len(render_files) - 1) // (video_length - 1)
        img_ori = list(range(n_clips + 1))

    expected = (len(img_ori) - 1) * (video_length - 1) + 1
    if len(render_files) != expected:
        raise ValueError(f"Expected {expected} projected frames at {workspace}, got {len(render_files)}")
    logger.info(f"[ViewCrafter] Generating {len(img_ori)-1} clips at {workspace}")

    folder = os.path.join(workspace, pts_render_dir)
    diffusion_results = None
    with ThreadPoolExecutor(1) as reader:
        pending = reader.submit(_load_clip, folder, render_files[:video_length])
        for start in range(0, expected - 1, video_length - 1):
            end = start + video_length
            frames = pending.result()
            if end < expected:
                pending = reader.submit(_load_clip, folder, render_files[end-1:end-1+video_length])
            if diffusion_results is None:
                diffusion_results = torch.empty((expected, *frames.shape[1:]), dtype=torch.float32)
            model = viewcrafter_model
            if model.t4_mode:
                budget = available_workspace(model.device)
                for block in model.transformer_blocks:
                    block.batch_token_limit = attention_tokens(budget, block.norm1.normalized_shape[0])
                model.diffusion.vae_batch = vae_frames(budget, video_length)
            renderings = frames.to(model.device).float().div_(255)
            clip = model.run(renderings, save=False)
            diffusion_results[start:end].copy_(clip)
            diffusion_results[start] = frames[0].float() / 255
            diffusion_results[end - 1] = frames[-1].float() / 255
            del clip, renderings, frames

    save_render(diffusion_results, os.path.join(workspace, diffusion_dir))
    save_video(diffusion_results, os.path.join(workspace, "diffusion_vc.mp4"))
    logger.info(f"[ViewCrafter] Saved {len(diffusion_results)} frames to {diffusion_dir}")
