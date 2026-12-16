"""Estimate temporary inference storage without reserving memory on another GPU."""


def available_workspace(device):
    import torch
    free, total = torch.cuda.mem_get_info(device)
    cached = torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)
    # Count only half of idle allocator blocks; fragmented blocks may not fit.
    return max(0, free + cached // 2 - max(2 << 30, total // 8))


def projection_batch(workspace, points, pixels, output_pixels, views):
    # Point copies/transforms, ten fragments per pixel, and full-size RGB.
    per_view = 128 * points + 384 * pixels + 24 * output_pixels
    return min(views, max(1, workspace // (2 * per_view)))


def attention_tokens(workspace, channels):
    # Leave space for UNet residuals, convolution workspaces and autocast.
    return max(1, workspace // (4 * 32 * channels))


def vae_frames(workspace, video_length):
    # The 2D VAE retains encoder skips and materializes full latent attention.
    return min(video_length, max(1, workspace // (3 << 30)))
