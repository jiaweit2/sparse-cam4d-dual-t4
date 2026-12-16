"""One scene, two rendering devices, one optimizer and topology owner."""
from contextlib import nullcontext
from collections import OrderedDict
from copy import copy, deepcopy
from typing import NamedTuple, Optional

import torch
from torch.utils.checkpoint import checkpoint


POINT_LEAVES = ("_xyz", "_features_dc", "_features_rest", "_opacity", "_scaling",
                "_rotation", "_t", "_scaling_t", "_rotation_r", "env_map")


class TensorCache:
    """Byte-bounded LRU for immutable, detached targets on a single device."""

    def __init__(self, budget):
        self.entries = OrderedDict()
        self.used = 0
        self.resize(budget)

    def resize(self, budget):
        self.budget = budget
        while self.entries and self.used > budget:
            _, (_, size) = self.entries.popitem(last=False)
            self.used -= size

    def get(self, key, compute):
        if key in self.entries:
            self.entries.move_to_end(key)
            return self.entries[key][0]
        values = compute()
        size = sum(t.numel() * t.element_size() for t in values)
        if size <= self.budget:
            self.entries[key] = (values, size)
            self.used += size
            self.resize(self.budget)
        return values


def device_headroom(device):
    free, total = torch.cuda.mem_get_info(device)
    idle = torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)
    reserve = (3 if device.index == 0 else 2) << 30
    return max(0, free + idle // 2 - max(reserve, total // 8))


def deformation_chunk(points, headroom):
    # Allow for dense SH gradients and rasterizer state before budgeting
    # pointwise FP32 planes, MLP activations and their backward temporaries.
    affordable = max(0, headroom - points * 2048) // (16 << 10)
    if affordable >= points:
        return 0
    return max(8192, affordable // 8192 * 8192)


def active_sh_rest(model):
    # The native kernels receive a row stride and read only a prefix of the SH bands.
    width = (model.active_sh_degree + 1) ** 2 * (model.active_sh_degree_t + 1)
    if width - 1 >= model._features_rest.shape[1]:
        return model._features_rest
    return model._features_rest[:, :width - 1]


def _packed_storage(dc, rest):
    """Recognize adjacent DC/rest views, including ones reloaded from a checkpoint."""
    width = 1 + rest.shape[1]
    stride = (width * 3, 3, 1)
    if (dc.stride() == rest.stride() == stride and dc.storage_offset() == 0
            and rest.storage_offset() == 3
            and dc.untyped_storage().data_ptr() == rest.untyped_storage().data_ptr()):
        return dc.detach().as_strided((len(dc), width, 3), stride)
    return None


class _PackedSH(torch.autograd.Function):
    @staticmethod
    def forward(ctx, storage, dc, rest):
        return storage.view_as(storage)

    @staticmethod
    def backward(ctx, gradient):
        return None, gradient[:, :1], gradient[:, 1:]


def native_sh_features(model):
    dc, rest = model._features_dc, active_sh_rest(model)
    storage = _packed_storage(dc, rest)
    if storage is not None:
        return _PackedSH.apply(storage, dc, rest)
    return torch.cat((dc, rest), dim=1)


def training_state(cameras, env_optimizer):
    # Camera leaves aren't registered on an nn.Module. Adam only saves their moments.
    return {
        "poses": {cid: (camera.q.detach(), camera.T.detach()) for cid, camera in cameras.cameras.items()},
        "environment": env_optimizer.state_dict() if env_optimizer is not None else None,
        "cuda_rng": torch.cuda.get_rng_state() if torch.cuda.is_available() else None,
    }


@torch.no_grad()
def restore_training_state(state, cameras, env_optimizer):
    # Adam matches pose moments positionally, not by camera ID.
    if list(state["poses"]) != list(cameras.cameras):
        raise ValueError("Training cameras differ from checkpoint")
    for cid, (q, translation) in state["poses"].items():
        camera = cameras.get_camera(cid)
        camera.q.copy_(q)
        camera.T.copy_(translation)
    if env_optimizer is not None:
        env_optimizer.load_state_dict(state["environment"])
    if state["cuda_rng"] is not None:
        torch.cuda.set_rng_state(state["cuda_rng"])


def deform_in_chunks(field, xyz, scales, rotations, opacity, times, chunk_size):
    """Recompute pointwise HexPlane activations in backward, not the rasterizer."""
    chunks = []
    for start in range(0, len(xyz), chunk_size):
        rows = slice(start, start + chunk_size)
        chunks.append(checkpoint(field, xyz[rows], scales[rows], rotations[rows], opacity[rows],
                                 None, times[rows], use_reentrant=False, preserve_rng_state=False))
    return tuple(None if parts[0] is None else torch.cat(parts) for parts in zip(*chunks))


class ViewStats(NamedTuple):
    radii: torch.Tensor
    point_grad: torch.Tensor
    time_grad: Optional[torch.Tensor]


class ViewResult(NamedTuple):
    stats: Optional[ViewStats]
    metrics: Optional[tuple]
    visible: torch.Tensor
    finite: Optional[torch.Tensor] = None


def backward_loss(model, loss, real_rgb, points, radii, batch_size, densifying):
    """Weight every view by the global batch, not by the local shard length."""
    stats = None
    temporal = model.gaussian_dim == 4
    if densifying and batch_size > 1 and real_rgb is not None:
        inputs = [points, model._t] if temporal else [points]
        point_grad, *t_grad = torch.autograd.grad(real_rgb / batch_size, inputs, retain_graph=True)
        stats = ViewStats(radii, point_grad[:, :2].norm(dim=-1), t_grad[0][:, 0] if temporal else None)
    loss = loss / batch_size
    loss.backward()
    if densifying and batch_size == 1:
        # The original single-view path uses the complete objective.
        stats = ViewStats(radii, points.grad[:, :2].norm(dim=-1), model._t.grad[:, 0] if temporal else None)
    return loss.detach(), stats


@torch.no_grad()
def add_batch_stats(model, stats, batch_size):
    """Apply the original visibility normalization, in sample order, on the owner."""
    if not stats:
        return
    device = model._xyz.device
    radii = torch.stack([s.radii.to(device) for s in stats], 1)
    count = (radii > 0).sum(1)
    visible = count > 0
    model.max_radii2D[visible] = torch.maximum(model.max_radii2D[visible], radii.amax(1)[visible])

    def normalize(values):
        grad = torch.stack([v.to(device) for v in values], 1).sum(1)
        grad[visible] = grad[visible] * batch_size / count[visible]
        return grad.unsqueeze(1)

    model.add_densification_stats_grad(
        normalize([s.point_grad for s in stats]), visible,
        normalize([s.time_grad for s in stats]) if model.gaussian_dim == 4 else None,
        denom=len(stats),
    )


def _leaf(tensor, device):
    return tensor.detach().to(device, copy=True).requires_grad_(tensor.requires_grad)


def _camera(camera, device):
    replica = copy(camera)
    replica.data_device = device
    for name, value in vars(camera).items():
        if isinstance(value, torch.Tensor):
            setattr(replica, name, _leaf(value, device))
    return replica


@torch.no_grad()
def _reduce(source, replica, visible=None):
    grad = replica.grad
    if grad is None:
        return
    if source.grad is None and source.shape == grad.shape:
        source.grad = grad.to(source.device, copy=True)
    else:
        if source.grad is None:
            source.grad = torch.zeros_like(source)
        target = source.grad
        if source.shape != grad.shape:
            target = target[:, :grad.shape[1]]
        if target.shape != grad.shape:
            raise RuntimeError("Replica gradient does not match the owner's active coefficients")
        # Native SH backward only writes rows with positive radius. Send the
        # union for all peer views once, without making Adam's gradient sparse.
        if visible is not None and grad.numel():
            indices = visible.nonzero().flatten()
            for rows in indices.split(32768):
                owner_rows = rows.to(source.device, non_blocking=True)
                delta = grad.index_select(0, rows).to(source.device, non_blocking=True)
                target.index_copy_(0, owner_rows, target.index_select(0, owner_rows).add_(delta))
        elif grad.numel() <= 4194304:
            target.add_(grad.to(source.device, non_blocking=True))
        else:
            for start in range(0, len(grad), 65536):
                rows = slice(start, start + 65536)
                target[rows].add_(grad[rows].to(source.device, non_blocking=True))
    replica.grad = None


class DualTraining:
    """Accumulate each shard locally, then sum globally weighted gradients once."""

    def __init__(self, pool, model, cameras, background, perceptual, device, *, native_sh=False):
        self.pool = pool
        self.device = device
        self.native_sh = native_sh
        self.primary = (model, cameras, background, perceptual)
        self.peer = copy(model)
        self.peer.optimizer = None
        for name in ("max_radii2D", "xyz_gradient_accum", "t_gradient_accum", "denom"):
            setattr(self.peer, name, None)
        for name in POINT_LEAVES:
            setattr(self.peer, name, None)
        self.peer._distortion_list = deepcopy(model._distortion_list).to(device)
        self.cameras = copy(cameras)
        self.cameras.cameras = {cid: _camera(cam, device) for cid, cam in cameras.cameras.items()}
        self.background = background.to(device, copy=True)
        self.perceptual = deepcopy(perceptual).to(device)
        self.perceptual.device = device
        self.fixed_pairs = list(zip(model._distortion_list.parameters(), self.peer._distortion_list.parameters()))
        for cid, cam in cameras.cameras.items():
            other = self.cameras.get_camera(cid)
            self.fixed_pairs.extend(((cam.q, other.q), (cam.T, other.T)))

    def _refresh_full_sh(self, model):
        # At full degree, reuse the rasterizer layout instead of allocating a
        # second full coefficient array per view. Keep both Adam leaf identities.
        dc, rest = model._features_dc, model._features_rest
        storage = _packed_storage(dc, rest)
        if storage is None:
            storage = torch.cat((dc, rest), dim=1)
            dc.set_(storage[:, :1])
            rest.set_(storage[:, 1:])
        peer = self.peer
        target = None if peer._features_dc is None else _packed_storage(peer._features_dc, peer._features_rest)
        if target is None or target.shape != storage.shape:
            peer._features_dc = peer._features_rest = target = None
            target = torch.empty_like(storage, device=self.device)
            peer._features_dc = target[:, :1].requires_grad_(dc.requires_grad)
            peer._features_rest = target[:, 1:].requires_grad_(rest.requires_grad)
        target.copy_(storage, non_blocking=True)

    @torch.no_grad()
    def _refresh(self):
        model = self.primary[0]
        self.peer.active_sh_degree = model.active_sh_degree
        self.peer.active_sh_degree_t = model.active_sh_degree_t
        pairs = self.fixed_pairs.copy()
        for source, replica in self.fixed_pairs:
            if source.requires_grad or replica.requires_grad:
                replica.copy_(source, non_blocking=True)
                replica.requires_grad_(source.requires_grad)
        # Pruning and opacity resets replace Parameters, even at equal shapes.
        # Re-read the leaves without retaining a retired owner cloud across steps.
        packed = self.native_sh and active_sh_rest(model) is model._features_rest
        if packed:
            self._refresh_full_sh(model)
        for name in POINT_LEAVES:
            source = getattr(model, name)
            if source is None:
                continue
            if packed and name in ("_features_dc", "_features_rest"):
                pairs.append((source, getattr(self.peer, name)))
                continue
            data = active_sh_rest(model) if name == "_features_rest" and self.native_sh else source
            replica = getattr(self.peer, name)
            if replica is None or data.shape != replica.shape:
                setattr(self.peer, name, None)
                del replica
                replica = _leaf(data, self.device)
                setattr(self.peer, name, replica)
            else:
                replica.copy_(data, non_blocking=True)
                replica.requires_grad_(source.requires_grad)
            pairs.append((source, replica))
        return pairs

    def _secondary(self, view, batch):
        context = torch.cuda.device(self.device) if self.device.type == "cuda" else nullcontext()
        with context:
            return [view(i, batch[i], self.peer, self.cameras, self.background, self.perceptual)
                    for i in range(1, len(batch), 2)]

    def backward(self, view, batch):
        if len(batch) < 2:
            raise ValueError("Dual training requires at least two views per batch")
        pairs = self._refresh()
        future = self.pool.submit(self._secondary, view, batch)
        results = [None] * len(batch)
        try:
            for i in range(0, len(batch), 2):
                results[i] = view(i, batch[i], *self.primary)
        finally:
            results[1::2] = future.result()
        for source, replica in pairs:
            visible = None
            if self.native_sh and source is self.primary[0]._features_rest:
                visible = results[1].visible.clone()
                for result in results[3::2]:
                    visible.logical_or_(result.visible)
            _reduce(source, replica, visible)
        return results
