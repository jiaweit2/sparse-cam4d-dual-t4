"""Run the pinned native PP02 video pipeline on two T4s, not the ViewCrafter pipeline."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory


REVISION = SOURCE_TREE = None
SOURCE_PATHS = (
    ".gitignore", ".gitmodules", "LICENSE", "LICENSE_gaussian_splatting.md",
    "arguments", "diff-gaussian-rasterization", "download_models.py", "gaussian_renderer",
    "lpipsPyTorch", "pointops2", "preprocess", "run.py", "scene", "simple-knn", "train.py", "utils",
)
MODES = ("wan-enhanced", "wan", "consensus", "real")
GB = 10**9


def git(root, *args, data=None):
    return subprocess.check_output(["git", "--no-replace-objects", "-C", root, *args],
                                   input=data, text=True).strip()


def check_source(source):
    if not REVISION or not SOURCE_TREE:
        raise ValueError("No verified dual-T4 native revision pinned yet; refusing to run an unverified checkout")
    if source.is_file():
        heads = git(source.parent, "bundle", "list-heads", source).split()
        if len(heads) != 2 or heads[1] != f"refs/heads/native-{REVISION}":
            raise ValueError(f"Expected a source-only bundle for native revision {REVISION}")
    elif not (source / ".git").exists() or git(source, "rev-parse", "HEAD") != REVISION:
        raise ValueError(f"--source must be a native Git checkout at {REVISION} or its source-only bundle; "
                         "legacy and single-GPU checkouts are not supported")


def export_source(source, bundle):
    """Bundle a parentless tree of committed runtime code, never history, 4DGS or working files."""
    bundle = bundle.parent.resolve() / bundle.name
    if not source.is_dir() or source in bundle.parents or bundle.exists() or bundle.is_symlink():
        raise ValueError("Export from a Git checkout to a new bundle outside that checkout")
    with TemporaryDirectory(dir=bundle.parent) as tmp:
        repo = Path(tmp).resolve()
        git(repo, "init", "--quiet")
        objects = (source / git(source, "rev-parse", "--git-path", "objects")).resolve()
        (repo / ".git/objects/info/alternates").write_text(f"{objects}\n")
        entries = git(source, "ls-tree", REVISION, "--", *SOURCE_PATHS)
        tree = git(repo, "mktree", data=entries + "\n")
        if tree != SOURCE_TREE:
            raise ValueError(f"Unexpected native code tree {tree}; expected {SOURCE_TREE}")
        commit = git(repo, "-c", "user.name=SparseCam4D", "-c", "user.email=export@localhost",
                     "commit-tree", tree, "-m", f"Native PP02 source at {REVISION}")
        ref = f"refs/heads/native-{REVISION}"
        git(repo, "update-ref", ref, commit)
        git(repo, "bundle", "create", repo / "source.bundle", ref)
        (repo / "source.bundle").rename(bundle)


def native_checkout(source, work):
    root = work / f"native-{REVISION}"
    if not root.exists():
        with TemporaryDirectory(dir=work) as tmp:
            bundle = source
            if source.is_dir():
                bundle = Path(tmp) / "source.bundle"
                export_source(source, bundle)
            checkout = Path(tmp) / "native"
            git(work, "clone", "--quiet", "--no-checkout", "--branch", f"native-{REVISION}", bundle, checkout)
            if git(checkout, "rev-parse", "HEAD^{tree}") != SOURCE_TREE:
                raise ValueError("Bundle does not match the pinned native code tree")
            git(checkout, "checkout", "--quiet", "--detach", "HEAD")
            checkout.rename(root)
    if (root.is_symlink() or not (root / ".git").is_dir()
            or git(root, "rev-parse", "HEAD^{tree}") != SOURCE_TREE or git(root, "status", "--porcelain")):
        raise ValueError(f"Unexpected or modified native checkout at {root}; use a fresh --work-dir")
    return root


def cameras(videos):
    files = sorted(videos.iterdir())
    names = [re.fullmatch(r"pp_02_back_to_mat_0([2-5])_.+\.mp4", p.name) for p in files]
    if ([m[1] if m else None for m in names] != list("2345")
            or not all(p.is_file() for p in files)):
        raise ValueError("Use a directory with exactly one pp_02_back_to_mat_0[2-5]_*.mp4 per camera "
                         f"(02, 03, 04, 05), no other entries; found {[p.name for p in files]}")
    if len({(p.stat().st_dev, p.stat().st_ino) for p in files}) != 4:
        raise ValueError("Each camera must refer to a different recording")
    for i, path in enumerate(files):
        print(f"cam{i:02d} <- {path.name}", flush=True)


def model_bytes(root, env, mode, scene):
    # Query the native asset manifest without importing its packages into this launcher.
    prepared = (scene / "prepared.sha256").is_file()
    appearance = mode in ("wan", "wan-enhanced")
    wan = appearance and not (mode == "wan-enhanced" and (scene / "spatial.sha256").is_file())
    query = f"""
import json
from download_models import required_assets
assets = required_assets(training_only={prepared}, wan={wan}, lpips={appearance})
print(json.dumps([(str(a.path), a.size) for a in assets]))
"""
    assets = json.loads(subprocess.check_output([sys.executable, "-c", query], cwd=root, env=env))
    needed = 0
    for name, size in assets:
        path, partial = Path(name), Path(name + ".part")
        if path.is_symlink() or partial.is_symlink():
            raise ValueError(f"Linked model or partial download at {path}")
        if path.exists():
            if not path.is_file() or path.stat().st_size != size:
                raise ValueError(f"Invalid model cache file: {path}. Move it aside and rerun.")
            continue
        if partial.exists() and (not partial.is_file() or partial.stat().st_size > size):
            raise ValueError(f"Invalid partial download: {partial}. Move it aside and rerun.")
        needed += size - (partial.stat().st_size if partial.exists() else 0)
    return needed


def output_bytes(scene, mode, frames, smoke):
    # 720p RGB originals and copies, plus 24 projected targets. Wan also keeps
    # guidance RGBA, up to three int32 correspondences/pixel, diffusion and masks.
    per_virtual = {"real": 0, "consensus": 4, "wan": 25, "wan-enhanced": 31}[mode]
    total = (3 if smoke else 7) * GB
    if not (scene / "prepared.sha256").is_file():
        total += (17 if smoke else frames or 114) * 1280 * 720 * (2 * 4 * 3 + 24 * per_virtual)
    else:
        scene = scene / "model"
    used = sum(p.stat().st_size for p in scene.rglob("*") if not p.is_symlink() and p.is_file())
    return max(2 * GB, total - used)


def check_space(budgets):
    volumes = {}
    for path, size in budgets:
        path.mkdir(parents=True, exist_ok=True)
        if not os.access(path, os.W_OK | os.X_OK):
            raise ValueError(f"Not writable: {path}")
        print(f"Budget {size / GB:.2f} GB at {path}", flush=True)
        device = path.stat().st_dev
        volume, used = volumes.get(device, (path, 0))
        volumes[device] = volume, used + size
    for path, needed in volumes.values():
        free = shutil.disk_usage(path).free
        if free < needed:
            raise ValueError(f"Insufficient disk on {path}'s volume: need about {needed / GB:.2f} GB, "
                             f"{free / GB:.2f} GB free. Use larger storage for work, models or results.")


def run(args):
    source = args.source.expanduser().resolve()
    check_source(source)
    if args.export_source:
        export_source(source, args.export_source.expanduser().absolute())
        print(f"Exported native {REVISION} to {args.export_source}")
        return

    videos = args.videos.expanduser().resolve()
    cameras(videos)
    work = args.work_dir.expanduser().resolve()
    models = Path(os.getenv("SPARSECAM4D_MODEL_DIR") or work / "models").expanduser().resolve()
    results = (args.output_root or work / "results").expanduser().resolve()
    suffix = "-smoke" if args.smoke else f"-{args.frames}f" if args.frames else ""
    scene = results / f"pp02-02-05-{args.mode}{suffix}"
    for path in (work, models, results):
        if any(parent == path or parent in path.parents for parent in (source, videos)):
            raise ValueError(f"Keep storage outside the input and source directories: {path}")
        if any((p / "capture.json").exists() for p in (path, *path.parents)):
            raise ValueError(f"Refusing to write inside an existing capture: {path}")
    if any((work / name).is_symlink() for name in ("cache", "tmp", ".pp02.lock")):
        raise ValueError("Use a dedicated --work-dir without linked cache, tmp or lock paths")
    if not args.check_input:
        if scene == models or scene in models.parents or models in scene.parents:
            raise ValueError("Keep the model cache and output scene separate")
        if scene.is_symlink() or (scene.exists() and not args.resume):
            raise ValueError(f"Refusing to overwrite {scene}; choose another --output-root")
        if args.resume and not (scene / "capture.json").is_file():
            raise ValueError(f"No capture to resume at {scene}")
        if " " in str(work):
            raise ValueError("Use a --work-dir without spaces for the native CUDA build")

    env = {k: v for k, v in os.environ.items() if not k.startswith("SPARSECAM4D_")}
    for name in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV", "CONDA_PREFIX", "CC", "CXX"):
        env.pop(name, None)
    cache = work / "cache"
    env.update(SPARSECAM4D_GPU_PROFILE="dual-t4", SPARSECAM4D_CAMERA_PATH="arc150",
               SPARSECAM4D_VIRTUAL_SUPERVISION=args.mode, SPARSECAM4D_MODEL_DIR=str(models),
               TORCH_CUDA_ARCH_LIST="7.5", PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1",
               XDG_CACHE_HOME=str(cache), UV_CACHE_DIR=str(cache / "uv"), PIP_CACHE_DIR=str(cache / "pip"),
               UV_PYTHON_INSTALL_DIR=str(cache / "python"), TMPDIR=str(work / "tmp"))
    if not args.check_input:
        devices = [device.strip() for device in env.setdefault("CUDA_VISIBLE_DEVICES", "0,1").split(",")]
        if len(devices) != 2 or len(set(devices)) != 2 or not all(devices) or "-1" in devices:
            raise ValueError("Expose exactly two different T4s in CUDA_VISIBLE_DEVICES")

    work.mkdir(parents=True, exist_ok=True)
    with (work / ".pp02.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError(f"Another PP02 launcher is using {work}") from error
        root = native_checkout(source, work)
        (work / "tmp").mkdir(exist_ok=True)
        command = [sys.executable, "run.py", str(videos)]
        if args.check_input:
            command.append("--check-input")
        else:
            cold = not (root / ".sparsecam4d/wan22-5b-env/.native-build").is_file()
            check_space([(work, (40 if cold else 2) * GB), (models, model_bytes(root, env, args.mode, scene)),
                         (results, output_bytes(scene, args.mode, args.frames, args.smoke))])
            command.extend(["--output", str(scene)])
            if args.smoke:
                command.append("--smoke")
            elif args.resume:
                command.append("--resume")
            if args.mode != "real" and not args.smoke:
                command.extend(["--views-per-gap", "8"])
        if args.frames:
            command.extend(["--frames", str(args.frames)])
        print(f"Native {REVISION}, dual-t4, arc150, {args.mode}: {command}", flush=True)
        subprocess.run(command, cwd=root, env=env, check=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--source", required=True, type=Path,
                        help=f"Native checkout at {REVISION or '(not yet pinned)'} or exported bundle")
    parser.add_argument("videos", type=Path, nargs="?", help="Only PP02 cameras 02, 03, 04 and 05")
    parser.add_argument("--work-dir", type=Path, help="Dedicated persistent disk for native code and caches")
    parser.add_argument("--output-root", type=Path, help="Results parent (default: WORK_DIR/results)")
    parser.add_argument("--mode", choices=MODES, default=MODES[0])
    parser.add_argument("--frames", type=int, help="Explicit prefix length (normally all frames)")
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--export-source", type=Path, metavar="BUNDLE", help="Create a portable code-only bundle")
    action.add_argument("--check-input", action="store_true", help="CPU-only native decode and timing check")
    action.add_argument("--smoke", action="store_true", help="Fresh 17-frame enhanced GPU trial with bounded training")
    action.add_argument("--run", action="store_true", help="Start native training in a new scene")
    action.add_argument("--resume", action="store_true", help="Resume a matching non-trial scene")
    args = parser.parse_args(argv)
    if args.export_source:
        if args.videos or args.work_dir or args.output_root or args.frames is not None or args.mode != MODES[0]:
            parser.error("Use --export-source with --source only")
    elif not args.videos or not args.work_dir:
        parser.error("Supply a video directory and --work-dir")
    if args.frames is not None and args.frames < 2:
        parser.error("--frames must be at least 2")
    if args.smoke and (args.frames is not None or args.mode != MODES[0]):
        parser.error("--smoke requires wan-enhanced without --frames")
    for name in ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE", "GIT_OBJECT_DIRECTORY", "GIT_COMMON_DIR"):
        os.environ.pop(name, None)
    try:
        run(args)
    except (ValueError, OSError, RuntimeError, subprocess.CalledProcessError) as error:
        sys.exit(f"PP02 stopped: {error}")


if __name__ == "__main__":
    main()
