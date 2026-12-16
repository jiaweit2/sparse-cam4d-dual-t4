"""Create explicit preprocessing and training configs for synchronized 720p scenes."""
from argparse import ArgumentParser
from pathlib import Path

from omegaconf import OmegaConf


SCENES = {"pp02": 114, "cookie03": 204}
REPO = Path(__file__).resolve().parents[1]


def profiles(scene, root, weights, model_path, ddim_steps):
    frames = SCENES[scene]
    prep = OmegaConf.load(REPO / "preprocess/configs/balloon1.yaml")
    prep.train_cams = ["cam01", "cam02", "cam04"]
    prep.cam_root = str(root / "images")
    prep.output_root = str(root)
    prep.expected_frames = frames
    prep.expected_size = [1280, 720]
    prep.ddim_steps = ddim_steps
    prep.gpu_id = 0
    for key in ("vggt_model_path", "viewcrafter_ckpt_path", "roma_indoor_ckpt",
                "dinov2_ckpt", "flowformer_ckpt", "vda_ckpt"):
        prep[key] = str(weights / Path(prep[key]).name)

    train = OmegaConf.load(REPO / "configs/nvidia/balloon1.yaml")
    train.batch_size = 2
    train.target_ts_train = train.target_ts_test = [0, frames - 1]
    train.ModelParams.update({
        "source_path": str(root), "model_path": str(model_path), "experiment_name": scene,
        "ply_file": "vc_roma_sfm_300.ply", "Ntime": frames,
    })
    train.ModelHiddenParams.kplanes_config.resolution[3] = frames + 1
    train.OptimizationParams.densify_grad_t_threshold = 0.0002 / 40
    return prep, train


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--scene", required=True, choices=SCENES)
    parser.add_argument("--root", required=True, type=Path, help="Writable scene containing images/")
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--model-path", required=True, type=Path)
    parser.add_argument("--ddim-steps", type=int, choices=(25, 50), default=25)
    args = parser.parse_args()
    root = args.root.resolve()
    prep, train = profiles(args.scene, root, args.weights.resolve(), args.model_path.resolve(), args.ddim_steps)
    root.mkdir(parents=True, exist_ok=True)
    for name, config in (("preprocess", prep), ("train", train)):
        path = root / f"{name}.yaml"
        with path.open("x") as stream:
            OmegaConf.save(config, stream)
        print(path)
