import os
import argparse

import numpy as np

import torch

import torch_em
from torch_em.util import load_model
from torch_em.data import MinForegroundSampler
from torch_em.model.cryozoo import (
    get_cryozoounetr, get_cryozoounet, get_encoder_class,
    load_cryodino_encoder_state, load_cryosiam_encoder_state
)

DECODERS = ("unet", "hiera_u", "c3f2", "cagd_3d")


def cryosiam_raw_transform(raw, lower=1.0, upper=99.0):
    """Invert the contrast and scale the intensities to [0, 1], as the CryoSiam pretraining expects."""
    raw = -raw.astype("float32")
    lo, hi = np.percentile(raw, lower), np.percentile(raw, upper)
    return np.clip((raw - lo) / (hi - lo + 1e-7), 0, 1)


def cryodino_raw_transform(raw, lower=0.5, upper=99.5):
    """Scale the intensities to [-1, 1] without contrast inversion, as the CryoDINO pretraining expects."""
    raw = raw.astype("float32")
    lo, hi = np.percentile(raw, lower), np.percentile(raw, upper)
    return 2 * np.clip((raw - lo) / (hi - lo + 1e-7), 0, 1) - 1


RAW_TRANSFORMS = {"cryosiam": cryosiam_raw_transform, "cryodino": cryodino_raw_transform}


def get_loaders(args):
    kwargs = {
        "raw_paths": args.raw_path, "raw_key": "data", "label_paths": args.label_path, "label_key": "data",
        "patch_shape": args.patch_shape, "batch_size": args.batch_size, "ndim": 3, "is_seg_dataset": True,
        "raw_transform": RAW_TRANSFORMS[args.encoder], "sampler": MinForegroundSampler(min_fraction=0.01),
        "num_workers": 4,
    }
    z = args.val_start
    train_loader = torch_em.default_segmentation_loader(
        rois=np.s_[:z], n_samples=args.batch_size * args.iterations, shuffle=True, **kwargs
    )
    val_loader = torch_em.default_segmentation_loader(rois=np.s_[z:], n_samples=4 * args.batch_size, **kwargs)
    return train_loader, val_loader


def get_model(args, checkpoint):
    kwargs = {
        "out_channels": 1, "encoder": args.encoder, "checkpoint_path": checkpoint, "final_activation": "Sigmoid",
        "use_skip_connection": not args.no_skip_connection,
    }
    if args.decoder == "unet":
        return get_cryozoounet(**kwargs)
    return get_cryozoounetr(decoder=args.decoder, **kwargs)


def check_pretrained_init(model, encoder, checkpoint):
    if encoder == "cryosiam":
        expected, actual = load_cryosiam_encoder_state(checkpoint), model.encoder.resnet.state_dict()
    else:
        expected, actual = load_cryodino_encoder_state(checkpoint), model.encoder.vit.state_dict()
    assert expected.keys() == actual.keys(), "The encoder keys do not match the checkpoint."
    assert all(torch.equal(expected[k], actual[k].cpu()) for k in expected), "The encoder weights do not match."
    print(f"All {len(expected)} encoder tensors match the {encoder} checkpoint.")


def check_reconstruction(model, model_class, checkpoint_dir, x, device):
    rebuilt = model_class(**model.init_kwargs)
    print("Rebuilt the model from its init_kwargs:", type(rebuilt).__name__)

    reloaded = load_model(checkpoint_dir, name="latest", device=device).eval()
    model.eval()
    with torch.no_grad():
        y, y_reloaded = model(x), reloaded(x)
    assert torch.allclose(y, y_reloaded, atol=1e-5), "The reloaded model gives different predictions."
    print(f"The model reloaded from {checkpoint_dir} gives the same predictions, output shape {tuple(y.shape)}.")


def train(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    checkpoint = get_encoder_class(args.encoder).get_checkpoint(args.checkpoint_path)
    model = get_model(args, checkpoint)
    check_pretrained_init(model, args.encoder, checkpoint)
    if args.freeze_vit:
        model.encoder.vit.requires_grad_(False)

    train_loader, val_loader = get_loaders(args)
    trainer = torch_em.default_segmentation_trainer(
        name=args.name, model=model, train_loader=train_loader, val_loader=val_loader,
        learning_rate=1e-4, device=device, save_root=args.save_root, mixed_precision=device == "cuda",
        log_image_interval=50,
    )
    trainer.fit(iterations=args.iterations)

    x, _ = next(iter(val_loader))
    checkpoint_dir = os.path.join(args.save_root, "checkpoints", args.name)
    # The trainer compiles the model, so we pass the original class.
    check_reconstruction(trainer.model, type(model), checkpoint_dir, x.to(device), device)


def main():
    parser = argparse.ArgumentParser(description="Finetune a CryoZoo model with a pretrained encoder.")
    parser.add_argument("--raw_path", required=True, help="The tomogram in mrc format.")
    parser.add_argument("--label_path", required=True, help="The binary labels in mrc format.")
    parser.add_argument("--save_root", required=True, help="The folder for the checkpoints and logs.")
    parser.add_argument("--name", default="cryozoounet", help="The name of the checkpoint.")
    parser.add_argument("--checkpoint_path", help="The encoder checkpoint. By default, the script downloads it.")
    parser.add_argument("--encoder", default="cryosiam", choices=list(RAW_TRANSFORMS), help="The pretrained encoder.")
    parser.add_argument("--decoder", default="unet", choices=DECODERS, help="The U-Net or a hybrid 2D/3D decoder.")
    parser.add_argument("--freeze_vit", action="store_true", help="Freeze the vision transformer of CryoDINO.")
    parser.add_argument("--no_skip_connection", action="store_true", help="Do not use the encoder skip connections.")
    parser.add_argument("--patch_shape", type=int, nargs=3, default=[32, 128, 128], help="It must be divisible by 16.")
    parser.add_argument("--batch_size", type=int, default=1, help="The batch size.")
    parser.add_argument("--iterations", type=int, default=1000, help="The number of training iterations.")
    parser.add_argument("--val_start", type=int, default=400, help="The first z-slice of the validation data.")
    args = parser.parse_args()
    if args.freeze_vit and args.encoder != "cryodino":
        parser.error(f"The option --freeze_vit does not work with the encoder {args.encoder}. Use --encoder cryodino.")
    train(args)


if __name__ == "__main__":
    main()
