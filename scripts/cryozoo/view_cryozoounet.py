import os
import argparse

import mrcfile
import numpy as np

import napari

import torch

from torch_em.util import load_model

# The checkpoint stores the raw transform by name, so this script must import both functions.
from train_cryozoounet import RAW_TRANSFORMS, cryodino_raw_transform, cryosiam_raw_transform  # noqa


def predict_crop(checkpoint_dir, raw, raw_transform):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_model(checkpoint_dir, name="latest", device=device).eval()
    with torch.no_grad():
        pred = model(torch.from_numpy(raw_transform(raw))[None, None].to(device))
    return pred[0, 0].cpu().numpy()


def view(args):
    bb = tuple(slice(start, start + size) for start, size in zip(args.start, args.crop_shape))
    with mrcfile.mmap(args.raw_path, "r", permissive=True) as f:
        raw = np.array(f.data[bb])
    with mrcfile.mmap(args.label_path, "r", permissive=True) as f:
        labels = np.array(f.data[bb]).astype("uint8")

    raw_transform = RAW_TRANSFORMS[args.encoder]
    pred = predict_crop(os.path.join(args.save_root, "checkpoints", args.name), raw, raw_transform)

    v = napari.Viewer()
    v.add_image(raw_transform(raw), name="raw (scaled)")
    v.add_image(pred, name="prediction", colormap="magma", blending="additive", contrast_limits=(0, 1))
    v.add_labels(labels, name="labels").contour = 1
    napari.run()


def main():
    parser = argparse.ArgumentParser(description="Show the prediction of a finetuned CryoZoo model in napari.")
    parser.add_argument("--raw_path", required=True, help="The tomogram in mrc format.")
    parser.add_argument("--label_path", required=True, help="The binary labels in mrc format.")
    parser.add_argument("--save_root", required=True, help="The folder with the checkpoints.")
    parser.add_argument("--name", default="cryozoounet", help="The name of the checkpoint.")
    parser.add_argument("--encoder", default="cryosiam", choices=list(RAW_TRANSFORMS), help="The encoder of the model.")
    parser.add_argument("--start", type=int, nargs=3, default=[400, 48, 48], help="The start of the crop.")
    parser.add_argument("--crop_shape", type=int, nargs=3, default=[64, 256, 256], help="It must be divisible by 16.")
    args = parser.parse_args()
    view(args)


if __name__ == "__main__":
    main()
