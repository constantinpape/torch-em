"""CryoZoo: pretrained models for cryo-electron tomography (cryo-ET) in the torch-em segmentation framework.

CryoZoo integrates published pretrained cryo-ET models into torch-em, so that you can finetune and use them
for segmentation like the other torch-em models. It has two models, which support all the pretrained encoders:
- `CryoZooUNet`: a 3D U-Net with a convolutional decoder.
- `CryoZooUNETR`: a UNETR with one of the hybrid 2D/3D decoders from `torch_em.model.hybrid_unetr`.

The pretrained encoders are:
- "cryosiam": the 3D ResNet of CryoSiam, described in https://doi.org/10.1101/2025.11.11.687379.
  The authors release the weights under the MIT license at https://huggingface.co/frosinastojanovska/cryosiam_v1.0.
- "cryodino": the 3D ViT-L of CryoDINO, described in https://arxiv.org/abs/2611.35228.
  The authors release the weights under the CC BY-NC-ND 4.0 license at https://huggingface.co/kmin06/CryoDINO.
  This license does not permit commercial use, and it does not permit you to share adapted material.

Please cite the corresponding publication if you use the pretrained weights in your research.

This module does not contain code from CryoSiam or CryoDINO. It builds the encoders from the ResNet of MONAI and from
the transformer blocks of timm. The parameter names match the checkpoints.
"""

import os
import re
import math
from functools import partial
from collections import OrderedDict
from typing import List, Optional, Sequence, Tuple, Union

import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from monai.networks.nets import ResNet
except ImportError:
    ResNet = None

try:
    from timm.models.vision_transformer import Block
except ImportError:
    Block = None

from ..util.util import get_cache_directory
from .hybrid_unetr import HybridUNETR, fold_z
from .unet import UNetBase, Decoder, ConvBlock3d, Upsampler3d


CRYOSIAM_URL = "https://huggingface.co/frosinastojanovska/cryosiam_v1.0/resolve/main/dense_simsiam_pretrained.ckpt"
CRYOSIAM_CHECKSUM = "19957ef7eba45658432a81d37ac1764db65f97ddbfcd55bee3c190f51a9b17e7"

CRYODINO_URL = "https://huggingface.co/kmin06/CryoDINO/resolve/main/teacher_checkpoint_high_res_p128.pth"
CRYODINO_CHECKSUM = "41862bd10faccff33691bbee405d7e2bb952009ec14bb569cd18d5959b5b026d"

ENCODERS = {}  # The encoders of CryoZoo by name. The register_encoder decorator fills it at import.


def register_encoder(name: str):
    """Add an encoder class to `ENCODERS` under the given name.

    Use this function as a decorator for the encoder class.

    Args:
        name: The name of the encoder.

    Returns:
        The decorator, which adds the encoder class and returns it unchanged.
    """
    def register(encoder_class):
        ENCODERS[name] = encoder_class
        return encoder_class
    return register


def get_encoder_class(name: str):
    """Get an encoder class from `ENCODERS`.

    Args:
        name: The name of the encoder.

    Returns:
        The encoder class.
    """
    if name not in ENCODERS:
        raise ValueError(f"The encoder '{name}' is not supported. Choose one of {list(ENCODERS)}.")
    return ENCODERS[name]


class CryoZooEncoder(nn.Module):
    """The base class for the encoders of `CryoZooUNet` and `CryoZooUNETR`.

    To add an encoder, make a subclass and decorate it with `register_encoder`. The subclass must:
    - set `features`: the number of channels of each skip connection and of the bottleneck, from fine to coarse.
    - set `scale_factors`: the downsampling factor between two consecutive entries of `features`.
    - set `stem_scale_factor`: the downsampling factor between the input and the first skip connection.
    - implement `forward`: it returns the bottleneck and the list of skip connections, from fine to coarse.
      If `use_skip_connection` is False, the list contains None for each skip connection.

    If all the levels differ by a factor of 2, the subclass can call `set_levels` to set these attributes.

    If pretrained weights exist, the subclass must also:
    - set `url`, `checksum` and `cache_name`: the URL and the SHA256 checksum of the checkpoint,
      and the name of its folder in the torch-em cache directory.
    - implement `load_pretrained`.

    A scale factor is an integer or a list with one integer for each spatial axis (Z, Y, X).

    Args:
        in_channels: The number of input channels.
        min_stride: The stride of the finest skip connection. The encoder does not return finer levels.
        use_skip_connection: Whether to return the skip connections.
    """
    url: Optional[str] = None
    checksum: Optional[str] = None
    cache_name: Optional[str] = None

    def __init__(self, in_channels: int = 1, min_stride: int = 1, use_skip_connection: bool = True):
        super().__init__()
        self.in_channels = in_channels
        self.min_stride = min_stride
        self.use_skip_connection = use_skip_connection
        self.return_outputs = True
        self.features: List[int] = []
        self.scale_factors: List[Union[int, List[int]]] = []
        self.stem_scale_factor: Union[int, List[int]] = 1

    @property
    def out_channels(self):
        """The number of channels of the bottleneck."""
        return self.features[-1]

    @property
    def strides(self) -> List[Tuple[int, ...]]:
        """The stride (Z, Y, X) of each entry of `features`, relative to the input."""
        factors = [self.stem_scale_factor, *self.scale_factors]
        return [tuple(s) for s in np.cumprod([np.broadcast_to(f, 3) for f in factors], axis=0).tolist()]

    def set_levels(self, features: Sequence[int]) -> None:
        """Set the level attributes for strides 1, 2, 4, ... and leave out the levels finer than `min_stride`.

        Args:
            features: The number of channels at stride 1, 2, 4, ... The last entry is the bottleneck.
        """
        strides = [2 ** i for i in range(len(features))]
        if self.min_stride not in strides[:-1]:
            raise ValueError(f"The min_stride {self.min_stride} is not supported. Choose one of {strides[:-1]}.")
        self.features = list(features[strides.index(self.min_stride):])
        self.scale_factors = [2] * (len(self.features) - 1)
        self.stem_scale_factor = self.min_stride

    def __len__(self):
        return len(self.scale_factors)

    @classmethod
    def get_checkpoint(cls, checkpoint_path: Optional[Union[str, os.PathLike]] = None, download: bool = True) -> str:
        """Get the filepath to the pretrained checkpoint.

        If you pass `checkpoint_path`, this method uses this file.
        Otherwise, it uses the checkpoint in the torch-em cache directory, and it downloads the checkpoint if needed.
        See `torch_em.util.util.get_cache_directory` for the cache directory.

        Args:
            checkpoint_path: The filepath to a checkpoint on disk.
            download: Whether to download the checkpoint if it is not in the cache yet.

        Returns:
            The filepath to the checkpoint.
        """
        if checkpoint_path is not None:
            if not os.path.exists(checkpoint_path):
                raise FileNotFoundError(f"The checkpoint {checkpoint_path} does not exist.")
            return str(checkpoint_path)

        if cls.url is None:
            raise NotImplementedError(f"The encoder {cls.__name__} does not have pretrained weights.")

        import pooch  # We import pooch here, so that 'import torch_em' does not need it.

        folder = os.path.join(get_cache_directory(), "models", cls.cache_name)
        fname = cls.url.split("/")[-1]
        if not download and not os.path.exists(os.path.join(folder, fname)):
            raise RuntimeError(f"The checkpoint is not in {folder}. Set download=True to download it.")

        return pooch.retrieve(url=cls.url, known_hash=f"sha256:{cls.checksum}", fname=fname, path=folder)

    def load_pretrained(self, checkpoint: Union[str, os.PathLike, OrderedDict]) -> None:
        """Load the pretrained weights into the encoder.

        Args:
            checkpoint: The filepath to a checkpoint or a state dict for the encoder.
        """
        raise NotImplementedError(f"The encoder {type(self).__name__} does not have pretrained weights.")


def load_cryosiam_encoder_state(checkpoint: Union[str, os.PathLike]) -> OrderedDict:
    """Load the encoder weights from a CryoSiam checkpoint.

    Args:
        checkpoint: The filepath to the CryoSiam checkpoint.

    Returns:
        The state dict for the MONAI ResNet of `CryoSiamEncoder`.
    """
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)["state_dict"]
    prefix = "_model.encoder."
    # The 'fc' layer belongs to the global projection head of the pretraining.
    return OrderedDict(
        (k[len(prefix):], v) for k, v in state.items() if k.startswith(prefix) and not k.startswith(prefix + "fc.")
    )


@register_encoder("cryosiam")
class CryoSiamEncoder(CryoZooEncoder):
    """The 3D ResNet encoder of CryoSiam, which uses the ResNet from MONAI.

    It has a 7x7x7 stem without stride and four stages with one basic block each.
    The first three stages give the skip connections and the last stage gives the bottleneck.

    Args:
        in_channels: The number of input channels. The pretrained weights expect one channel.
        min_stride: The stride of the finest skip connection. Choose 1, 2 or 4.
        use_skip_connection: Whether to return the skip connections.
    """
    url = CRYOSIAM_URL
    checksum = CRYOSIAM_CHECKSUM
    cache_name = "cryosiam"

    def __init__(self, in_channels: int = 1, min_stride: int = 1, use_skip_connection: bool = True):
        super().__init__(in_channels=in_channels, min_stride=min_stride, use_skip_connection=use_skip_connection)
        if ResNet is None:
            raise RuntimeError("The CryoSiam encoder needs MONAI. Install it from conda-forge or with pip.")

        features = [64, 128, 256, 512]
        self.set_levels(features)

        # We pin all the settings that the CryoSiam checkpoint depends on, in case the MONAI defaults change.
        self.resnet = ResNet(
            block="basic", layers=[1, 1, 1, 1], block_inplanes=features, spatial_dims=3,
            n_input_channels=in_channels, conv1_t_size=7, conv1_t_stride=1, no_max_pool=True, shortcut_type="B",
            feed_forward=False, bias_downsample=True, act=("relu", {"inplace": False}), norm="batch",
        )

    def load_pretrained(self, checkpoint: Union[str, os.PathLike, OrderedDict]) -> None:
        state = checkpoint if isinstance(checkpoint, OrderedDict) else load_cryosiam_encoder_state(checkpoint)
        self.resnet.load_state_dict(state)

    def forward(self, x):
        """Apply the encoder to the input data.

        Args:
            x: The input tensor with the shape (B, C, Z, Y, X).

        Returns:
            The bottleneck, and the list of skip connections from fine to coarse if `return_outputs` is True.
            The list contains None for each skip connection if `use_skip_connection` is False.
        """
        net = self.resnet
        x = net.act(net.bn1(net.conv1(x)))
        encoder_out = []
        for layer in (net.layer1, net.layer2, net.layer3):
            x = layer(x)
            encoder_out.append(x)
        x = net.layer4(x)

        if not self.return_outputs:
            return x
        return x, encoder_out[-len(self):] if self.use_skip_connection else [None] * len(self)


def load_cryodino_encoder_state(checkpoint: Union[str, os.PathLike]) -> OrderedDict:
    """Load the encoder weights from a CryoDINO checkpoint.

    Args:
        checkpoint: The filepath to the CryoDINO checkpoint.

    Returns:
        The state dict for the `CryoDinoViT` of `CryoDinoEncoder`.
    """
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)["teacher"]
    prefix = "backbone."
    # Remove the chunk index from 'blocks.<chunk>.<block>.'. The block index is global.
    return OrderedDict(
        (re.sub(r"^blocks\.\d+\.(\d+)\.", r"blocks.\1.", k[len(prefix):]), v) for k, v in state.items()
        if k.startswith(prefix) and k != prefix + "mask_token"
    )


class CryoDinoViT(nn.Module):
    """The 3D vision transformer of CryoDINO, which uses the transformer blocks from timm.

    CryoDINO trains on volumes with the axis order (X, Y, Z), and it learns the positional embeddings for this order.
    The model takes and returns tensors with the axis order (Z, Y, X) and changes the order internally.

    Args:
        in_channels: The number of input channels.
        embed_dim: The embedding dimension.
        depth: The number of transformer blocks.
        num_heads: The number of attention heads.
        patch_size: The size of the cubic patches.
        grid_size: The number of patches along each axis for which the model stores positional embeddings.
            The model interpolates the positional embeddings for other input shapes.
    """
    def __init__(
        self, in_channels: int = 1, embed_dim: int = 1024, depth: int = 24, num_heads: int = 16,
        patch_size: int = 16, grid_size: int = 8,
    ):
        super().__init__()
        if Block is None:
            raise RuntimeError("The CryoDINO encoder needs timm. Install it from conda-forge or with pip.")

        self.grid_size = grid_size
        self.out_blocks = [depth * (i + 1) // 4 - 1 for i in range(4)]

        norm_layer = partial(nn.LayerNorm, eps=1e-6)
        self.patch_embed = nn.Sequential(
            OrderedDict(proj=nn.Conv3d(in_channels, embed_dim, kernel_size=patch_size, stride=patch_size))
        )
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, grid_size ** 3 + 1, embed_dim))
        self.blocks = nn.ModuleList([
            Block(embed_dim, num_heads, qkv_bias=True, init_values=1e-5, norm_layer=norm_layer) for _ in range(depth)
        ])
        self.norm = norm_layer(embed_dim)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.normal_(self.cls_token, std=1e-6)

    def _get_pos_embed(self, grid_shape):
        if tuple(grid_shape) == (self.grid_size,) * 3:
            return self.pos_embed
        cls_pos, patch_pos = self.pos_embed[:, :1], self.pos_embed[:, 1:]
        patch_pos = patch_pos.transpose(1, 2).unflatten(2, (self.grid_size,) * 3)
        # The pretraining also adds 0.1, which avoids rounding errors in the output shape.
        scale_factor = [(size + 0.1) / self.grid_size for size in grid_shape]
        patch_pos = F.interpolate(patch_pos, scale_factor=scale_factor, mode="trilinear")
        return torch.cat([cls_pos, patch_pos.flatten(2).transpose(1, 2)], dim=1)

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        """Apply the vision transformer to the input data.

        Args:
            x: The input tensor with the shape (B, C, Z, Y, X).

        Returns:
            The normalized outputs of four blocks, from shallow to deep, at the resolution of the patches.
        """
        x = self.patch_embed(x.transpose(2, 4))
        grid_shape = x.shape[2:]
        x = x.flatten(2).transpose(1, 2)
        x = torch.cat([self.cls_token.expand(len(x), -1, -1), x], dim=1) + self._get_pos_embed(grid_shape)

        outputs = []
        for i, block in enumerate(self.blocks):
            x = block(x)
            if i in self.out_blocks:
                features = self.norm(x)[:, 1:].transpose(1, 2).unflatten(2, grid_shape)
                outputs.append(features.transpose(2, 4).contiguous())
        return outputs


@register_encoder("cryodino")
class CryoDinoEncoder(CryoZooEncoder):
    """The 3D ViT-L encoder of CryoDINO with a feature pyramid for the skip connections.

    The vision transformer (`vit`) has a stride of 16 and gives the bottleneck. The skip connections follow UNETR.
    Trainable blocks upsample the outputs of the transformer blocks 6, 12 and 18 to strides 2, 4 and 8.
    A convolutional block computes the skip connection at stride 1 from the input.

    The pretrained weights are only for `vit`. The blocks for the skip connections start with random weights.
    The authors of CryoDINO freeze the vision transformer for the downstream tasks.
    To do this, call `model.encoder.vit.requires_grad_(False)`.

    The pretrained weights expect volumes without contrast inversion. Clip the intensities of each patch to the
    percentiles 0.5 and 99.5. Then scale them to [-1, 1].

    Args:
        in_channels: The number of input channels. The pretrained weights expect one channel.
        min_stride: The stride of the finest skip connection. Choose 1, 2, 4 or 8.
        use_skip_connection: Whether to return the skip connections.
    """
    url = CRYODINO_URL
    checksum = CRYODINO_CHECKSUM
    cache_name = "cryodino"
    vit_kwargs = {"embed_dim": 1024, "depth": 24, "num_heads": 16}
    skip_features = {1: 32, 2: 64, 4: 128, 8: 256}

    def __init__(self, in_channels: int = 1, min_stride: int = 1, use_skip_connection: bool = True):
        super().__init__(in_channels=in_channels, min_stride=min_stride, use_skip_connection=use_skip_connection)
        embed_dim = self.vit_kwargs["embed_dim"]
        self.set_levels([*self.skip_features.values(), embed_dim])

        self.vit = CryoDinoViT(in_channels=in_channels, **self.vit_kwargs)
        self.skips = nn.ModuleList()
        for stride, width in self.skip_features.items():
            if stride < min_stride or not use_skip_connection:
                continue
            if stride == 1:
                self.skips.append(ConvBlock3d(in_channels, width))
                continue
            layers = []
            for i in range(int(math.log2(16 // stride))):
                layers.append(nn.ConvTranspose3d(embed_dim if i == 0 else width, width, kernel_size=2, stride=2))
                layers.append(ConvBlock3d(width, width))
            self.skips.append(nn.Sequential(*layers))

    def load_pretrained(self, checkpoint: Union[str, os.PathLike, OrderedDict]) -> None:
        state = checkpoint if isinstance(checkpoint, OrderedDict) else load_cryodino_encoder_state(checkpoint)
        self.vit.load_state_dict(state)

    def forward(self, x):
        """Apply the encoder to the input data.

        Args:
            x: The input tensor with the shape (B, C, Z, Y, X).

        Returns:
            The bottleneck, and the list of skip connections from fine to coarse if `return_outputs` is True.
            The list contains None for each skip connection if `use_skip_connection` is False.
        """
        *features, bottleneck = self.vit(x)
        if not self.return_outputs:
            return bottleneck
        if not self.use_skip_connection:
            return bottleneck, [None] * len(self)
        inputs = [x, *features][-len(self.skips):]
        return bottleneck, [skip(inp) for skip, inp in zip(self.skips, inputs)]


class OutputHead(nn.Module):
    """@private
    """
    def __init__(self, in_channels, out_channels, scale_factor):
        super().__init__()
        self.out_channels = out_channels
        self.upsampler = Upsampler3d(scale_factor, in_channels, in_channels)
        self.conv = nn.Conv3d(in_channels, out_channels, 1)

    def forward(self, x):
        return self.conv(self.upsampler(x))


def _check_encoder_shape(x, encoder):
    spatial_shape, factor = tuple(x.shape[2:]), encoder.strides[-1]
    if any(sh % fac != 0 for sh, fac in zip(spatial_shape, factor)):
        raise ValueError(f"The input shape {spatial_shape} must be divisible by {factor}.")


class CryoZooUNet(UNetBase):
    """A 3D U-Net with a pretrained encoder and a convolutional decoder from torch-em.

    Each spatial input dimension must be divisible by the total downsampling factor of the encoder.
    For the CryoSiam encoder, this factor is 8. For the CryoDINO encoder, it is 16.
    The pretrained CryoSiam weights expect tomograms with inverted contrast and intensities scaled to [0, 1].
    The pretrained CryoDINO weights expect tomograms without contrast inversion and intensities scaled to [-1, 1].

    `init_kwargs` does not contain `encoder_checkpoint`. When torch-em restores a trained model,
    it loads all the weights from the saved training state. Thus it does not load the pretrained weights again.

    Args:
        out_channels: The number of output channels.
        encoder: The name of the encoder. See `ENCODERS` for the supported names.
        in_channels: The number of input channels. The pretrained weights expect one channel.
        encoder_checkpoint: The filepath to a checkpoint or a state dict for the encoder.
            The model loads the encoder weights from it. Use `get_cryozoounet` to get the pretrained weights.
            If you do not pass it, the encoder starts with random weights.
        final_activation: The activation applied after the output convolution.
        postprocessing: A postprocessing function to apply after the U-Net output.
        check_shape: Whether to check the input shape to the U-Net forward call.
        use_skip_connection: Whether the decoder uses the skip connections of the encoder.
            If False, the decoder only gets the bottleneck.
        conv_block_kwargs: The keyword arguments for the convolutional blocks of the decoder.
    """
    def __init__(
        self,
        out_channels: int,
        encoder: str = "cryosiam",
        in_channels: int = 1,
        encoder_checkpoint: Optional[Union[str, os.PathLike, OrderedDict]] = None,
        final_activation: Optional[Union[nn.Module, str]] = None,
        postprocessing: Optional[Union[nn.Module, str]] = None,
        check_shape: bool = True,
        use_skip_connection: bool = True,
        **conv_block_kwargs,
    ):
        encoder_model = get_encoder_class(encoder)(in_channels=in_channels, use_skip_connection=use_skip_connection)

        features_decoder = encoder_model.features[::-1]
        decoder = Decoder(
            features=features_decoder,
            scale_factors=encoder_model.scale_factors[::-1],
            conv_block_impl=ConvBlock3d,
            sampler_impl=Upsampler3d,
            skip_channels=features_decoder[1:] if use_skip_connection else [0] * len(encoder_model),
            **conv_block_kwargs,
        )

        if np.all(np.array(encoder_model.stem_scale_factor) == 1):
            out_conv = nn.Conv3d(features_decoder[-1], out_channels, 1)
        else:
            out_conv = OutputHead(features_decoder[-1], out_channels, encoder_model.stem_scale_factor)

        super().__init__(
            encoder=encoder_model,
            base=nn.Identity(),
            decoder=decoder,
            out_conv=out_conv,
            final_activation=final_activation,
            postprocessing=postprocessing,
            check_shape=check_shape,
        )
        self.init_kwargs = {
            "out_channels": out_channels, "encoder": encoder, "in_channels": in_channels,
            "final_activation": final_activation, "postprocessing": postprocessing, "check_shape": check_shape,
            "use_skip_connection": use_skip_connection, **conv_block_kwargs,
        }

        if encoder_checkpoint is not None:
            self.encoder.load_pretrained(encoder_checkpoint)

    def _check_shape(self, x):
        _check_encoder_shape(x, self.encoder)


class CryoZooUNETR(HybridUNETR):
    """A 3D UNETR with a pretrained CryoZoo encoder and a hybrid 2D/3D decoder from `torch_em.model.hybrid_unetr`.

    In contrast to `HybridUNETR`, the encoder processes the volume in 3D and not slice by slice.
    The hybrid decoders expect the features of each slice at stride 4, 8 and 16. To get them, the model interpolates
    the encoder features along z to the number of input slices. The image stem of the decoder adds the details of
    each slice. The CryoSiam encoder has a stride of 8, so the model also interpolates its bottleneck to stride 16.

    The model does not resize or normalize the input. Each spatial input dimension must be divisible by the total
    downsampling factor of the encoder. This factor is 16 for CryoDINO and 8 for CryoSiam.
    See `CryoZooUNet` for the intensities that the pretrained weights expect, and for `init_kwargs`.

    Deep supervision needs the decoder 'cagd_3d' with `decoder_kwargs={"deep_supervision": True}`.
    Train such a model with `torch_em.trainer.hybrid_unetr_trainer.HybridUNETRDeepSupervisionTrainer`.

    Args:
        out_channels: The number of output channels.
        encoder: The name of the encoder. See `ENCODERS` for the supported names.
        decoder: The name of the decoder: 'hiera_u', 'c3f2' or 'cagd_3d'.
        decoder_kwargs: The keyword arguments for the decoder.
        encoder_checkpoint: The filepath to a checkpoint or a state dict for the encoder.
            The model loads the encoder weights from it. Use `get_cryozoounetr` to get the pretrained weights.
            If you do not pass it, the encoder starts with random weights.
        final_activation: The activation applied to the output.
        use_skip_connection: Whether the decoder uses the skip connections of the encoder.
            If False, the model interpolates the bottleneck to stride 4, 8 and 16.
            The image stem is part of the decoder, so the decoder uses the input image in both cases.
    """
    def __init__(
        self,
        out_channels: int,
        encoder: str = "cryodino",
        decoder: str = "hiera_u",
        decoder_kwargs: Optional[dict] = None,
        encoder_checkpoint: Optional[Union[str, os.PathLike, OrderedDict]] = None,
        final_activation: Optional[Union[nn.Module, str]] = None,
        use_skip_connection: bool = True,
    ):
        encoder_model = get_encoder_class(encoder)(in_channels=1, min_stride=4, use_skip_connection=use_skip_connection)
        strides = [stride[-1] for stride in encoder_model.strides]
        if strides not in ([4, 8], [4, 8, 16]):
            raise ValueError(
                f"The encoder '{encoder}' has the strides {strides}. Use an encoder with the strides 4, 8 and 16."
            )
        skip_channels = encoder_model.features[:-1] if use_skip_connection else []
        in_channels = skip_channels + [encoder_model.out_channels] * (3 - len(skip_channels))

        super().__init__(
            backbone="cryozoo", encoder=encoder_model, decoder=decoder,
            decoder_kwargs={"in_channels": in_channels, **(decoder_kwargs or {})},
            out_channels=out_channels, final_activation=final_activation, resize_input=False,
        )
        self.init_kwargs = {
            "out_channels": out_channels, "encoder": encoder, "decoder": decoder,
            "decoder_kwargs": self.init_kwargs["decoder_kwargs"], "final_activation": final_activation,
            "use_skip_connection": use_skip_connection,
        }
        self.use_skip_connection = use_skip_connection

        if encoder_checkpoint is not None:
            self.encoder.load_pretrained(encoder_checkpoint)

    def encode(self, x: torch.Tensor):
        """Run the 3D encoder and compute the features of each slice.

        Args:
            x: The input tensor with the shape (B, 1, Z, Y, X).

        Returns:
            The features to pass to `decode`, see `HybridUNETR.encode`.
            The spatial shape (Z, Y, X) of the input.
        """
        if x.ndim != 5 or x.shape[1] != 1:
            raise ValueError(f"The input shape {tuple(x.shape)} is not supported. Pass a tensor (B, 1, Z, Y, X).")
        _check_encoder_shape(x, self.encoder)

        n_z, height, width = x.shape[2:]
        bottleneck, skips = self.encoder(x)
        levels = skips if self.use_skip_connection else []
        levels = levels + [bottleneck] * (3 - len(levels))
        levels = [
            fold_z(F.interpolate(level, size=(n_z, height // stride, width // stride), mode="trilinear"))
            for level, stride in zip(levels, (4, 8, 16))
        ]
        # The image stem of the decoders expects three channels.
        image = fold_z(x).expand(-1, 3, -1, -1)
        return {"features": levels, "image": image, "n_z": n_z}, tuple(x.shape[2:])


def get_cryozoounet(
    out_channels: int,
    encoder: str = "cryosiam",
    pretrained: bool = True,
    checkpoint_path: Optional[Union[str, os.PathLike]] = None,
    **kwargs,
) -> CryoZooUNet:
    """Get a CryoZooUNet with a pretrained encoder.

    Args:
        out_channels: The number of output channels.
        encoder: The name of the encoder. See `ENCODERS` for the supported names.
        pretrained: Whether to initialize the encoder with its pretrained weights.
        checkpoint_path: The filepath to a checkpoint on disk.
            If you do not pass it, the function downloads the pretrained weights to the torch-em cache directory
            when you use them the first time.
        kwargs: Additional keyword arguments for `CryoZooUNet`.

    Returns:
        The CryoZooUNet.
    """
    encoder_checkpoint = get_encoder_class(encoder).get_checkpoint(checkpoint_path) if pretrained else None
    return CryoZooUNet(out_channels=out_channels, encoder=encoder, encoder_checkpoint=encoder_checkpoint, **kwargs)


def get_cryozoounetr(
    out_channels: int,
    encoder: str = "cryodino",
    decoder: str = "hiera_u",
    pretrained: bool = True,
    checkpoint_path: Optional[Union[str, os.PathLike]] = None,
    **kwargs,
) -> CryoZooUNETR:
    """Get a CryoZooUNETR with a pretrained encoder.

    Args:
        out_channels: The number of output channels.
        encoder: The name of the encoder. See `ENCODERS` for the supported names.
        decoder: The name of the decoder: 'hiera_u', 'c3f2' or 'cagd_3d'.
        pretrained: Whether to initialize the encoder with its pretrained weights.
        checkpoint_path: The filepath to a checkpoint on disk.
            If you do not pass it, the function downloads the pretrained weights to the torch-em cache directory
            when you use them the first time.
        kwargs: Additional keyword arguments for `CryoZooUNETR`.

    Returns:
        The CryoZooUNETR.
    """
    encoder_checkpoint = get_encoder_class(encoder).get_checkpoint(checkpoint_path) if pretrained else None
    return CryoZooUNETR(
        out_channels=out_channels, encoder=encoder, decoder=decoder, encoder_checkpoint=encoder_checkpoint, **kwargs
    )
