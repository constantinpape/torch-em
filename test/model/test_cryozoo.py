import unittest
from itertools import product
from unittest.mock import patch

import torch

from torch_em.model import cryozoo
from torch_em.model.cryozoo import ENCODERS, CryoDinoViT, CryoZooUNETR, CryoZooUNet

SMALL_VIT = {"embed_dim": 32, "depth": 4, "num_heads": 2}
DECODER_KWARGS = {
    "hiera_u": {"widths": (48, 32, 16, 8, 8), "stem_widths": (8, 16)},
    "c3f2": {"widths": (64, 32, 16), "head_width": 16, "stem_widths": (8, 16)},
    "cagd_3d": {"widths": (16, 32, 80, 128), "stem_widths": (8, 16)},
}


class TestCryoZoo(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        patcher = patch.object(ENCODERS["cryodino"], "vit_kwargs", SMALL_VIT)
        patcher.start()
        self.addCleanup(patcher.stop)

    def _check_model(self, model, shape):
        x = torch.rand(*shape)
        y = model(x)
        self.assertEqual(tuple(y.shape), (shape[0], 2, *shape[2:]))
        y.mean().backward()
        self.assertEqual([name for name, p in model.named_parameters() if p.grad is None], [])

        rebuilt = type(model)(**model.init_kwargs).eval()
        rebuilt.load_state_dict(model.state_dict())
        with torch.no_grad():
            torch.testing.assert_close(rebuilt(x), model.eval()(x))

    @unittest.skipIf(cryozoo.Block is None, "Needs timm")
    def test_cryodino_unet(self):
        for use_skip_connection in (True, False):
            with self.subTest(use_skip_connection=use_skip_connection):
                model = CryoZooUNet(out_channels=2, encoder="cryodino", use_skip_connection=use_skip_connection)
                self._check_model(model, (2, 1, 16, 32, 48))

    @unittest.skipIf(cryozoo.ResNet is None, "Needs MONAI")
    def test_cryosiam_unet(self):
        for use_skip_connection in (True, False):
            with self.subTest(use_skip_connection=use_skip_connection):
                model = CryoZooUNet(out_channels=2, encoder="cryosiam", use_skip_connection=use_skip_connection)
                self._check_model(model, (2, 1, 8, 16, 24))

    def _check_unetr(self, encoder, shape):
        for decoder, use_skip_connection in product(DECODER_KWARGS, (True, False)):
            with self.subTest(decoder=decoder, use_skip_connection=use_skip_connection):
                model = CryoZooUNETR(
                    out_channels=2, encoder=encoder, decoder=decoder, decoder_kwargs=DECODER_KWARGS[decoder],
                    use_skip_connection=use_skip_connection,
                )
                self._check_model(model, shape)

    @unittest.skipIf(cryozoo.Block is None, "Needs timm")
    def test_cryodino_unetr(self):
        self._check_unetr("cryodino", (2, 1, 16, 64, 32))

    @unittest.skipIf(cryozoo.ResNet is None, "Needs MONAI")
    def test_cryosiam_unetr(self):
        self._check_unetr("cryosiam", (1, 1, 8, 32, 64))

    @unittest.skipIf(cryozoo.Block is None, "Needs timm")
    def test_deep_supervision(self):
        kwargs = {**DECODER_KWARGS["cagd_3d"], "deep_supervision": True}
        model = CryoZooUNETR(out_channels=2, encoder="cryodino", decoder="cagd_3d", decoder_kwargs=kwargs)
        prediction, auxiliary_outputs = model(torch.rand(1, 1, 16, 32, 32))
        self.assertEqual([aux.shape for aux in auxiliary_outputs], [prediction.shape] * 3)

    @unittest.skipIf(cryozoo.Block is None, "Needs timm")
    def test_invalid_shape(self):
        for model in (CryoZooUNet(2, encoder="cryodino"), CryoZooUNETR(2, encoder="cryodino")):
            with self.assertRaises(ValueError):
                model(torch.rand(1, 1, 8, 32, 32))

    @unittest.skipIf(cryozoo.Block is None, "Needs timm")
    def test_vit_axis_order(self):
        # A patch at (z, y, x) must use the positional embedding that the pretraining stores at (x, y, z).
        vit = CryoDinoViT(grid_size=4, **SMALL_VIT)
        self.assertIs(vit._get_pos_embed((4, 4, 4)), vit.pos_embed)
        with torch.no_grad():
            vit.patch_embed.proj.weight.zero_()
            vit.patch_embed.proj.bias.zero_()
            vit.cls_token.zero_()
            vit.pos_embed.zero_()
            vit.pos_embed[0, 1 + 3 * 16 + 2 * 4 + 1] = torch.randn(SMALL_VIT["embed_dim"])  # (X, Y, Z) = (3, 2, 1)
            features = vit(torch.zeros(1, 1, 64, 64, 64))[0][0]
        reference = features[:, 0, 0, 0]
        different = (features - reference[:, None, None, None]).abs().amax(dim=0) > 1e-3
        self.assertEqual(different.nonzero().tolist(), [[1, 2, 3]])


if __name__ == "__main__":
    unittest.main()
