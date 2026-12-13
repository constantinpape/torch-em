import os
import sys
import unittest
from shutil import rmtree

import h5py
import numpy as np
import torch

import torch_em
from torch_em.model import UNet2d


class TestDefaultTrainer(unittest.TestCase):
    data_path = "./data.h5"
    checkpoint_folder = "./checkpoints"
    log_folder = "./logs"
    name = "test"

    def setUp(self):
        shape = (8, 128, 128)
        chunks = (1, 128, 128)
        with h5py.File(self.data_path, "w") as f:
            f.create_dataset("raw", data=np.random.rand(*shape), chunks=chunks)
            f.create_dataset("labels", data=np.random.randint(0, 32, size=shape), chunks=chunks)

    def tearDown(self):
        if os.path.exists(self.data_path):
            os.remove(self.data_path)
        rmtree(self.checkpoint_folder, ignore_errors=True)
        rmtree(self.log_folder, ignore_errors=True)

    def _get_loader(self, with_roi=False, external=False):
        roi = np.s_[:6, :, :] if with_roi else None
        if external:
            ds = torch_em.default_segmentation_dataset(
                raw_paths=self.data_path, raw_key="raw",
                label_paths=self.data_path, label_key="labels",
                patch_shape=(1, 128, 128), ndim=2,
                rois=roi,
            )
            return torch.utils.data.DataLoader(ds, batch_size=1, shuffle=True)
        else:
            return torch_em.default_segmentation_loader(
                raw_paths=self.data_path, raw_key="raw",
                label_paths=self.data_path, label_key="labels",
                batch_size=1, patch_shape=(1, 128, 128), ndim=2,
                rois=roi,
            )

    def _get_kwargs(self, with_roi=False, compile_model=False, external=False):
        loader = self._get_loader(with_roi=with_roi, external=external)
        model = UNet2d(in_channels=1, out_channels=1,
                       depth=2, initial_features=4)
        kwargs = {
            "name": self.name,
            "train_loader": loader,
            "val_loader": loader,
            "model": model,
            "loss": torch_em.loss.DiceLoss(),
            "metric": torch_em.loss.DiceLoss(),
            "optimizer": torch.optim.AdamW(model.parameters(), lr=1e-5),
            "device": torch.device("cpu"),
            "mixed_precision": True,
            "compile_model": compile_model,
        }
        return kwargs

    def test_fit(self):
        from torch_em.trainer import DefaultTrainer

        trainer = DefaultTrainer(**self._get_kwargs())
        trainer.fit(10)
        train_time = trainer.train_time
        self.assertGreater(train_time, 0.0)

        save_folder = os.path.join(self.checkpoint_folder, self.name)
        self.assertTrue(os.path.exists(save_folder))
        best_ckpt = os.path.join(save_folder, "best.pt")
        self.assertTrue(os.path.exists(best_ckpt))
        latest_ckpt = os.path.join(save_folder, "latest.pt")
        self.assertTrue(os.path.exists(latest_ckpt))
        self.assertEqual(trainer.iteration, 10)

        trainer.fit(2)
        self.assertEqual(trainer.iteration, 12)
        self.assertGreater(trainer.train_time, train_time)

        trainer = DefaultTrainer(**self._get_kwargs())
        trainer.fit(8, load_from_checkpoint="latest")
        self.assertEqual(trainer.iteration, 20)

    def test_resume_continues_epoch_count(self):
        from torch_em.trainer import DefaultTrainer

        trainer = DefaultTrainer(**self._get_kwargs())
        trainer.fit(epochs=2, save_every_kth_epoch=1)
        n_iterations = len(trainer.train_loader)
        self.assertEqual(trainer.epoch, 2)

        trainer = DefaultTrainer(**self._get_kwargs())
        trainer.fit(epochs=1, load_from_checkpoint="latest", save_every_kth_epoch=1)
        self.assertEqual(trainer.epoch, 3)

        # The resumed epoch must not overwrite the checkpoint of the last epoch before the resume.
        save_folder = os.path.join(self.checkpoint_folder, self.name)
        for epoch in (1, 2, 3):
            checkpoint = torch.load(os.path.join(save_folder, f"epoch-{epoch}.pt"), weights_only=False)
            self.assertEqual(checkpoint["iteration"], epoch * n_iterations)

    def test_resume_keeps_best_checkpoint(self):
        from torch_em.trainer import DefaultTrainer

        def get_trainer(metrics):
            trainer = DefaultTrainer(**self._get_kwargs())
            # The validation returns the given metrics, one per epoch.
            metrics = list(metrics)
            trainer._validate = trainer._validate_mixed = lambda: metrics.pop(0)
            return trainer

        def load(name):
            return torch.load(os.path.join(self.checkpoint_folder, self.name, f"{name}.pt"), weights_only=False)

        trainer = get_trainer([0.5, 0.2])
        trainer.fit(epochs=2)
        n_iterations = len(trainer.train_loader)
        self.assertEqual(load("best")["iteration"], 2 * n_iterations)

        # The epochs after the resume are worse than the best epoch before it, so the best checkpoint is kept.
        trainer = get_trainer([0.4, 0.3])
        trainer.fit(epochs=2, load_from_checkpoint="latest")
        self.assertEqual(trainer.best_metric, 0.2)
        best, latest = load("best"), load("latest")
        self.assertEqual(best["iteration"], 2 * n_iterations)
        self.assertEqual(best["best_metric"], 0.2)
        self.assertEqual(latest["iteration"], 4 * n_iterations)
        self.assertEqual(latest["best_metric"], 0.2)
        self.assertEqual(latest["best_epoch"], best["epoch"])

        # A better epoch after the resume replaces the best checkpoint.
        trainer = get_trainer([0.1, 0.15])
        trainer.fit(epochs=1, load_from_checkpoint="latest")
        best = load("best")
        self.assertEqual(best["iteration"], 5 * n_iterations)
        self.assertEqual(best["best_metric"], 0.1)

        # The same holds for a further call to fit of the same trainer.
        trainer.fit(epochs=1)
        self.assertEqual(trainer.best_metric, 0.1)
        self.assertEqual(load("best")["iteration"], 5 * n_iterations)
        self.assertEqual(load("latest")["best_metric"], 0.1)

    def test_from_checkpoint(self):
        from torch_em.trainer import DefaultTrainer

        trainer = DefaultTrainer(**self._get_kwargs(with_roi=True))
        trainer.fit(10)
        exp_model = trainer.model
        exp_data_shape = trainer.train_loader.dataset.raw.shape

        trainer2 = DefaultTrainer.from_checkpoint(
            os.path.join(self.checkpoint_folder, self.name),
            name="latest"
        )
        self.assertEqual(trainer.iteration, trainer2.iteration)
        self.assertEqual(trainer.train_time, trainer2.train_time)
        self.assertEqual(trainer2.train_loader.dataset.raw.shape, exp_data_shape)
        self.assertTrue(torch_em.util.model_is_equal(exp_model, trainer2.model))

        # make sure that the optimizer was loaded properly
        lr1 = [pm["lr"] for pm in trainer.optimizer.param_groups][0]
        lr2 = [pm["lr"] for pm in trainer2.optimizer.param_groups][0]
        self.assertEqual(lr1, lr2)

        trainer2.fit(10)
        self.assertEqual(trainer2.iteration, 20)

    def test_ema(self):
        from torch_em.trainer import DefaultTrainer
        from torch_em.util import get_trainer

        kwargs = self._get_kwargs()
        kwargs["ema"] = 0.95
        trainer = DefaultTrainer(**kwargs)
        trainer.fit(10)
        avg_model = trainer.average_model
        self.assertFalse(torch_em.util.model_is_equal(avg_model, trainer.model))

        trainer2 = DefaultTrainer.from_checkpoint(
            os.path.join(self.checkpoint_folder, self.name),
            name="latest"
        )
        self.assertTrue(torch_em.util.model_is_equal(avg_model, trainer2.average_model))

        trainer2.fit(10)
        self.assertEqual(trainer2.iteration, 20)
        self.assertFalse(torch_em.util.model_is_equal(avg_model, trainer2.average_model))

        trainer3 = get_trainer(os.path.join(self.checkpoint_folder, self.name), name="latest")
        self.assertTrue(hasattr(trainer3, "average_model"))

    def test_from_checkpoint_external_dataloader(self):
        from torch_em.trainer import DefaultTrainer

        trainer = DefaultTrainer(**self._get_kwargs(with_roi=True, external=True))
        self.assertFalse(hasattr(trainer.train_loader, "shuffle"))
        self.assertFalse(hasattr(trainer.val_loader, "shuffle"))
        trainer.fit(4)
        exp_model = trainer.model
        exp_data_shape = trainer.train_loader.dataset.raw.shape

        trainer2 = DefaultTrainer.from_checkpoint(
            os.path.join(self.checkpoint_folder, self.name),
            name="latest"
        )
        self.assertEqual(trainer.iteration, trainer2.iteration)
        self.assertEqual(trainer2.train_loader.dataset.raw.shape, exp_data_shape)
        self.assertTrue(torch_em.util.model_is_equal(exp_model, trainer2.model))
        self.assertTrue(hasattr(trainer2.train_loader, "shuffle"))
        self.assertTrue(hasattr(trainer2.val_loader, "shuffle"))
        self.assertTrue(trainer2.train_loader.shuffle)
        self.assertTrue(trainer2.val_loader.shuffle)

    def test_from_checkpoint_mixed_precision_dtype(self):
        from torch_em.trainer import DefaultTrainer

        kwargs = self._get_kwargs()
        kwargs["mixed_precision_dtype"] = "bfloat16"
        trainer = DefaultTrainer(**kwargs)
        self.assertFalse(trainer.scaler.is_enabled())
        trainer.fit(4)

        trainer2 = DefaultTrainer.from_checkpoint(
            os.path.join(self.checkpoint_folder, self.name),
            name="latest"
        )
        self.assertEqual(trainer2.mixed_precision_dtype, "bfloat16")
        self.assertFalse(trainer2.scaler.is_enabled())

        trainer2.fit(4)
        self.assertEqual(trainer2.iteration, 8)

    @unittest.skipIf(sys.version_info.minor > 10, "Not supported for python > 3.10")
    def test_compiled_model(self):
        from torch_em.trainer import DefaultTrainer

        trainer = DefaultTrainer(**self._get_kwargs(compile_model=True))
        trainer.fit(10)
        exp_model = trainer.model
        exp_data_shape = trainer.train_loader.dataset.raw.shape

        trainer2 = DefaultTrainer.from_checkpoint(
            os.path.join(self.checkpoint_folder, self.name),
            name="latest"
        )
        self.assertEqual(trainer.iteration, trainer2.iteration)
        self.assertEqual(trainer2.train_loader.dataset.raw.shape, exp_data_shape)
        self.assertTrue(torch_em.util.model_is_equal(exp_model, trainer2.model))

        trainer2.fit(10)
        self.assertEqual(trainer2.iteration, 20)


if __name__ == "__main__":
    unittest.main()
