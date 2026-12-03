"""Run: python -m unittest tests.test_driving_dataset -v"""
import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from mytorch import DrivingLogDataset, Dataloader, preprocess_driving_image, split_driving_log


class DrivingDatasetTests(unittest.TestCase):
    def setUp(self):
        # Explicit workspace directory also works in restricted Windows sessions.
        root = Path(__file__).absolute().parents[1] / "tmp"
        root.mkdir(exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(dir=str(root))
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        (self.root / "IMG").mkdir()
        self.rgb = np.zeros((160, 320, 3), dtype=np.uint8)
        self.rgb[:, :160] = [240, 80, 20]
        self.rgb[:, 160:] = [10, 170, 230]
        for camera in ("center", "left", "right"):
            cv2.imwrite(str(self.root / "IMG" / (camera + ".png")),
                        cv2.cvtColor(self.rgb, cv2.COLOR_RGB2BGR))
        self.write_csv()

    def write_csv(self, steering="0.3", path=" IMG/center.png"):
        with (self.root / "driving_log.csv").open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["center", "left", "right", "steering", "speeding"])
            for _ in range(30):
                writer.writerow([path, " IMG/left.png", " IMG/right.png", steering, "10"])

    def test_preprocess_matches_reference_and_contract(self):
        dataset = DrivingLogDataset(self.root, mode="val")
        image, target = dataset[0]
        expected = cv2.cvtColor(cv2.resize(self.rgb[60:-25], (200, 66),
                                          interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2YUV)
        expected = (expected.astype(np.float32) / 127.5 - 1).transpose(2, 0, 1)
        np.testing.assert_array_equal(image.data, expected)
        self.assertEqual(image.data.dtype, np.float32)
        self.assertTrue(image.data.flags.c_contiguous)
        self.assertEqual(target.data.shape, (1,))
        self.assertAlmostEqual(float(target.data[0]), 0.3)
        self.assertFalse(image.requires_grad or target.requires_grad)
        self.assertEqual(image.device(), "cpu")
        np.testing.assert_array_equal(dataset[0][0].data, image.data)

    def test_batch_and_temporal_split(self):
        train, val = split_driving_log(self.root, gap=2)
        self.assertEqual((len(train), len(val)), (22, 6))
        self.assertEqual(train.indices[-1], 21)
        self.assertEqual(val.indices[0], 24)
        self.assertFalse(set(train.indices) & set(val.indices))
        x, y = next(iter(Dataloader(val, batch_size=4, shuffle=False)))
        self.assertEqual(x.data.shape, (4, 3, 66, 200))
        self.assertEqual(y.data.shape, (4, 1))
        self.assertEqual(y.data.dtype, np.float32)

    def test_seed_epoch_and_disabled_augmentation(self):
        a = DrivingLogDataset(self.root, augment_probability=1, seed=12)
        b = DrivingLogDataset(self.root, augment_probability=1, seed=12)
        first = a[0]
        same = b[0]
        np.testing.assert_array_equal(first[0].data, same[0].data)
        np.testing.assert_array_equal(first[1].data, same[1].data)
        a.set_epoch(1)
        self.assertFalse(np.array_equal(first[0].data, a[0][0].data))
        a.set_epoch(0)
        np.testing.assert_array_equal(first[0].data, a[0][0].data)
        train = DrivingLogDataset(self.root, augment=False)
        val = DrivingLogDataset(self.root, mode="val", augment_probability=1)
        np.testing.assert_array_equal(train[0][0].data, val[0][0].data)

    def test_camera_flip_translation_label_corrections(self):
        class FixedRNG:
            def __init__(self, camera, flip):
                self.camera, self.flip = camera, flip
                self.values = iter([10.0, 0.0, 1.0])
            def integers(self, n): return self.camera
            def random(self): return 0.0 if self.flip else 1.0
            def uniform(self, a, b): return next(self.values)

        dataset = DrivingLogDataset(self.root)
        for camera, correction in enumerate([0.2, -0.2, 0]):
            for flip in (False, True):
                dataset.rng = FixedRNG(camera, flip)
                with patch.object(dataset, "_read_rgb", wraps=dataset._read_rgb) as read:
                    _, angle = dataset._augment(dataset.records[0])
                self.assertEqual(read.call_args[0][0].stem, ("left", "right", "center")[camera])
                expected = (0.3 + correction) * (-1 if flip else 1) + 0.02
                self.assertAlmostEqual(angle, expected)

    def test_recording_machine_path_relocation(self):
        self.write_csv(path=r" C:\old\recording\IMG\center.png ")
        dataset = DrivingLogDataset(self.root, mode="val")
        self.assertEqual(dataset.records[0]["center"], self.root / "IMG" / "center.png")
        self.assertEqual(dataset[0][0].data.shape, (3, 66, 200))

    def test_invalid_csv_and_missing_image_fail_early(self):
        for value in ("nan", "inf", "not-a-number"):
            self.write_csv(steering=value)
            with self.assertRaisesRegex(ValueError, "CSV line 2"):
                DrivingLogDataset(self.root)
        self.write_csv(path="IMG/missing.png")
        with self.assertRaisesRegex(FileNotFoundError, "center"):
            DrivingLogDataset(self.root)
        (self.root / "driving_log.csv").write_text("image,angle\nfoo,0\n")
        with self.assertRaisesRegex(ValueError, "requires"):
            DrivingLogDataset(self.root)

    def test_invalid_selection_and_preprocess(self):
        for indices in ([], [0, 0]):
            with self.assertRaises(ValueError):
                DrivingLogDataset(self.root, indices=indices)
        with self.assertRaises(IndexError):
            DrivingLogDataset(self.root, indices=[30])
        with self.assertRaises(ValueError):
            split_driving_log(self.root, gap=25)
        with self.assertRaises(ValueError):
            preprocess_driving_image(self.rgb.astype(np.float32))
        with self.assertRaises(ValueError):
            preprocess_driving_image(self.rgb[:80])


if __name__ == "__main__":
    unittest.main()
