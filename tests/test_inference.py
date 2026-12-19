import unittest

import torch
from PIL import Image

from app.main import confusion_matrix, models
from app.models import MODEL_SPECS, predict_image, preprocess_image


class InferenceTests(unittest.TestCase):
    def test_preprocessing_resizes_and_normalizes_rgb_input(self) -> None:
        tensor = preprocess_image(Image.new("RGB", (80, 48), "white")).cpu()

        self.assertEqual(tuple(tensor.shape), (1, 3, 32, 32))
        self.assertTrue(torch.allclose(tensor, torch.ones_like(tensor)))

    def test_all_workspace_checkpoints_return_ten_class_probabilities(self) -> None:
        results = predict_image(Image.new("RGB", (32, 32), "white"), MODEL_SPECS)

        self.assertEqual([result["id"] for result in results], [spec["id"] for spec in MODEL_SPECS])
        for result in results:
            self.assertIn(result["prediction"], range(10))
            self.assertEqual(len(result["probabilities"]), 10)
            self.assertAlmostEqual(sum(result["probabilities"]), 1.0, places=5)
            self.assertGreaterEqual(result["inference_ms"], 0)

    def test_reported_metric_units_are_preserved(self) -> None:
        metadata = {model["id"]: model for model in models()["models"]}

        self.assertAlmostEqual(metadata["densenet56"]["metrics"]["overall_accuracy"], 0.9722)
        self.assertAlmostEqual(metadata["densenet56"]["metrics"]["training_time_sec"], 1279.29)
        self.assertAlmostEqual(metadata["densenet56"]["metrics"]["inference_time_ms"], 9.502)
        self.assertAlmostEqual(metadata["mobilenetv2"]["metrics"]["params_million"], 2.236682)
        self.assertAlmostEqual(metadata["mobilenetv2"]["metrics"]["precision_macro"], 0.9698852394102581)
        self.assertEqual(len(metadata["densenet56"]["per_class_metrics"]), 10)
        self.assertEqual(len(metadata["mobilenetv2"]["per_class_metrics"]), 10)
        self.assertEqual(metadata["resnet18"]["per_class_metrics"], [])

    def test_resnet_confusion_matrices_are_available_by_domain(self) -> None:
        metadata = {model["id"]: model for model in models()["models"]}
        resnet_matrices = metadata["resnet18"]["confusion_matrices"]

        self.assertEqual(set(resnet_matrices), {"all", "nmnist", "svhn"})
        self.assertEqual(confusion_matrix("resnet18", "nmnist").path.name, "resnet18_nmnist_confusion_matrix.png")
        self.assertEqual(confusion_matrix("resnet18", "svhn").path.name, "resnet18_svhn_confusion_matrix.png")


if __name__ == "__main__":
    unittest.main()
