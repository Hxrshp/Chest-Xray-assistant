import json
import os
import sys
import time
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms
from pytorch_grad_cam import GradCAMPlusPlus
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget


class ChestXrayModel:
    def __init__(self, weights_path="weights/best_model.pth", config_path="weights/thresholds.json"):
        if not os.path.exists(weights_path):
            raise FileNotFoundError(f"Model weights not found at {weights_path}")
        if not os.path.exists(config_path):
            raise FileNotFoundError(f"Thresholds config not found at {config_path}")

        with open(config_path, "r", encoding="utf-8") as f:
            cfg = json.load(f)

        self.labels = cfg["labels"]
        self.temperature = float(cfg.get("temperature", 1.0))
        self.thresholds = {k: float(v) for k, v in cfg["thresholds"].items()}
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.model = models.densenet121(weights=None)
        self.model.classifier = nn.Linear(self.model.classifier.in_features, len(self.labels))
        state_dict = torch.load(weights_path, map_location=self.device, weights_only=True)
        self.model.load_state_dict(state_dict)
        self.model.to(self.device)
        self.model.eval()

        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])

    def _to_pil_rgb(self, image):
        if isinstance(image, Image.Image):
            return image.convert("RGB")
        return Image.open(image).convert("RGB")

    @torch.no_grad()
    def predict(self, image):
        pil_img = self._to_pil_rgb(image)
        tensor = self.transform(pil_img).unsqueeze(0).to(self.device)
        logits = self.model(tensor).squeeze(0)
        probs = torch.sigmoid(logits / self.temperature).cpu().numpy()

        probabilities = {}
        detected = []
        low_confidence = []

        for label, prob in zip(self.labels, probs):
            pct = round(float(prob) * 100.0, 2)
            probabilities[label] = pct
            if float(prob) >= self.thresholds.get(label, 0.5):
                detected.append(label)
            if 40.0 <= pct <= 60.0:
                low_confidence.append(label)

        sorted_items = sorted(probabilities.items(), key=lambda x: x[1], reverse=True)
        top_pathology, top_probability = sorted_items[0]

        return {
            "probabilities": probabilities,
            "detected": detected,
            "low_confidence": low_confidence,
            "top_pathology": top_pathology,
            "top_probability": top_probability,
        }

    def generate_heatmap(self, image, target_pathology=None):
        pil_img = self._to_pil_rgb(image)
        input_tensor = self.transform(pil_img).unsqueeze(0).to(self.device)

        if target_pathology is None or target_pathology not in self.labels:
            pred = self.predict(pil_img)
            target_pathology = pred["top_pathology"]

        class_idx = self.labels.index(target_pathology)
        target_layers = [self.model.features.denseblock4]

        with GradCAMPlusPlus(model=self.model, target_layers=target_layers) as cam:
            grayscale_cam = cam(
                input_tensor=input_tensor,
                targets=[ClassifierOutputTarget(class_idx)],
            )[0]

        rgb_224 = np.array(pil_img.resize((224, 224)), dtype=np.float32) / 255.0
        overlay = show_cam_on_image(rgb_224, grayscale_cam, use_rgb=True)
        overlay_img = Image.fromarray(overlay).resize(pil_img.size, Image.Resampling.BILINEAR)
        return overlay_img, target_pathology

    def analyze(self, image, target_pathology=None):
        t0 = time.time()
        pil_img = self._to_pil_rgb(image)
        prediction = self.predict(pil_img)
        chosen = target_pathology or prediction["top_pathology"]
        heatmap_img, used_pathology = self.generate_heatmap(pil_img, chosen)
        elapsed = round(time.time() - t0, 2)

        return {
            **prediction,
            "heatmap_pathology": used_pathology,
            "heatmap_image": heatmap_img,
            "elapsed_seconds": elapsed,
        }


if __name__ == "__main__":
    from validator import validate_xray

    if len(sys.argv) < 2:
        print("Usage: python model.py <path_to_xray_image>")
        sys.exit(1)

    ok, msg, img = validate_xray(sys.argv[1])
    print(f"Validation: {ok} | {msg}")
    if not ok:
        sys.exit(1)

    engine = ChestXrayModel()
    result = engine.analyze(img)
    print(f"\nInference + Grad-CAM++ completed in {result['elapsed_seconds']}s")
    print(f"Top Finding: {result['top_pathology']} ({result['top_probability']}%)")
    print(f"Detected (above class threshold): {result['detected']}")
    print("\nAll 14 Calibrated Probabilities:")
    for name, score in sorted(result["probabilities"].items(), key=lambda x: x[1], reverse=True):
        print(f"  {name:<20} {score:>6.2f}%")

    out_path = "heatmap_test.png"
    result["heatmap_image"].save(out_path)
    print(f"\nSaved heatmap preview to {out_path}")