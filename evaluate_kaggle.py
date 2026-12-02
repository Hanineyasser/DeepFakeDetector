import argparse
import os
from pathlib import Path

import kagglehub
import torch
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
)
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from convnext_model import load_convnext_checkpoint
from image_preprocessing import crop_largest_face

REAL_NAMES = {"real", "real_faces", "real faces"}
FAKE_NAMES = {"fake", "ai", "ai_generated", "ai-generated", "ai faces", "synthetic"}
IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".webp")


def collect_labeled_images(root_dir: Path):
    samples = []
    for dirpath, _, filenames in os.walk(root_dir):
        parts = [p.lower() for p in Path(dirpath).relative_to(root_dir).parts]
        label = None
        if any(p in REAL_NAMES or "real" in p for p in parts):
            label = 0
        elif any(p in FAKE_NAMES or any(k in p for k in ("fake", "ai", "synthetic")) for p in parts):
            label = 1
        if label is None:
            continue
        for fname in filenames:
            if fname.lower().endswith(IMAGE_EXTS):
                samples.append((os.path.join(dirpath, fname), label))
    return samples


class FolderEvalDataset(Dataset):
    def __init__(self, samples, transform):
        self.samples = samples
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img = Image.open(path).convert("RGB")
        img = crop_largest_face(img)
        return self.transform(img), label


def evaluate(dataset_slug: str, checkpoint_path: str, batch_size: int, max_images: int | None):
    ds_root = Path(kagglehub.dataset_download(dataset_slug))
    print(f"Dataset downloaded to: {ds_root}")
    for item in sorted(ds_root.iterdir()):
        print(" -", item.name)

    samples = collect_labeled_images(ds_root)
    if not samples:
        raise RuntimeError(f"Could not find labeled real/fake image folders under {ds_root}")

    if max_images:
        real_samples = [s for s in samples if s[1] == 0][: max_images // 2]
        fake_samples = [s for s in samples if s[1] == 1][: max_images - len(real_samples)]
        samples = real_samples + fake_samples

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    dataset = FolderEvalDataset(samples, transform)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_convnext_checkpoint(checkpoint_path).to(device)
    model.eval()

    targets, preds = [], []
    with torch.inference_mode():
        for images, labels in loader:
            logits = model(images.to(device))
            batch_preds = torch.argmax(logits, dim=1).cpu().tolist()
            preds.extend(batch_preds)
            targets.extend(labels.tolist())

    print(f"\nEvaluated {len(targets)} images on {device}:")
    print(f"Accuracy:          {accuracy_score(targets, preds):.4f}")
    print(f"Balanced Accuracy: {balanced_accuracy_score(targets, preds):.4f}")
    print("\nClassification Report:")
    print(classification_report(targets, preds, target_names=["Real", "Fake"], zero_division=0))
    print("Confusion Matrix (rows=true [Real, Fake], cols=pred [Real, Fake]):")
    print(confusion_matrix(targets, preds, labels=[0, 1]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="kaustubhdhote/human-faces-dataset")
    parser.add_argument("--checkpoint", default="models/convnext_best_3datasets.ckpt")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-images", type=int, default=None)
    args = parser.parse_args()
    evaluate(args.dataset, args.checkpoint, args.batch_size, args.max_images)
