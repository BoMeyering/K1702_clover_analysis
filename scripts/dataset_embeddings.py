"""
scripts/dataset_embeddings.py
Generate image embeddings for a dataset with DINOV3
BoMeyering, Oxbow Solutions, 2026
"""

import argparse
import torch
import sys
from pathlib import Path

from transformers import pipeline
from transformers.image_utils import load_image
from rich.progress import track
from torch.utils.data import Dataset, DataLoader

DEFAULT_MODEL = "facebook/dinov3-vitb16-pretrain-lvd1689m"


def handle_response():
    """ Ask the user whether to fall back to the default checkpoint """
    prompt = f"Press 'y' to load default checkpoint '{DEFAULT_MODEL}' or 'n' to cancel (y/n): "
    while True:
        try:
            response = input(prompt).strip().lower()
        except EOFError:
            return False
        if response == "y":
            return True
        if response == "n":
            return False
        print("\nInvalid response")


def load_feature_extractor(model, device):
    """ Load a DINOV3 image feature extraction pipeline """

    return pipeline(
        model=model, 
        task="image-feature-extraction",
        device=device,
        dtype=torch.float16
    )

class ImageDataset(Dataset):
    def __init__(self, image_files):
        self.image_files = image_files

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, idx):
        return load_image(self.image_files[idx])
    
class ImageProcessor:
    def __init__(
        self, 
        image_files: list,
        feature_extractor: pipeline,
        batch_size: int = 4
    ):
        self.image_files = [str(f) for f in image_files]
        self.feature_extractor = feature_extractor
        self.batch_size = batch_size
    
    def process(self):
        # Passing a Dataset (not a list) makes the pipeline return a lazy
        # iterator, so results stream out per batch and tqdm can track them
        dataset = ImageDataset(self.image_files)
        outputs = self.feature_extractor(
            dataset,
            batch_size=self.batch_size,
            num_workers=2,
            return_tensors=True,
            pool=True
        )

        return torch.cat([
            o.float().cpu()
            for o in track(outputs, total=len(dataset), description="Embedding")
        ])

def main():
    """
    Main function to generate image embeddings
    """

    parser = argparse.ArgumentParser(
        description="Generate image embeddings for a dataset with DINOV3",
    )

    parser.add_argument(
        "dataset_path",
        type=str,
        help="Path to the dataset directory containing images"
    )
    parser.add_argument(
        "--dinov3-model",
        "-d",
        type=str,
        help="DINOV3 model to use for generating embeddings",
        default=DEFAULT_MODEL
    )
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if not (dataset_path := Path(args.dataset_path)).is_dir():
        parser.error(f"Dataset path is not a directory: {dataset_path}")

    image_files = [
        f for f in list(dataset_path.glob("**/*")) 
        if str(f).lower().endswith((".png", ".jpg", ".jpeg", ".bmp"))
    ]

    if image_files:
        print(f"Found {len(image_files)} image files")
    else:
        parser.error(f"No image files found in the dataset path {dataset_path}")

    try:
        feature_extractor = load_feature_extractor(args.dinov3_model, device)
    except OSError as e:
        print(f"Error loading model '{args.dinov3_model}': {e}", file=sys.stderr)

        # Only offer the default if it wasn't the one that failed, and only
        # when someone is at the terminal to answer
        if args.dinov3_model == DEFAULT_MODEL or not sys.stdin.isatty():
            sys.exit(1)
        if not handle_response():
            sys.exit("Cancelled by user")

        try:
            feature_extractor = load_feature_extractor(DEFAULT_MODEL, device)
        except OSError as e:
            sys.exit(f"Error loading default model '{DEFAULT_MODEL}': {e}")

    processor = ImageProcessor(image_files, feature_extractor)
    embeddings = processor.process()
    print(f"Generated embeddings for {len(embeddings)} images")

if __name__ == "__main__":
    sys.exit(main())
