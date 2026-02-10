import argparse
import csv
import os
import random

import pandas as pd
import torch


# --- Fixed Architectural Constants (Internal Only) ---

# channel number of image latent
FIXED_C = 16
# sequence length of text
FIXED_L_TEXT = 512
# embedding dimension of text
FIXED_D_TEXT = 4096
# dimension of pooled text feature
FIXED_D_POOLED = 768


def generate_random_text(length=100):
    """Generates a random pseudo-natural language string."""
    words = [
        "a",
        "beautiful",
        "large",
        "ancient",
        "stone",
        "structure",
        "surrounded",
        "by",
        "lush",
        "greenery",
        "ocean",
        "cat",
        "dog",
        "running",
        "jumping",
        "flying",
        "in",
        "the",
        "sky",
        "city",
        "street",
        "sunset",
        "mountain",
        "river",
        "forest",
        "portrait",
        "abstract",
        "art",
        "photography",
    ]
    text = []
    for _ in range(max(1, length // 10)):
        text.append(random.choice(words))
    return " ".join(text).capitalize() + "..."


def generate_structured_t2i_data(num_files: int, H: int, W: int, output_dir: str):
    """
    Generates T2I training data for Flux model.
    Structure:
    output_dir/
        train/ (contains .pth files)
        metadata.csv
    """

    # 1. Define and create sub-directory for tensors
    train_dir = os.path.join(output_dir, "train")
    if not os.path.exists(train_dir):
        os.makedirs(train_dir)
        print(f"Created training folder: {train_dir}")

    metadata_rows = []

    for i in range(1, num_files + 1):
        base_name = f"image{i:03d}"
        full_file_name = f"{base_name}.tensors.pth"
        # Files are saved inside the 'train' subfolder
        file_path = os.path.join(train_dir, full_file_name)

        # --- Tensor Generation ---
        # Image latents for Flux
        latents = torch.randn(FIXED_C, H, W, dtype=torch.bfloat16)
        # Text context embeddings
        context_emb = torch.randn(1, FIXED_L_TEXT, FIXED_D_TEXT, dtype=torch.bfloat16)
        # Pooled text features
        pooled_emb = torch.randn(1, FIXED_D_POOLED, dtype=torch.bfloat16)

        sample = {
            "latents": latents,
            "prompt_emb": {
                "context": context_emb,
                "pooled": pooled_emb,
            },
        }

        torch.save(sample, file_path)

        # --- Metadata Recording ---
        raw_text = generate_random_text(random.randint(60, 150))
        clean_text = raw_text.replace('"', "")

        metadata_rows.append({"file_name": base_name, "text": clean_text})

        print(f"  - Generated: train/{full_file_name} [H={H}, W={W}]")

    # 2. Save metadata.csv in the root of output_dir
    metadata_path = os.path.join(output_dir, "metadata.csv")
    metadata_df = pd.DataFrame(metadata_rows)
    metadata_df.to_csv(metadata_path, index=False, quoting=csv.QUOTE_MINIMAL)

    print(f"\nSuccess! Data structure ready in: {output_dir}")
    print(f"Tensors: {train_dir}")
    print(f"Metadata: {metadata_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="T2I Data Generator for Flux Model with Structured Output")

    # The 4 exposed parameters
    parser.add_argument("--num_files", type=int, default=8, help="Number of files to generate")
    parser.add_argument("--H", type=int, default=64, help="Height")
    parser.add_argument("--W", type=int, default=64, help="Width")
    parser.add_argument("--output_dir", type=str, default="Fluxmini", help="Dataset output directory")

    args = parser.parse_args()

    generate_structured_t2i_data(num_files=args.num_files, H=args.H, W=args.W, output_dir=args.output_dir)
