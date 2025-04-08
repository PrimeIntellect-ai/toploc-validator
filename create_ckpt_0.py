"""
Convert a HF model to a single safetensors file.

Usage:
python create_ckpt_0.py --model_path deepseek-ai/DeepSeek-R1-Distill-Qwen-32B --save_path model.safetensors
"""

from transformers import AutoModelForCausalLM
from safetensors.torch import save_file
import torch
import argparse


def main() -> None:
    parser: argparse.ArgumentParser = argparse.ArgumentParser(
        description="Convert HF model to single safetensors"
    )
    parser.add_argument(
        "--model_path", type=str, required=True, help="Path to the HuggingFace model"
    )
    parser.add_argument(
        "--save_path", type=str, required=True, help="Path to save the safetensors file"
    )

    args: argparse.Namespace = parser.parse_args()

    print(f"Loading model from {args.model_path}")
    model: AutoModelForCausalLM = AutoModelForCausalLM.from_pretrained(
        args.model_path, torch_dtype=torch.bfloat16
    )

    print(model)

    print(f"Saving to {args.save_path}")
    save_file(model.state_dict(), args.save_path, metadata={"format": "pt"})
    print("Saved successfully")


if __name__ == "__main__":
    main()
