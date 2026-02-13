"""
Checkpoint Conversion for AzLlama

Converts a pre-training checkpoint to a clean model state dict that can be
loaded with HuggingFace Transformers.

The pretrained checkpoint contains optimizer states and metadata that are not
needed for inference. This script exports only the model weights along with
the tokenizer and config files.

Usage:
    python training/convert_checkpoint.py \
        --checkpoint_file out/azllama-150m/step-00010000.pth \
        --tokenizer_dir path/to/tokenizer \
        --config_name tiny-llama-1.1b \
        --output_dir checkpoints/azllama-150m
"""

import json
import shutil
import sys
from dataclasses import asdict
from pathlib import Path

import torch

# Add lit-gpt to path
wd = Path(__file__).parent.parent.resolve()
sys.path.append(str(wd))

from lit_gpt import Config
from lit_gpt.utils import incremental_save


@torch.inference_mode()
def convert_checkpoint(
    checkpoint_file: Path,
    output_dir: Path,
    tokenizer_dir: Path,
    config_name: str = "tiny-llama-1.1b",
) -> None:
    """Convert a pretraining checkpoint for inference use.

    Args:
        checkpoint_file: Path to the pretraining checkpoint (.pth file)
        output_dir: Output directory for the converted model
        tokenizer_dir: Directory containing tokenizer files
        config_name: Model config name (from lit_gpt.Config)
    """
    if output_dir.is_dir() and any(output_dir.glob("*")):
        raise FileExistsError(
            f"Output folder exists and is not empty: {output_dir}. "
            "Please delete it first or choose a different name."
        )
    if not tokenizer_dir.is_dir():
        raise FileNotFoundError(
            f"Tokenizer directory not found: {tokenizer_dir}"
        )

    output_dir.mkdir(parents=True)
    output_checkpoint_file = output_dir / "lit_model.pth"
    output_config_file = output_dir / "lit_config.json"

    # Save model config
    config = Config.from_name(config_name)
    with open(output_config_file, "w") as f:
        json.dump(asdict(config), f)

    # Copy tokenizer files
    for tokenizer_file in tokenizer_dir.glob("tokenizer*"):
        shutil.copyfile(tokenizer_file, output_dir / tokenizer_file.name)

    if (tokenizer_dir / "generation_config.json").is_file():
        shutil.copyfile(
            tokenizer_dir / "generation_config.json",
            output_dir / "generation_config.json",
        )

    # Extract model weights
    with incremental_save(output_checkpoint_file) as saver:
        print(f"Processing {checkpoint_file}")
        full_checkpoint = torch.load(str(checkpoint_file), mmap=True)
        loaded_state_dict = full_checkpoint["model"]
        converted_state_dict = {}
        for param_name, param in loaded_state_dict.items():
            saver.store_early(param)
            # Remove prefix for compiled model
            param_name = param_name.replace("_orig_mod.", "")
            converted_state_dict[param_name] = param
        print(f"Saving converted checkpoint to {output_checkpoint_file}")
        saver.save(converted_state_dict)


@torch.inference_mode()
def convert_to_hf(
    checkpoint_path: Path,
    tokenizer_path: Path,
    output_dir: Path,
    push_to_hub: bool = False,
    hub_repo: str = "eljanmahammadli/AzLlama-152M",
) -> None:
    """Convert a checkpoint to HuggingFace Transformers format.

    Args:
        checkpoint_path: Path to converted model state dict
        tokenizer_path: Path to tokenizer directory
        output_dir: Output directory
        push_to_hub: Whether to push to HuggingFace Hub
        hub_repo: Hub repository name
    """
    from transformers import AutoTokenizer
    from transformers.models.llama.configuration_llama import LlamaConfig
    from transformers.models.llama.modeling_llama import LlamaForCausalLM

    state_dict = torch.load(str(checkpoint_path), map_location="cpu")
    tokenizer = AutoTokenizer.from_pretrained(str(tokenizer_path))

    # AzLlama-150M architecture
    config = LlamaConfig(
        vocab_size=32000,
        num_hidden_layers=12,
        num_attention_heads=12,
        hidden_size=768,
        intermediate_size=3072,
        num_key_value_heads=4,
        max_position_embeddings=2048,
    )

    model = LlamaForCausalLM(config)
    model.save_pretrained(str(output_dir))
    model = LlamaForCausalLM.from_pretrained(str(output_dir), state_dict=state_dict)

    model.save_pretrained(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))

    print(f"Model saved to {output_dir}")
    print(f"Total parameters: {model.num_parameters():,}")

    if push_to_hub:
        model.push_to_hub(hub_repo)
        tokenizer.push_to_hub(hub_repo)
        print(f"Pushed to Hub: {hub_repo}")


if __name__ == "__main__":
    from jsonargparse import CLI

    CLI(convert_checkpoint, as_positional=False)
