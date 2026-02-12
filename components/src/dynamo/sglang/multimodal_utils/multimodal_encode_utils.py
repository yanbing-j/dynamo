# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import logging
from pathlib import Path
from typing import Any, Dict, Optional

import torch
from concurrent.futures import ThreadPoolExecutor
import copy

logger = logging.getLogger(__name__)


class SupportedModels:
    """Supported multimodal model identifiers"""

    QWEN_2_5_VL_7B = "Qwen/Qwen2.5-VL-7B-Instruct"


def normalize_model_name(model_name: str) -> str:
    """
    Extract and normalize model name from various formats including HuggingFace cache paths.

    Args:
        model_name: Model identifier which can be:
            - A simple model name: "Qwen/Qwen2.5-VL-7B-Instruct"
            - A HuggingFace cache path: "/root/.cache/huggingface/hub/models--Qwen--Qwen2.5-VL-7B-Instruct/..."
            - A local path to a model directory

    Returns:
        Normalized model name in the format "organization/model-name"

    Examples:
        >>> normalize_model_name("Qwen/Qwen2.5-VL-7B-Instruct")
        "Qwen/Qwen2.5-VL-7B-Instruct"
        >>> normalize_model_name("/root/.cache/huggingface/hub/models--Qwen--Qwen2.5-VL-7B-Instruct/snapshots/...")
        "Qwen/Qwen2.5-VL-7B-Instruct"
    """
    # If it's already a simple model name (org/model format), return as-is
    if "/" in model_name and not model_name.startswith("/"):
        return model_name

    # Handle HuggingFace cache paths
    if "models--" in model_name:
        # Extract from cache path format: models--ORG--MODEL-NAME
        # Split on "models--" then on "--" to handle dashes in org/model names
        parts_after_models = model_name.split("models--", 1)
        if len(parts_after_models) > 1:
            # Split the remaining part on "--" and take the last two segments
            segments = parts_after_models[1].split("--")
            if len(segments) >= 2:
                # Take all segments except the last as org (rejoined with dashes)
                # and the last segment (before any slash) as model name
                org_segments = segments[:-1]
                model_segment = segments[-1].split("/")[
                    0
                ]  # Remove any path after model name

                org = "--".join(org_segments)  # Rejoin org parts with dashes
                model = model_segment
                return f"{org}/{model}"

    # Handle local directory paths - extract the last directory name
    path = Path(model_name)
    if path.exists() and path.is_dir():
        return path.name

    # If no pattern matches, return the original name
    return model_name


def is_model_supported(model_name: str, supported_model: str) -> bool:
    """
    Check if a model name matches a supported model, handling various naming formats.

    Args:
        model_name: The model name to check (may be path, cache name, etc.)
        supported_model: The supported model identifier

    Returns:
        True if the model is supported, False otherwise
    """
    normalized_name = normalize_model_name(model_name).lower()
    normalized_supported = normalize_model_name(supported_model).lower()

    # Exact match
    if normalized_name == normalized_supported:
        return True

    # Handle local path case: compare only the model name part (without organization)
    # e.g., "qwen2.5-vl-7b-instruct" matches "qwen/qwen2.5-vl-7b-instruct"
    if "/" in normalized_supported:
        model_part = normalized_supported.split("/")[-1]
        if normalized_name == model_part:
            return True

    return False


def get_qwen_image_features(
    vision_encoder: torch.nn.Module, image_embeds: Dict[str, Any]
) -> torch.Tensor:
    """
    Extract image features using Qwen-style vision encoder.

    Args:
        vision_encoder: The vision encoder model
        image_embeds: Dictionary containing pixel values and grid information

    Returns:
        Processed image features tensor

    Raises:
        ValueError: If grid_thw is not provided for Qwen model
    """
    vision_encoder_gpu = vision_encoder
    vision_encoder_cpu = copy.deepcopy(vision_encoder).to("cpu")
    pixel_values = image_embeds["pixel_values"]
    grid_thw = image_embeds.get("image_grid_thw", None)
    if grid_thw is not None:
        logger.debug(f"Qwen grid_thw shape: {grid_thw.shape}")
    else:
        raise ValueError("grid_thw is not provided")

    def run_gpu(vision_encoder_gpu, pixel_values, grid_thw):
        stream = torch.cuda.Stream()
        done = torch.cuda.Event(enable_timing=False)

        with torch.inference_mode(), torch.cuda.stream(stream):
            pixel = pixel_values.to("cuda", non_blocking=True)
            grid  = grid_thw.to("cuda", non_blocking=True)

            out = (vision_encoder_gpu.get_image_features(pixel, grid) # type: ignore
                    if grid_thw is not None else vision_encoder_gpu.get_image_features(pixel)  # type: ignore
                    )
            done.record(stream)

        return out, done

    def run_cpu(vision_encoder_cpu, pixel_values, grid_thw):
        with torch.inference_mode():
            pixel = pixel_values.to("cpu")
            grid  = grid_thw.to("cpu")
            return (
                vision_encoder_cpu.get_image_features(pixel, grid)  # type: ignore
                if grid_thw is not None
                else vision_encoder_cpu.get_image_features(pixel)  # type: ignore
            )

    gpu_out, gpu_done = run_gpu(vision_encoder_gpu, pixel_values, grid_thw)
    with ThreadPoolExecutor(max_workers=1) as ex:
        future = ex.submit(run_cpu, vision_encoder_cpu, pixel_values, grid_thw)

    gpu_done.synchronize()
    cpu_out = future.result()
    #for i in range(len(cpu_out)):
    #    assert torch.allclose(cpu_out[i], gpu_out[i].cpu(), atol=1e-3, rtol=1e-3), "CPU and GPU outputs do not match"
    return gpu_out



def encode_image_embeddings(
    model_name: str,
    image_embeds: Dict[str, Any],
    vision_encoder: torch.nn.Module,
    projector: Optional[torch.nn.Module] = None,
) -> torch.Tensor:
    """
    Encode image embeddings using the appropriate model-specific encoder.

    Args:
        model_name: The model identifier
        image_embeds: Dictionary containing processed image data
        vision_encoder: The vision encoder module
        projector: The multimodal projector (required for LLaVA-style models)

    Returns:
        Encoded embeddings tensor with normalized shape

    Raises:
        ValueError: If projector is missing for LLaVA models
        NotImplementedError: If model is not supported
    """
    with torch.no_grad():
        # Route through the correct encoder based on model
        if is_model_supported(model_name, SupportedModels.QWEN_2_5_VL_7B):
            embeddings = get_qwen_image_features(vision_encoder, image_embeds)

        else:
            # Provide more helpful error message with normalized model name
            normalized_name = normalize_model_name(model_name)
            raise NotImplementedError(
                f"Model not supported: {normalized_name} (original: {model_name})"
            )
        return embeddings
