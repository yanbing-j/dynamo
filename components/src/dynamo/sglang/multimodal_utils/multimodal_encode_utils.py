# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import itertools
import logging
from pathlib import Path
from typing import Any, Dict, Optional

import torch
from concurrent.futures import ThreadPoolExecutor
import copy
import math
# from sglang.srt.mm_utils import get_dp_encoder_lb_assignment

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


def get_dp_encoder_lb_assignment(
    sizes: list[int],
    num_gpus: int = 2,
) -> tuple[list[int], list[int], list[int]]:
    """
    Generate load balancing assignment and metadata
    for distributing data across GPUs.
    The load is determined by the total image sizes,
    not the number of images.

    Args:
        sizes: The size of each image
        num_gpus: Number of GPUs to balance across

    Returns:
        shuffle_indices:
            Indices to reorder data for balanced loading
        gpu_sample_counts:
            Number of samples assigned to each GPU
        grouped_sizes_per_gpu:
            Total size assigned to each GPU

    Example:
        ```
        sizes = [1000, 100, 200, 50]
        num_gpus = 2
        ```

    """

    n_samples = len(sizes)

    # Handle edge cases
    if n_samples == 0:
        return [], [0] * num_gpus, [0] * num_gpus

    # Use greedy algorithm - balance by total size, not sample count
    gpu_assignments = [list[int]() for _ in range(num_gpus)]
    gpu_loads = [0] * num_gpus  # This tracks total SIZE, not sample count

    # Sort indices by size (largest first for better load balancing)
    # sizes = [1000, 100, 200, 50]
    # large_to_small_indices = [0, 2, 1, 3]
    large_to_small_indices = sorted(
        range(n_samples), key=lambda i: sizes[i], reverse=True
    )

    for idx in large_to_small_indices:
        # Find GPU with minimum current load (by total size)
        min_gpu = min(range(num_gpus), key=lambda i: gpu_loads[i])
        gpu_assignments[min_gpu].append(idx)
        gpu_loads[min_gpu] += sizes[idx]

    # Create shuffle indices and counts
    shuffle_indices = list[int]()
    gpu_sample_counts = list[int]()
    for gpu_id in range(num_gpus):
        # GPU_0 = [1000] = [0]
        # GPU_1 = [200, 100, 50] = [2, 1, 3]
        # shuffle_indices = [0, 2, 1, 3]
        shuffle_indices.extend(gpu_assignments[gpu_id])
        # GPU_0 = [1]
        # GPU_1 = [3]
        # gpu_sample_counts = [1, 3]
        gpu_sample_counts.append(len(gpu_assignments[gpu_id]))

    return (shuffle_indices, gpu_sample_counts, gpu_loads)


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

    def _as_tuple(out: Any) -> tuple[torch.Tensor, ...]:
        if isinstance(out, tuple):
            return out
        if isinstance(out, list):
            return tuple(out)
        if isinstance(out, torch.Tensor):
            return (out,)
        raise TypeError(f"Unexpected encoder output type: {type(out)}")

    def _module_device(module: torch.nn.Module) -> torch.device:
        try:
            return next(module.parameters()).device
        except StopIteration:
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    patches_per_image = [math.prod(g_thw) for g_thw in grid_thw]
    logger.debug(f"Patches per image: {patches_per_image}")
    cum_patches_per_image = [0, *itertools.accumulate(patches_per_image)]
    logger.debug(f"Cumulative patches per image: {cum_patches_per_image}")

    (image_to_tp_rank, gpu_sample_counts, grouped_pixel_values_len) = (
        get_dp_encoder_lb_assignment(patches_per_image, 2)
    )
    logger.debug(f"Image to TP rank assignment: {image_to_tp_rank}")
    logger.debug(f"GPU sample counts: {gpu_sample_counts}")
    logger.debug(f"Grouped pixel values length per GPU: {grouped_pixel_values_len}")

    cum_gpu_sample_counts = [0, *itertools.accumulate(gpu_sample_counts)]
    logger.debug(f"Cumulative GPU sample counts: {cum_gpu_sample_counts}")

    image_idxs_local_0 = image_to_tp_rank[
        cum_gpu_sample_counts[0] : cum_gpu_sample_counts[1]
    ]
    image_idxs_local_1 = image_to_tp_rank[
        cum_gpu_sample_counts[1] : cum_gpu_sample_counts[2]
    ]
    logger.debug(f"Local image indices for GPU 0: {image_idxs_local_0}")
    logger.debug(f"Local image indices for GPU 1: {image_idxs_local_1}")

    if len(image_idxs_local_0) > 0:
        pixel_values_local_0 = torch.cat(
            [
                pixel_values[cum_patches_per_image[i] : cum_patches_per_image[i + 1]]
                for i in image_idxs_local_0
            ]
        )
    if len(image_idxs_local_1) > 0:
        pixel_values_local_1 = torch.cat(
            [
                pixel_values[cum_patches_per_image[i] : cum_patches_per_image[i + 1]]
                for i in image_idxs_local_1
            ]
        )
    logger.debug(f"Pixel values local to GPU 0 shape: {pixel_values_local_0.shape if len(image_idxs_local_0) > 0 else 'N/A'}")
    logger.debug(f"Pixel values local to GPU 1 shape: {pixel_values_local_1.shape if len(image_idxs_local_1) > 0 else 'N/A'}")

    local_grid_thw_list_0 = [grid_thw[i] for i in image_idxs_local_0]
    local_grid_thw_list_1 = [grid_thw[i] for i in image_idxs_local_1]
    local_grid_thw_list_0 = torch.stack(local_grid_thw_list_0, dim=0)
    local_grid_thw_list_1 = torch.stack(local_grid_thw_list_1, dim=0)
    logger.debug(f"Grid thw local to GPU 0: {local_grid_thw_list_0}")
    logger.debug(f"Grid thw local to GPU 1: {local_grid_thw_list_1}")

    gpu_out, gpu_done = run_gpu(vision_encoder_gpu, pixel_values_local_0, local_grid_thw_list_0)
    with ThreadPoolExecutor(max_workers=1) as ex:
        future = ex.submit(run_cpu, vision_encoder_cpu, pixel_values_local_1, local_grid_thw_list_1)

    gpu_done.synchronize()
    cpu_out = future.result()
    logger.debug(f"GPU output shape: {gpu_out}")
    logger.debug(f"CPU output shape: {cpu_out}")

    #for i in range(len(cpu_out)):
    #    assert torch.allclose(cpu_out[i], gpu_out[i].cpu(), atol=1e-3, rtol=1e-3), "CPU and GPU outputs do not match"

    # Merge CPU/GPU results back to original image order.
    # Full-GPU path returns a tuple of length num_images, each element is [num_patches_i, hidden].
    gpu_out_t = _as_tuple(gpu_out)
    cpu_out_t = _as_tuple(cpu_out)

    num_images = len(grid_thw)
    merged_out_list: list[torch.Tensor | None] = [None] * num_images

    for local_pos, img_idx in enumerate(image_idxs_local_0):
        merged_out_list[img_idx] = gpu_out_t[local_pos]

    target_device = _module_device(vision_encoder_gpu)
    target_dtype = (
        gpu_out_t[0].dtype
        if len(gpu_out_t) > 0
        else (cpu_out_t[0].dtype if len(cpu_out_t) > 0 else torch.float16)
    )
    for local_pos, img_idx in enumerate(image_idxs_local_1):
        merged_out_list[img_idx] = cpu_out_t[local_pos].to(
            device=target_device, dtype=target_dtype, non_blocking=True
        )

    if any(v is None for v in merged_out_list):
        missing = [i for i, v in enumerate(merged_out_list) if v is None]
        raise RuntimeError(f"Missing image features for indices: {missing}")

    return tuple(merged_out_list)  # type: ignore[return-value]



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
