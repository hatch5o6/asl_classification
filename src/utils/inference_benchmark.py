"""Measure an instantiated ungated skeleton recognizer, not a surrogate network.

Inputs and weights must already be on the same CPU or CUDA device. Measurements
exclude model loading, pose extraction, preprocessing, I/O, and device transfer.
The returned percentiles describe synchronized host-wall latency per batch.
"""

from contextlib import contextmanager
import hashlib
from pathlib import Path
import time

import torch

from models.joint_pruning import JointPruningModule
from models.skeleton_encoders import SkeletonEncoder


@contextmanager
def evaluation_mode(model):
    """Restore heterogeneous child training flags even if a forward pass fails."""
    states = [(module, module.training) for module in model.modules()]
    try:
        model.eval()
        yield
    finally:
        for module, training in states:
            module.training = training


def state_sha256(model):
    """Fingerprint tensor names, shapes, types, and values outside the timer."""
    digest = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        if not isinstance(value, torch.Tensor):
            raise TypeError(f"Cannot fingerprint non-tensor state: {name}")
        digest.update(f"{name}:{tuple(value.shape)}:{value.dtype}\n".encode())
        raw = value.detach().cpu().contiguous().reshape(-1).view(torch.uint8)
        digest.update(raw.numpy().tobytes())
    return digest.hexdigest()


def benchmark_recognizer(model, skeleton_keypoints, *, warmup=25, repeats=100,
                         autocast_dtype=None, input_origin="unspecified"):
    """Return latency samples, steady-batch throughput, and CUDA allocated memory.

    This function does not select checkpoints or move, train, compile, or prune
    the model. Pass the actual model used for accuracy evaluation. Batch-one
    timings describe clip latency. Larger-batch percentiles are *not* per-clip
    latency, and throughput is measured separately with one synchronization at
    the end of the loop. CUDA memory covers PyTorch allocations in this process,
    not just this model. CPU peak memory is deliberately left unreported.
    """
    if type(warmup) is not int or warmup < 0 or type(repeats) is not int or repeats < 1:
        raise ValueError("warmup must be nonnegative and repeats must be positive integers")
    if (not isinstance(skeleton_keypoints, torch.Tensor)
            or skeleton_keypoints.ndim != 4 or min(skeleton_keypoints.shape) < 1
            or not skeleton_keypoints.is_floating_point()):
        raise ValueError("Expected a nonempty floating tensor shaped (batch, frames, joints, coordinates)")
    if not bool(torch.isfinite(skeleton_keypoints).all()):
        raise ValueError("Benchmark inputs must be finite")
    device = skeleton_keypoints.device
    if device.type not in ("cpu", "cuda"):
        raise ValueError("Only CPU and CUDA timing are supported")
    if autocast_dtype not in (None, torch.float16, torch.bfloat16):
        raise ValueError("autocast_dtype must be None, torch.float16, or torch.bfloat16")
    if device.type == "cpu" and autocast_dtype == torch.float16:
        raise ValueError("Use CPU float32 or explicitly request bfloat16 autocast")
    config = getattr(model, "config", {})
    if (any(isinstance(module, JointPruningModule) for module in model.modules())
            or config.get("joint_pruning", False) or config.get("use_gating", False)):
        raise ValueError("Benchmark an ungated stage-2 model with physically selected landmarks")
    if any(value.device != device for value in (*model.parameters(), *model.buffers())):
        raise ValueError("All model parameters, buffers, and inputs must be on the same device")
    expected_joints = config.get("num_pose_points", getattr(model, "num_joints", None))
    if expected_joints is not None and expected_joints != skeleton_keypoints.shape[2]:
        raise ValueError("Actual input landmark count does not match the model configuration")

    def synchronize():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    fingerprint = state_sha256(model)
    durations_ms = []
    baseline_memory = peak_memory = None
    with evaluation_mode(model), torch.inference_mode(), torch.autocast(
            device_type=device.type, enabled=autocast_dtype is not None,
            dtype=autocast_dtype):
        output = model(skeleton_keypoints=skeleton_keypoints)
        if (not isinstance(output, torch.Tensor) or output.ndim < 1
                or output.shape[0] != skeleton_keypoints.shape[0]
                or not bool(torch.isfinite(output).all())):
            raise ValueError("Expected a finite batched output tensor")
        del output
        for _ in range(warmup):
            model(skeleton_keypoints=skeleton_keypoints)
        synchronize()
        if device.type == "cuda":
            baseline_memory = torch.cuda.memory_allocated(device)
            torch.cuda.reset_peak_memory_stats(device)
        for _ in range(repeats):
            synchronize()
            started = time.perf_counter()
            model(skeleton_keypoints=skeleton_keypoints)
            synchronize()
            durations_ms.append((time.perf_counter() - started) * 1000.0)
        synchronize()
        started = time.perf_counter()
        for _ in range(repeats):
            model(skeleton_keypoints=skeleton_keypoints)
        synchronize()
        throughput_seconds = time.perf_counter() - started
        if device.type == "cuda":
            peak_memory = torch.cuda.max_memory_allocated(device)

    samples = torch.tensor(durations_ms, dtype=torch.float64)
    excluded = ["model_loading", "pose_extraction", "preprocessing", "io", "device_transfer"]
    if isinstance(model, SkeletonEncoder):
        scope = "encoder_only_with_device_resident_inputs"
        excluded.append("classifier")
    elif hasattr(model, "skel_encoder_module") and hasattr(model, "classifier"):
        scope = "recognizer_only_with_device_resident_inputs"
    else:
        scope = "supplied_model_forward_only_with_device_resident_inputs"
    return {
        "scope": scope, "excluded": excluded,
        "measurement_source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "model_class": f"{type(model).__module__}.{type(model).__qualname__}",
        "state_sha256": fingerprint,
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "device": str(device),
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "torch_version": torch.__version__, "cpu_threads": torch.get_num_threads(),
        "input_shape": list(skeleton_keypoints.shape), "input_dtype": str(skeleton_keypoints.dtype),
        "parameter_dtypes": sorted({str(parameter.dtype) for parameter in model.parameters()}),
        "autocast_dtype": str(autocast_dtype) if autocast_dtype is not None else None,
        "input_origin": input_origin, "warmup": warmup, "repeats": repeats,
        "latency_unit": "milliseconds_per_batch",
        "latency_clock": "synchronized_host_wall_time",
        "latency_samples_ms": durations_ms,
        "latency_median_ms": torch.quantile(samples, 0.5).item(),
        "latency_p95_ms": torch.quantile(samples, 0.95).item(),
        "throughput_clips_per_second": skeleton_keypoints.shape[0] * repeats / throughput_seconds,
        "cuda_baseline_allocated_bytes": baseline_memory,
        "cuda_peak_allocated_bytes": peak_memory,
        "cuda_incremental_peak_bytes": None if peak_memory is None else peak_memory - baseline_memory,
        "cuda_memory_scope": "process_pytorch_allocations_excluding_driver_and_reserved_cache",
    }
