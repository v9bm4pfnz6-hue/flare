# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Derive a serving plan from a recipe's cost model and the host's free GPU memory.

Weights, graphs, scratch and execution rows have dedicated storage. KV pages
take the remaining supply after headroom and the configured reserve. Immutable
prefix snapshots borrow KV backing while retained; an idle snapshot slot costs
no physical memory. Active requests need at least 8,192 tokens each.
"""

from dataclasses import dataclass, replace
import os
from pathlib import Path

from ignition.errors import CapacityError, UsageError
from ignition.preparation.tuning_replicas import TuningReplica
from ignition.preparation.selection import BenchmarkSelection
from ignition.recipes.declaration import Checkpoint, Recipe, Speculation

# Free memory kept after the final KV allocation during preparation. Headroom
# covers the transient working memory of compiled warm-up and graph capture,
# measured at 0.83 GiB for one Qwen rank with 4096-token prefill chunks. Part of
# it holds chunk activations, so chunk tokens past 4096 add HEADROOM_CHUNK_TOKEN_BYTES
# each (8192-token chunks need about 1.3 GiB on GB300). Helios sizes its caches
# after graph upload with a separate driver margin. Graphs, scratch, and the CUDA
# context are planned separately.
HEADROOM_BYTES = 1 << 30
HEADROOM_CHUNK_TOKENS = 4096
HEADROOM_CHUNK_TOKEN_BYTES = 128 << 10
MINIMUM_REQUEST_TOKENS = 8192
# Each exchange can retain prompt and terminal checkpoints; snapshot slots have
# virtual capacity for about four recent exchanges per concurrent request.
CACHE_STATES_PER_REQUEST = 8
SUPPORTED_CAPABILITIES = ((10, 3), (12, 0), (12, 1))
SUPPORTED_ARCHITECTURES = "SM103, SM120, or SM121"
_GIB = 1 << 30


@dataclass(frozen=True)
class Gpu:
    index: int
    name: str
    uuid: str
    total_bytes: int
    free_bytes: int
    capability: tuple[int, int]

    @property
    def supported(self) -> bool:
        return self.capability in SUPPORTED_CAPABILITIES


def discover_gpus() -> tuple[Gpu, ...]:
    """Enumerate NVML devices and include the shared CUDA budget on Windows iGPUs."""
    try:
        from cuda.bindings import nvml

        nvml.init_v2()
    except Exception as error:  # noqa: BLE001 - Import and driver failures share one report.
        raise CapacityError(f"cannot enumerate GPUs through NVML: {error}") from error
    try:
        gpus = []
        for index in range(nvml.device_get_count_v2()):
            handle = nvml.device_get_handle_by_index_v2(index)
            try:
                capability = tuple(nvml.device_get_cuda_compute_capability(handle))
            except nvml.NotSupportedError:
                # NVML also enumerates non-CUDA devices, including Windows NPUs.
                continue
            try:
                memory = nvml.device_get_memory_info_v2(handle)
                total, free = memory.total, memory.free
                if os.name == "nt":
                    shared = _integrated_memory(nvml.device_get_pci_info_v3(handle).bus_id, required=False)
                    if shared is not None:
                        total, free = shared
            except nvml.NotSupportedError:
                # GB10 has no framebuffer for NVML to report; it allocates from system memory.
                total, free = _integrated_memory(nvml.device_get_pci_info_v3(handle).bus_id)
            gpus.append(Gpu(index, nvml.device_get_name(handle), nvml.device_get_uuid(handle), total,
                            free, capability))
        return tuple(gpus)
    finally:
        nvml.shutdown()


def _integrated_memory(bus_id: str, *, required=True) -> tuple[int, int] | None:
    """Query shared DRAM on Linux or the dedicated-plus-shared CUDA budget on Windows."""
    from cuda.bindings import driver

    def checked(call, *arguments):
        status, *values = call(*arguments)
        if status != driver.CUresult.CUDA_SUCCESS:
            raise CapacityError(f"cannot query integrated GPU memory: {call.__name__}: {status}")
        return values[0] if len(values) == 1 else tuple(values) if values else None

    checked(driver.cuInit, 0)
    device = checked(driver.cuDeviceGetByPCIBusId, bus_id.encode())
    if not checked(driver.cuDeviceGetAttribute, driver.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_INTEGRATED, device):
        if not required:
            return None
        raise CapacityError(f"GPU {bus_id} does not report device memory and is not an integrated GPU")
    if os.name == "nt":
        context = checked(driver.cuDevicePrimaryCtxRetain, device)
        try:
            checked(driver.cuCtxPushCurrent, context)
            try:
                free, total = checked(driver.cuMemGetInfo)
                return total, free
            finally:
                checked(driver.cuCtxPopCurrent)
        finally:
            checked(driver.cuDevicePrimaryCtxRelease, device)
    total = checked(driver.cuDeviceTotalMem, device)
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return total, min(total, int(line.split()[1]) * 1024)
    raise CapacityError("Linux MemAvailable is required to size integrated GPU memory")


def restrict_gpus(gpus: tuple[Gpu, ...], visible: str) -> tuple[Gpu, ...]:
    """Renumber GPUs as a caller's CUDA_VISIBLE_DEVICES value enumerates them.

    Integer entries are NVML indices and other entries are GPU UUID prefixes.
    """
    restricted = []
    for entry in filter(None, (value.strip() for value in visible.split(","))):
        if entry.isdecimal():
            matches = [gpu for gpu in gpus if gpu.index == int(entry)]
        else:
            matches = [gpu for gpu in gpus if gpu.uuid.startswith(entry)]
        if len(matches) != 1 or matches[0] in restricted:
            raise UsageError(f"CUDA_VISIBLE_DEVICES entry {entry!r} does not name one distinct GPU")
        restricted.append(matches[0])
    return tuple(replace(gpu, index=index) for index, gpu in enumerate(restricted))


def parse_gpus(text: str) -> tuple[int, ...]:
    """Parse `0`, `0,1`, or `0-3` into distinct GPU indices."""
    indices = []
    for part in text.split(","):
        first, dash, last = part.strip().partition("-")
        if not first.isdecimal() or (dash and not last.isdecimal()):
            raise UsageError(f"--gpus expects indices such as 0, 0,1, or 0-3; got {text!r}")
        indices.extend(range(int(first), int(last if dash else first) + 1))
    if not indices or len(set(indices)) != len(indices):
        raise UsageError(f"--gpus expects distinct indices in increasing ranges; got {text!r}")
    return tuple(indices)


def format_gpus(indices) -> str:
    indices = tuple(indices)
    if len(indices) > 1 and indices == tuple(range(indices[0], indices[-1] + 1)):
        return f"{indices[0]}-{indices[-1]}"
    return ",".join(map(str, indices))


PREFILL_REDUCTIONS = ("fp32-owner-packet", "bf16-gather", "bf16-first-hop", "bf16-direct", "fp32-side-pipeline", "fp32-side-ordered", "fp24-ring", "mxfp16-ring", "tree-2+2+2+2+1")


def validate_prefill_reduction(value):
    """Reject prefill reduction transports the recipes do not define."""

    if value not in PREFILL_REDUCTIONS:
        raise UsageError(
            "prefill reduction must be one of " + ", ".join(PREFILL_REDUCTIONS)
        )
    return value


PREFILL_GATHERS = ("kernel", "ring")

# MoonViT preparation layouts. The first keeps the deployed selection; the reduction layouts
# partition the encoder over nine ranks with FP32 partial reductions and one BF16 rounding.
VISION_LAYOUTS = ("replicated", "attention-reduction", "reduction")


def validate_prefill_gather(value):
    """Reject prefill gather transports the recipes do not define."""

    if value not in PREFILL_GATHERS:
        raise UsageError("prefill gather must be one of " + ", ".join(PREFILL_GATHERS))
    return value


def validate_vision_layout(value):
    """Reject MoonViT preparation layouts the recipes do not define."""

    if value not in VISION_LAYOUTS:
        raise UsageError("vision layout must be one of " + ", ".join(VISION_LAYOUTS))
    return value


# The nine-rank vision reduction's dedicated channel follows b12x's FP32 owner-packet ring sizing:
# one flag bank, 2 * (world - 1) aligned shard slots, and one BF16 broadcast chunk per rank.
VISION_REDUCTION_WORLD = 9
VISION_REDUCTION_FLAG_BYTES = 256 * 128
VISION_REDUCTION_ALIGNMENT = 256


def vision_reduction_channel_bytes():
    """Device bytes of the dedicated FP32 vision channel: its slab and BF16 broadcast stage."""
    from ignition.recipes.kimi3.vision import FP32_REDUCTION_BYTES

    packet = FP32_REDUCTION_BYTES
    shard = -(-packet // VISION_REDUCTION_WORLD)
    shard = -(-shard // VISION_REDUCTION_ALIGNMENT) * VISION_REDUCTION_ALIGNMENT
    stage = packet // VISION_REDUCTION_WORLD // 2
    stage = stage // VISION_REDUCTION_ALIGNMENT * VISION_REDUCTION_ALIGNMENT
    if stage <= 0:
        raise ValueError("the FP32 vision reduction requires a positive BF16 broadcast stage")
    return VISION_REDUCTION_FLAG_BYTES + 2 * (VISION_REDUCTION_WORLD - 1) * shard + stage


def vision_reduction_packet_bytes(patches=None):
    """Device bytes of every captured capacity's padded FP32 owner packet."""
    from ignition.recipes.kimi3.vision import PATCH_CAPACITIES, reduction_packet_bytes

    patches = PATCH_CAPACITIES if patches is None else patches
    return sum(reduction_packet_bytes(capacity) for capacity in patches)


def vision_reduction_workspace_bytes(layout):
    """Device bytes of the largest BF16 vision workspace in one reduction layout."""
    from ignition.components.parallel import TensorParallelShard
    from ignition.recipes.kimi3.vision import PATCH_CAPACITIES, VisionScratch

    if layout == "replicated":
        return 0
    validate_vision_layout(layout)
    shard = TensorParallelShard(0, VISION_REDUCTION_WORLD)
    return VisionScratch.workspace_elements(PATCH_CAPACITIES[-1], shard, layout) * 2


def vision_reduction_fixed_bytes(layout):
    """Device bytes a reduction vision layout adds to the recipe's fixed graph capacity.

    The recipe's graph estimate describes a language-only preparation; a reduction layout
    also holds its largest BF16 workspace, every capacity's padded FP32 packet, and the
    dedicated nine-rank channel.
    """
    if layout == "replicated":
        return 0
    return (vision_reduction_workspace_bytes(layout) + vision_reduction_packet_bytes()
            + vision_reduction_channel_bytes())


@dataclass(frozen=True)
class Plan:
    """Per-rank memory demand and supply for one checkpoint on selected GPUs."""

    recipe: Recipe
    checkpoint: Checkpoint
    gpus: tuple[Gpu, ...]
    concurrency: int
    prefill_chunk: int
    speculation: Speculation | None
    cache_target: int
    cache_states: int
    pages: int
    reserve_bytes: int
    weights_bytes: int
    graph_bytes: int
    # Ranks shard each page's context when the recipe declares context-parallel page costs.
    context_parallel: bool = True
    context_parallel_size: int | None = None
    prefill_context_parallel_size: int = 1
    # Captured graphs run independent branches on an auxiliary stream when the recipe declares
    # stream overlap; otherwise every branch runs serially on the main stream.
    stream_overlap: bool = True
    mixed_prefill: bool = False
    prompt_logprobs: bool = False
    expert_scale_compression: str | None = None
    mla_compute_mode: str = "auto"
    roce_ring: bool = False
    roce_chain: bool = False
    compile_workers: int | None = None
    autotune_effort: str = "default"
    collective_ladder: dict | None = None
    collective_tuning: str | None = None
    joint_tuning: bool = False
    shard_hyperconnections: bool = False
    lock_gpu_clocks: bool = False
    native_dense_activations: bool = False
    # Prefill reduction transport: the lossless FP32 copy-engine ring, or the same ordered
    # FP32 reduce-scatter with a single BF16 owner rounding forwarded in the all-gather phase.
    prefill_reduction: str = "fp32-owner-packet"
    # Prefill gather transport: pushes from b12x kernels, or the copy-engine ring for large segments.
    prefill_gather: str = "kernel"
    force_moe_decode_a16: bool = False
    hub_cache: Path | None = None
    tuning_gpus: tuple[Gpu, ...] = ()
    tuning_replica: TuningReplica | None = None
    image_concurrency: int = 0
    # The recipe's eligible BF16 projections load as MXFP8 when the plan asks for it.
    online_mxfp8: bool = False
    online_mxfp8_scope: str | None = None
    # The plan prepares no vision encoder and serves text requests only.
    language_model_only: bool = False
    # MoonViT preparation layout: the deployed selection, or an explicit nine-rank FP32 reduction.
    vision_layout: str = "replicated"
    benchmark_selection: BenchmarkSelection | None = None
    prefill_graph_capacities: tuple[int, ...] | None = None

    def __post_init__(self):
        if self.online_mxfp8_scope is None:
            object.__setattr__(self, "online_mxfp8_scope",
                               self.recipe.online_mxfp8_scope if self.online_mxfp8 else "all")
        if self.online_mxfp8_scope not in self.recipe.online_mxfp8_scopes:
            raise UsageError("online MXFP8 scope is not supported by the recipe")
        if self.online_mxfp8_scope != "all" and not self.online_mxfp8:
            raise UsageError("online MXFP8 scope requires --online-mxfp8")
        if self.prefill_reduction in ("fp32-side-pipeline", "fp32-side-ordered") and self.prefill_context_parallel_size != 9:
            raise UsageError("side prefill requires the nine-rank Kimi DSA layout")
        if type(self.prefill_context_parallel_size) is not int or self.prefill_context_parallel_size not in (1, 9):
            raise UsageError("--prefill-context-parallel-size must be 1 or 9")
        if self.prefill_context_parallel_size == 9 and (
                self.recipe.name != "kimi31" or self.world_size != 9 or self.effective_context_parallel_size not in (3, 9)
                or self.prefill_chunk != 4608 or not self.stream_overlap
                or self.prefill_gather != "ring" or self.prefill_reduction not in ("bf16-direct", "fp32-side-pipeline", "fp32-side-ordered")):
            raise UsageError("nine-way Kimi K3.1 DSA prefill requires TP9 with DCP3 or DCP9, a 4608-row chunk, stream overlap, ring gather and bf16-direct or fp32-side reduction")
        if self.context_parallel_size is not None:
            dcp = self.context_parallel_size
            if type(dcp) is not int or dcp < 1:
                raise UsageError('--context-parallel-size must be a positive integer')
            if not self.context_parallel and dcp != 1:
                raise UsageError('--context-parallel-size cannot exceed 1 with --no-context-parallel')
            if dcp > 1 and self.costs.page_tokens is None:
                raise UsageError(f'--context-parallel-size: {self.checkpoint.alias} does not shard attention context')
            if self.world_size % dcp != 0:
                raise UsageError(f'--context-parallel-size {dcp} must divide tensor-parallel size {self.world_size}')
        if (self.speculation is not None and self.speculation.draft_temperature is not None
                and self.recipe.name not in ("kimi3", "kimi31")):
            raise UsageError("--draft-temperature requires Kimi K3 or K3.1")
        validate_prefill_reduction(self.prefill_reduction)
        if self.prefill_reduction != "fp32-owner-packet" and self.recipe.name not in ("kimi3", "kimi31"):
            raise UsageError("--prefill-reduction requires Kimi K3 or K3.1")
        validate_prefill_gather(self.prefill_gather)
        if self.prefill_gather != "kernel" and self.recipe.name not in ("kimi3", "kimi31"):
            raise UsageError("--prefill-gather requires Kimi K3 or K3.1")
        validate_vision_layout(self.vision_layout)
        if self.vision_layout != "replicated":
            if self.recipe.name not in ("kimi3", "kimi31"):
                raise UsageError("--vision-layout reduction layouts require Kimi K3 or K3.1")
            if self.language_model_only:
                raise UsageError("--vision-layout reduction layouts require the vision encoder")
            # Target and draft projections keep the plan's online MXFP8 conversion; only the
            # MoonViT encoder stays BF16 because a reduction layout slices checkpoint matrices.
            if self.world_size != 9:
                raise UsageError("--vision-layout reduction layouts require nine ranks (nine GPUs)")
        if self.prefill_graph_capacities is not None:
            from ignition.components.capacity import prefill_capacities

            if self.recipe.name not in ("kimi3", "kimi31"):
                raise UsageError("--prefill-graph-capacities requires Kimi K3 or K3.1")
            selected = self.prefill_graph_capacities
            available = prefill_capacities(self.prefill_chunk)
            if (not isinstance(selected, tuple) or not selected or tuple(sorted(set(selected))) != selected
                    or any(type(capacity) is not int for capacity in selected)
                    or not set(selected) <= set(available) or selected[-1] != self.prefill_chunk):
                raise UsageError("--prefill-graph-capacities must be distinct increasing capacities "
                                 "from the recipe's standard prefill catalog, including its maximum chunk")
        if self.benchmark_selection is not None:
            selection = self.benchmark_selection
            if not isinstance(selection, BenchmarkSelection):
                raise UsageError("benchmark selection requires explicit complete-round geometry")
            if self.recipe.name != "qwen38_dense" or self.world_size != 1:
                raise UsageError("benchmark graph preparation is implemented for single-GPU Qwen3.8-27B only")
            if not selection.prefill_chunk and (self.speculation is None or (8 if selection.speculation_study else selection.width) not in self.speculation.widths):
                raise UsageError("benchmark rounds require the selected speculative width")
            if selection.max_batch > self.concurrency:
                raise UsageError("benchmark batches exceed --max-concurrency")
            if not selection.prefill_chunk and selection.max_batch * selection.width > self.speculative_token_capacity:
                raise UsageError("benchmark rounds exceed the speculative token capacity")
            if selection.required_context > self.context:
                raise UsageError("benchmark workload and output allowance exceed the prepared context")
            if selection.prefill_chunk and selection.prefill_chunk != self.prefill_chunk:
                raise UsageError("benchmark chunk must match --prefill-chunk-size")
            if self.prompt_logprobs or self.mixed_prefill:
                raise UsageError("benchmark graph preparation does not implement scored or mixed prefill")
        if self.collective_tuning is None:
            object.__setattr__(self, "collective_tuning", self.recipe.collective_tuning)
        if self.collective_tuning not in ("static", "runtime"):
            raise UsageError("--collective-tuning must be static or runtime")
        if self.collective_ladder is not None:
            from ignition.preparation.collective_ladder import validate

            ladder = validate(self.collective_ladder)
            if self.collective_tuning != "runtime":
                raise UsageError("--collective-ladder requires --collective-tuning runtime")
            if self.world_size != ladder["world_size"] or any(
                    tuple(gpu.capability) != tuple(ladder["compute_capability"]) for gpu in self.gpus):
                raise UsageError("collective ladder does not match selected TP size or GPU compute capability")
        if self.force_moe_decode_a16:
            if self.recipe.name != "qwen38":
                raise UsageError("--force-moe-decode-a16 requires Qwen3.8 Flash NVFP4")
            if any(gpu.capability not in ((12, 0), (12, 1)) for gpu in self.gpus):
                raise UsageError("--force-moe-decode-a16 requires SM120/121 packed NVFP4 experts")
            if (640 // self.world_size) % 64:
                raise UsageError("--force-moe-decode-a16 requires rank-local expert intermediate width divisible by 64")
            if self.mixed_prefill:
                raise UsageError("--force-moe-decode-a16 cannot accompany --mixed-prefill: combined rows share one expert precision")
        if self.shard_hyperconnections:
            if self.recipe.name != "qwen38":
                raise UsageError("--shard-hyperconnections requires Qwen3.8 Flash")
            if self.world_size < 2:
                raise UsageError("--shard-hyperconnections requires tensor parallelism")
        if self.joint_tuning:
            if self.recipe.name != "deepseek41":
                raise UsageError("--joint-tuning requires DeepSeek V4.1")
            if self.autotune_effort == "off":
                raise UsageError("--joint-tuning requires --autotune-effort default or audit")

    @property
    def world_size(self) -> int:
        return len(self.gpus)

    @property
    def max_images(self) -> int:
        return 0 if self.language_model_only else self.recipe.max_images

    @property
    def speculative_token_capacity(self) -> int:
        from ignition.components.capacity import speculative_token_capacity

        return (0 if self.speculation is None else speculative_token_capacity(
            self.concurrency, self.speculation.draft_tokens + 1, self.speculation.token_capacity))

    @property
    def costs(self):
        return self.recipe.costs(self.world_size, self.speculation, self.checkpoint)

    @property
    def live_rows(self) -> int:
        return self.recipe.live_rows(self.concurrency, self.speculation)

    @property
    def live_bytes(self) -> int:
        return self.live_rows * self.costs.state_row_bytes

    @property
    def vision_reduction_bytes(self) -> int:
        """Device bytes the reduction vision layout adds beyond the recipe's graph estimate.

        The recipe's graph estimate describes a language-only preparation; the reduction
        layouts also hold their largest BF16 workspace, every capacity's padded FP32 packet,
        and the dedicated reduction channel. A replicated layout adds none of them.
        """
        return vision_reduction_fixed_bytes(self.vision_layout)

    @property
    def fixed_bytes(self) -> int:
        return self.weights_bytes + self.graph_bytes + self.live_bytes + self.vision_reduction_bytes

    @property
    def demand_pages(self) -> int:
        return self.concurrency * -(-self.recipe.context // self.page_tokens)

    @property
    def effective_context_parallel_size(self) -> int:
        if not self.context_parallel or self.costs.page_tokens is None:
            return 1
        if self.context_parallel_size is not None:
            return self.context_parallel_size
        return self.world_size

    @property
    def page_tokens(self) -> int:
        if not self.context_parallel or self.costs.page_tokens is None:
            return self.recipe.page_tokens
        if self.context_parallel_size is not None:
            return (self.costs.page_tokens // self.world_size) * self.context_parallel_size
        return self.costs.page_tokens

    @property
    def minimum_pages(self) -> int:
        return self.concurrency * -(-MINIMUM_REQUEST_TOKENS // self.page_tokens)

    @property
    def free_bytes(self) -> int:
        return min(gpu.free_bytes for gpu in self.gpus)

    @property
    def headroom_bytes(self) -> int:
        tokens = max(self.prefill_chunk,
            max((p + (b - 1) * w for _, b, w, p in self.mixed_shapes), default=0))
        return HEADROOM_BYTES + max(0, tokens - HEADROOM_CHUNK_TOKENS) * HEADROOM_CHUNK_TOKEN_BYTES

    @property
    def mixed_shapes(self):
        return (self.recipe.mixed_shapes(self.concurrency, self.prefill_chunk, self.speculation)
                if self.mixed_prefill else ())

    @property
    def supply_bytes(self) -> int:
        return self.free_bytes - self.headroom_bytes - self.reserve_bytes

    @property
    def page_bytes(self) -> int:
        return self.pages * self.costs.page_bytes

    @property
    def tokens(self) -> int:
        return self.pages * self.page_tokens

    @property
    def context(self) -> int:
        """The longest sequence one request may reach."""
        return min(self.recipe.context, self.tokens)

    @property
    def guaranteed_tokens(self) -> int:
        """Tokens every request can hold while all admitted requests are active."""
        return min(self.recipe.context, self.pages // self.concurrency * self.page_tokens)

    @property
    def snapshots(self) -> int:
        return self.cache_states

    @property
    def fits(self) -> bool:
        return (self.pages >= self.minimum_pages
                and self.fixed_bytes + self.page_bytes <= self.supply_bytes)

    def to_dict(self) -> dict:
        return {
            "alias": self.checkpoint.alias, "repository": self.checkpoint.repository,
            "revision": self.checkpoint.revision, "architecture": self.checkpoint.architecture,
            "gpus": [{"index": gpu.index, "name": gpu.name, "uuid": gpu.uuid, "free_bytes": gpu.free_bytes,
                      "total_bytes": gpu.total_bytes} for gpu in self.gpus],
            "tensor_parallel": self.world_size, "max_concurrency": self.concurrency,
            "image_concurrency": self.image_concurrency,
            "prefill_chunk": self.prefill_chunk,
            "prefill_graph_capacities": (None if self.prefill_graph_capacities is None
                                         else list(self.prefill_graph_capacities)),
            "roce_ring": self.roce_ring, "roce_chain": self.roce_chain, "context_parallel": self.context_parallel,
            **({} if self.context_parallel_size is None else {"context_parallel_size": self.context_parallel_size}),
            **({} if self.prefill_context_parallel_size == 1 else {"prefill_context_parallel_size": self.prefill_context_parallel_size}),
            "stream_overlap": self.stream_overlap,
            "mixed_prefill": self.mixed_prefill,
            "prompt_logprobs": self.prompt_logprobs,
            "expert_scale_compression": self.expert_scale_compression,
            "mla_compute_mode": self.mla_compute_mode,
            "compile_workers": self.compile_workers,
            "autotune_effort": self.autotune_effort,
            "collective_tuning": self.collective_tuning,
            "collective_ladder": self.collective_ladder,
            "joint_tuning": self.joint_tuning,
            "shard_hyperconnections": self.shard_hyperconnections,
            "lock_gpu_clocks": self.lock_gpu_clocks,
            "native_dense_activations": self.native_dense_activations,
            "force_moe_decode_a16": self.force_moe_decode_a16,
            "prefill_reduction": self.prefill_reduction,
            "prefill_gather": self.prefill_gather,
            "tuning_gpus": [gpu.index for gpu in self.tuning_gpus],
            "speculative_token_capacity": self.speculative_token_capacity,
            "online_mxfp8": self.online_mxfp8, "online_mxfp8_scope": self.online_mxfp8_scope, "language_model_only": self.language_model_only,
            "vision_layout": self.vision_layout,
            **({} if not self.vision_reduction_bytes
               else {"vision_reduction_bytes": self.vision_reduction_bytes}),
            "speculation": None if self.speculation is None else {
                "draft_tokens": self.speculation.draft_tokens, "adaptive": self.speculation.adaptive,
                "mtp_only": self.speculation.mtp_only,
                **({} if self.speculation.method is None else {"method": self.speculation.method}),
                "packed_verification": self.speculation.packed_verification,
                "draft_prefix_selection": self.speculation.draft_prefix_selection,
                **({} if self.speculation.draft_temperature is None else
                   {"draft_temperature": self.speculation.draft_temperature}),
                "draft_head_quantization": self.speculation.draft_head_quantization,
                **({} if self.speculation.draft_body_quantization is None else {
                    "draft_body_quantization": self.speculation.draft_body_quantization}),
                "markov_head_quantization": self.speculation.markov_head_quantization,
                "vocabulary_parallel_sampling": self.speculation.vocabulary_parallel_sampling,
                **({"block_verification": True} if self.speculation.block_verification else {}),
                **({"graph_budget": self.speculation.graph_budget}
                   if self.speculation.graph_budget is not None else {})},
            "benchmark_selection": None if self.benchmark_selection is None else self.benchmark_selection.to_dict(),
            "context": self.context, "checkpoint_context": self.recipe.context,
            "weights_bytes": self.weights_bytes, "mapped_host_bytes": self.checkpoint.mapped_host_bytes,
            "graph_bytes": self.graph_bytes,
            "mixed_shapes": self.mixed_shapes,
            "live_bytes": self.live_bytes, "prefix_cache_states": self.cache_states,
            "prefix_cache_target": self.cache_target,
            "snapshot_virtual_bytes": self.snapshots * self.costs.state_row_bytes,
            "snapshots": self.snapshots,
            "pages": self.pages, "demand_pages": self.demand_pages, "page_tokens": self.page_tokens,
            "page_bytes": self.page_bytes, "tokens": self.tokens, "guaranteed_tokens": self.guaranteed_tokens,
            "free_bytes": self.free_bytes, "headroom_bytes": self.headroom_bytes, "reserve_bytes": self.reserve_bytes,
            "supply_bytes": self.supply_bytes,
        }


def fit(recipe: Recipe, checkpoint: Checkpoint, gpus: tuple[Gpu, ...], *, concurrency: int, reserve_bytes: int,
        speculation: Speculation | None, prefill_chunk: int | None = None,
        prefill_graph_capacities: tuple[int, ...] | None = None,
        context_parallel: bool = True, context_parallel_size: int | None = None, prefill_context_parallel_size: int = 1,
        stream_overlap: bool = True, cache_states: int | None = None,
        mixed_prefill: bool = False, prompt_logprobs: bool = False,
        expert_scale_compression: str | None = None, roce_ring: bool = False,
        roce_chain: bool = False,
        image_concurrency: int | None = None, online_mxfp8: bool = False, online_mxfp8_scope: str | None = None,
        language_model_only: bool = False, mla_compute_mode: str | None = None,
        prefill_reduction: str = "fp32-owner-packet", prefill_gather: str = "kernel",
        vision_layout: str = "replicated") -> Plan:
    """Size pages and the prefix cache to the supply; the result may not fit.

    Weights come from the checkpoint's stored tensors and graphs and scratch from
    the recipe's estimate.
    """
    if mla_compute_mode is None:
        mla_compute_mode = recipe.mla_compute_mode
    if expert_scale_compression is None:
        expert_scale_compression = recipe.expert_scale_compression
    if expert_scale_compression == "native":
        expert_scale_compression = None
    if mla_compute_mode not in recipe.mla_compute_modes:
        raise UsageError(f"--mla-compute-mode {mla_compute_mode}: supported values for this recipe are "
                         + ", ".join(recipe.mla_compute_modes))
    if speculation is not None:
        default_method = None if recipe.speculation is None else recipe.speculation.method
        if (speculation.method is not None and speculation.method != default_method
                and speculation.method not in recipe.speculative_methods):
            raise UsageError(f"--speculative-method {speculation.method}: {checkpoint.alias} does not prepare this proposal method")
        if speculation.block_verification and recipe.name not in ("kimi3", "kimi31"):
            raise ValueError("token-wise block verification is prepared only by Kimi K3 and K3.1")
        if speculation.vocabulary_parallel_sampling and recipe.name != "deepseek41":
            raise UsageError("--vocabulary-parallel-sampling requires DeepSeek V4.1")
        if speculation.vocabulary_parallel_sampling and len(gpus) == 3:
            raise UsageError("--vocabulary-parallel-sampling has no TP3 gather; select four GPUs")
        for head in ("draft", "markov"):
            value = getattr(speculation, f"{head}_head_quantization")
            if value is not None and value not in getattr(recipe, f"{head}_head_quantizations"):
                raise UsageError(f"--{head}-head-quantization {value}: {checkpoint.alias}"
                                 " does not prepare this proposal head format")
        body = speculation.draft_body_quantization
        if body is not None and body not in recipe.draft_body_quantizations:
            raise UsageError(f"--draft-body-quantization {body}: {checkpoint.alias}"
                             " does not prepare this draft body format")
        if body is not None and speculation.method not in ("dflash2", "dspark"):
            raise UsageError("--draft-body-quantization requires --speculative-method dflash2 or dspark")
    if expert_scale_compression is not None and expert_scale_compression not in checkpoint.scale_compressed_device_bytes:
        raise UsageError(f"--expert-scale-compression {expert_scale_compression}: {checkpoint.alias}"
                         " does not prepare this scale encoding")
    if (speculation is not None and speculation.packed_verification
            and speculation.draft_tokens > 0
            and speculation.graph_budget is None and recipe.speculation is not None):
        speculation = replace(speculation, graph_budget=recipe.speculation.graph_budget)
    if speculation is not None and speculation.graph_budget is not None:
        from ignition.components.capacity import packed_speculative_shapes

        try:
            packed_speculative_shapes(concurrency, speculation.draft_tokens + 1,
                                      speculation.token_capacity, speculation.graph_budget)
        except ValueError as error:
            raise UsageError(f"--speculative-graph-budget: {error}") from error
    costs = recipe.costs(len(gpus), speculation, checkpoint)
    resolved_scope = (recipe.online_mxfp8_scope if online_mxfp8 else "all") if online_mxfp8_scope is None else online_mxfp8_scope
    pcp_weights = pcp_workspace = 0
    if prefill_context_parallel_size == 9:
        # The prefill owner keeps all query and KV expansion weights alongside its decode shard.
        query_elements = 96 * 192 * 1536
        query_bytes = query_elements * 33 // 32 if (online_mxfp8 and resolved_scope == "all") else 2 * query_elements
        pcp_weights = 24 * (query_bytes + 96 * 256 * 512 * 2)
        pcp_workspace = (32 << 20)  # receive staging, private owned selections and readiness exchange
    plan = Plan(recipe, checkpoint, gpus, concurrency, recipe.prefill_chunk if prefill_chunk is None else prefill_chunk,
                speculation, 0, 0, 0, reserve_bytes,
                recipe.weights_bytes(checkpoint, len(gpus), speculation, expert_scale_compression,
                                     online_mxfp8=online_mxfp8) + pcp_weights, costs.graph_bytes + pcp_workspace,
                context_parallel=context_parallel and (context_parallel_size != 1) and costs.page_tokens is not None,
                context_parallel_size=None if context_parallel_size == 1 else context_parallel_size,
                prefill_context_parallel_size=prefill_context_parallel_size,
                stream_overlap=stream_overlap and recipe.stream_overlap, mixed_prefill=mixed_prefill, prompt_logprobs=prompt_logprobs,
                expert_scale_compression=expert_scale_compression, roce_ring=roce_ring, roce_chain=roce_chain,
                mla_compute_mode=mla_compute_mode, prefill_reduction=prefill_reduction,
                prefill_gather=prefill_gather,
                # Language-only plans prepare no vision encoder, so no image feature slots.
                image_concurrency=0 if language_model_only else (min(4, concurrency) if recipe.max_images else 0)
                    if image_concurrency is None else image_concurrency, online_mxfp8=online_mxfp8,
                online_mxfp8_scope=online_mxfp8_scope,
                language_model_only=language_model_only, prefill_graph_capacities=prefill_graph_capacities,
                vision_layout=vision_layout)
    available = plan.supply_bytes - plan.fixed_bytes
    target = min(CACHE_STATES_PER_REQUEST * concurrency, max(1, available // costs.state_row_bytes))
    if cache_states is not None:
        target = cache_states

    return replace(plan, cache_target=target, cache_states=target,
                   pages=max(available // costs.page_bytes, plan.minimum_pages))


def _gib(value: int) -> str:
    return f"{value / _GIB:.1f}"


def _per_gpu(plan: Plan) -> str:
    return " per GPU" if plan.world_size > 1 else ""


def _shortfall(plan: Plan, options: list[str], scope: str) -> CapacityError:
    need = plan.fixed_bytes + plan.page_bytes
    vision = ("" if not plan.vision_reduction_bytes
              else f" + {_gib(plan.vision_reduction_bytes)} GiB vision reduction")
    lines = [
        f"needs {_gib(plan.weights_bytes)} GiB weights + {_gib(plan.graph_bytes)} GiB graphs"
        f" + {_gib(plan.live_bytes)} GiB live state{vision}",
        f"+ {_gib(plan.page_bytes)} GiB minimum pages ({plan.concurrency} × {MINIMUM_REQUEST_TOKENS:,} tokens)"
        f" = {_gib(need)} GiB{_per_gpu(plan)};",
        f"has {_gib(plan.free_bytes)} GiB free − {_gib(plan.headroom_bytes)} GiB headroom"
        f" − {_gib(plan.reserve_bytes)} GiB reserve = {_gib(plan.supply_bytes)} GiB.",
        f"Options: {', or '.join(options)}." if options
        else f"No setting makes {plan.checkpoint.alias} fit on {scope}.",
    ]
    return CapacityError("\n".join(lines))



def host_shape_error(roce_ring: bool, roce_chain: bool, hosts: int | None) -> str | None:
    """Why a ring or chain cannot be formed over ``hosts`` ranks on separate hosts, or None when it can.

    A ring or a chain needs 2 to 16 ranks in rank order on separate hosts; the two shapes exclude each
    other. ``hosts`` is the rank count, or None when ranks share one host."""
    if roce_ring and roce_chain:
        return "--roce-ring and --roce-chain exclude each other"
    if not (roce_ring or roce_chain):
        return None
    flag = "--roce-ring" if roce_ring else "--roce-chain"
    if hosts is None or not 2 <= hosts <= 16:
        return f"{flag} requires at least two hosts in rank order, at most 16, each rank on its own host"
    return None

def plan(recipe: Recipe, checkpoint: Checkpoint, gpus: tuple[Gpu, ...], *, selected: tuple[int, ...] | None,
         concurrency: int, reserve_bytes: int, speculation: Speculation | None,
         prefill_chunk: int | None = None, prefill_graph_capacities: tuple[int, ...] | None = None,
         context_parallel: bool = True, context_parallel_size: int | None = None, prefill_context_parallel_size: int = 1,
        stream_overlap: bool = True,
         cache_states: int | None = None, mixed_prefill: bool = False, prompt_logprobs: bool = False,
         expert_scale_compression: str | None = None, roce_ring: bool = False, roce_chain: bool = False,
         image_concurrency: int | None = None, online_mxfp8: bool = False, online_mxfp8_scope: str | None = None,
         language_model_only: bool = False, mla_compute_mode: str | None = None,
         prefill_reduction: str = "fp32-owner-packet", prefill_gather: str = "kernel",
         vision_layout: str = "replicated") -> Plan:
    """Select GPUs and size the plan, or raise a capacity error that lists working settings.

    Without `selected`, the plan uses the smallest supported tensor-parallel size
    for which enough GPUs fit, taking the first such GPUs in index order. Without
    `prefill_chunk`, the recipe's chunk applies. `speculation` is the drafting the
    plan prepares, or None for none. `context_parallel` shards each page's context
    across the ranks of recipes that declare context-parallel page costs. Without
    `stream_overlap`, recipes that declare stream overlap run every branch serially.
    """
    if mixed_prefill and speculation is not None and speculation.method == "dflash2":
        raise UsageError("--speculative-method dflash2 requires separate prefill and verification graphs")
    if mixed_prefill and not recipe.mixed_prefill:
        raise UsageError(f"--mixed-prefill: {checkpoint.alias} does not capture mixed prefill/decode graphs")
    if online_mxfp8_scope not in (None, "all") and not online_mxfp8:
        raise UsageError("online MXFP8 scope requires --online-mxfp8")
    if online_mxfp8_scope is not None and online_mxfp8_scope not in recipe.online_mxfp8_scopes:
        raise UsageError(f"online MXFP8 scope: {checkpoint.alias} supports " + ", ".join(recipe.online_mxfp8_scopes))
    if online_mxfp8 and not recipe.online_mxfp8:
        raise UsageError(f"--online-mxfp8: {checkpoint.alias} names no projections to store as MXFP8")
    if language_model_only and not recipe.language_model_only:
        raise UsageError(f"--language-model-only: {checkpoint.alias} prepares no separable vision encoder")
    if not 1 <= concurrency <= recipe.max_concurrency:
        raise UsageError(f"--max-concurrency for {checkpoint.alias} must be 1 through {recipe.max_concurrency}")
    if image_concurrency is not None and (not recipe.max_images or type(image_concurrency) is not int
                                         or not 1 <= image_concurrency <= concurrency):
        raise UsageError("--image-concurrency requires a vision model and must be 1 through max concurrency")
    if language_model_only and image_concurrency is not None:
        raise UsageError("--image-concurrency requires the vision encoder that --language-model-only leaves unloaded")
    chunk = recipe.prefill_chunk if prefill_chunk is None else prefill_chunk
    if chunk % 64 or not 64 <= chunk <= recipe.context:
        raise UsageError(f"--prefill-chunk-size for {checkpoint.alias} must be a multiple of 64"
                         f" from 64 through {recipe.context:,}")
    world_sizes = recipe.tensor_parallel
    if prefill_context_parallel_size == 9:
        if recipe.name != "kimi31" or 9 not in world_sizes:
            raise UsageError("nine-way DSA prefill requires the nine-rank Kimi K3.1 recipe")
        world_sizes = (9,)
    validate_vision_layout(vision_layout)
    if vision_layout != "replicated":
        # The reduction layouts prepare exactly nine ranks. Evaluating only that candidate keeps
        # automatic selection from constructing an invalid eight- or sixteen-rank Plan, which
        # rejects the layout before the nine-rank candidate is tried.
        if recipe.name not in ("kimi3", "kimi31"):
            raise UsageError("--vision-layout reduction layouts require Kimi K3 or K3.1")
        if language_model_only:
            raise UsageError("--vision-layout reduction layouts require the vision encoder"
                             " that --language-model-only leaves unloaded")
        if 9 not in world_sizes:
            raise UsageError("--vision-layout reduction layouts are prepared on nine ranks (nine GPUs)")
        world_sizes = (9,)
    if speculation is not None and speculation.vocabulary_parallel_sampling:
        if recipe.name != "deepseek41":
            raise UsageError("--vocabulary-parallel-sampling requires DeepSeek V4.1")
        world_sizes = tuple(size for size in world_sizes if size != 3)
    sizes = " or ".join(map(str, world_sizes))
    supported = [gpu for gpu in gpus if gpu.supported]
    chosen = None
    if selected is not None:
        if any(index >= len(gpus) for index in selected):
            raise UsageError(f"--gpus {format_gpus(selected)} names a GPU this host does not have;"
                             f" it has {len(gpus)}")
        chosen = tuple(gpus[index] for index in selected)
        if speculation is not None and speculation.vocabulary_parallel_sampling and len(chosen) == 3:
            raise UsageError("--vocabulary-parallel-sampling has no TP3 gather; select four GPUs")
        if len(chosen) not in world_sizes:
            size = min(world_sizes, key=lambda size: (size < len(chosen), size))
            first = max(0, min(selected[0], len(gpus) - size))
            example = format_gpus(range(first, first + size))
            raise CapacityError(f"{checkpoint.alias} needs {sizes} GPUs; {len(chosen)} selected; use --gpus {example}")
        for gpu in chosen:
            if not gpu.supported:
                raise CapacityError(f"GPU {gpu.index} ({gpu.name}) is not an {SUPPORTED_ARCHITECTURES} device")
    elif len(supported) < world_sizes[0]:
        raise CapacityError(f"{checkpoint.alias} needs {sizes} {SUPPORTED_ARCHITECTURES} GPUs; this host has {len(supported)}")

    def fitted(group, *, concurrency=concurrency, reserve_bytes=reserve_bytes, speculation=speculation):
        return fit(recipe, checkpoint, group, concurrency=concurrency, reserve_bytes=reserve_bytes,
                   speculation=speculation, prefill_chunk=chunk, prefill_graph_capacities=prefill_graph_capacities,
                   context_parallel=context_parallel, context_parallel_size=context_parallel_size, stream_overlap=stream_overlap,
                   prefill_context_parallel_size=prefill_context_parallel_size, cache_states=cache_states,
                   mixed_prefill=mixed_prefill, prompt_logprobs=prompt_logprobs,
                   expert_scale_compression=expert_scale_compression, roce_ring=roce_ring, roce_chain=roce_chain,
                   image_concurrency=None if image_concurrency is None else min(image_concurrency, concurrency),
                   online_mxfp8=online_mxfp8, online_mxfp8_scope=online_mxfp8_scope, language_model_only=language_model_only,
                   mla_compute_mode=mla_compute_mode, prefill_reduction=prefill_reduction,
                   prefill_gather=prefill_gather, vision_layout=vision_layout)

    def automatic(world_size, **settings):
        """Plan the first GPUs that each fit, else the GPUs with the most free memory."""
        fitting = [gpu for gpu in supported if fitted((gpu,) * world_size, **settings).fits]
        if len(fitting) < world_size:
            fitting = sorted(sorted(supported, key=lambda gpu: -gpu.free_bytes)[:world_size],
                             key=lambda gpu: gpu.index)
        return fitted(tuple(fitting[:world_size]), **settings)

    def candidates(**settings):
        if chosen is not None:
            return [fitted(chosen, **settings)]
        return [automatic(size, **settings) for size in world_sizes if size <= len(supported)]

    def attempt(**settings):
        return next((candidate for candidate in candidates(**settings) if candidate.fits), None)

    result = attempt()
    if result is not None:
        if chunk > result.context:
            raise UsageError(f"--prefill-chunk-size {chunk:,} exceeds the {result.context:,}-token context"
                             " this plan allows")
        return result

    closest = min(candidates(), key=lambda candidate: (
        candidate.fixed_bytes + candidate.page_bytes - candidate.supply_bytes))
    options = []
    if reserve_bytes > 0:
        for reserve in range((reserve_bytes - 1) // _GIB, -1, -1):
            if attempt(reserve_bytes=reserve * _GIB) is not None:
                options.append(f'[memory] reserve = "{reserve}G"' if reserve else '[memory] reserve = "0"')
                break
    for limit in range(concurrency - 1, 0, -1):
        if attempt(concurrency=limit) is not None:
            options.append(f"--max-concurrency {limit}")
            break
    if speculation is not None and attempt(speculation=None) is not None:
        options.append("--no-mtp")
    if chosen is not None:
        for size in world_sizes:
            if len(chosen) < size <= len(supported) and (larger := automatic(size)).fits:
                options.append(f"--gpus {format_gpus(gpu.index for gpu in larger.gpus)}")
                break
    scope = "this host" if chosen is None else f"GPU {format_gpus(gpu.index for gpu in chosen)}"
    raise _shortfall(closest, options, scope)
