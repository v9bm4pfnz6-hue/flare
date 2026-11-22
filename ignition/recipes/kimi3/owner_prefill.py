# SPDX-License-Identifier: Apache-2.0
"""Owned attention residuals and three-way row panels for TP9 Kimi MoE input projections."""

from dataclasses import dataclass
import math

import torch
import triton
import triton.language as tl

from b12x.comm.pcie.side_prefill import SidePipeline, ROWS, WIDTH, WORLD
from b12x.gemm.blockscaled._dequant import (
    DEQUANT_BLOCK_G,
    DEQUANT_BLOCK_M,
    _dequantize_mxfp8_2d,
)
from b12x.gemm.blockscaled._linear import MXFP8LinearWeight
from b12x.quantization.mxfp8 import dense_scale_storage
from ignition.components.collectives import PreparedAllGather
from ignition.preparation.tensor_metadata import record_numeric_tensor

from .dcp import TP9_DCP3_GROUPS, _launch
from .pointwise import situ

OWNER_ROWS = ROWS // WORLD
PANEL_ROWS = 2 * 3 * OWNER_ROWS


@triton.jit
def _unpack_inputs(
    Packets,
    Ownership,
    Down,
    Logits,
    Shared,
    wave,
    L: tl.constexpr,
    E2: tl.constexpr,
    I: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    owner = row // 256
    slot = tl.load(Ownership + owner)
    source = ((slot // 3) * 1536 + wave * 768 + (slot % 3) * 256 + row % 256) * (
        L + E2 + I
    )
    col = tl.arange(0, BLOCK)
    val = tl.load(Packets + source + col, mask=col < L, other=0)
    tl.store(Down + row * L + col, val, mask=col < L)
    val = tl.load(Packets + source + L + col, mask=col < E2, other=0)
    tl.store(Logits + row * E2 + col, val, mask=col < E2)
    val = tl.load(Packets + source + L + E2 + col, mask=col < I, other=0)
    tl.store(Shared + row * I + col, val, mask=col < I)


def _align(size):
    return triton.cdiv(size, 256) * 256


@dataclass(frozen=True)
class Matrix:
    """The deployed dense matrix or its unchanged MXFP8 payload and physical block scales."""

    value: torch.Tensor
    scale: torch.Tensor | None
    out_dim: int
    in_dim: int
    padded_in: int

    @classmethod
    def from_weight(cls, weight):
        if isinstance(weight, torch.Tensor):
            if weight.dtype != torch.bfloat16 or not weight.is_contiguous():
                raise ValueError(
                    "owned dense weights must contain contiguous checkpoint BF16 rows"
                )
            return cls(weight, None, *weight.shape, weight.shape[1])
        if not isinstance(weight, MXFP8LinearWeight):
            raise ValueError(
                "owned input panels require the deployed BF16 or MXFP8 weight layout"
            )
        values = weight.weight.values.view(
            weight.out_features, weight.padded_in_features
        )
        scales = dense_scale_storage(weight.weight.scale_mma)
        return cls(
            values,
            scales,
            weight.out_features,
            weight.in_features,
            weight.padded_in_features,
        )

    @property
    def parts(self):
        return (self.value,) if self.scale is None else (self.value, self.scale)

    def from_parts(self, parts):
        return Matrix(
            parts[0],
            parts[1] if self.scale is not None else None,
            self.out_dim,
            self.in_dim,
            self.padded_in,
        )

    def expand(self, work):
        if self.scale is None:
            return self.value
        size = self.out_dim * self.padded_in
        out = work[:size].view(self.out_dim, self.padded_in)
        _dequantize_mxfp8_2d[
            (
                triton.cdiv(self.out_dim, DEQUANT_BLOCK_M),
                triton.cdiv(self.padded_in // 32, DEQUANT_BLOCK_G),
            )
        ](
            self.value,
            self.scale,
            out,
            N=self.out_dim,
            IN_K=self.padded_in,
            PAD_K=self.padded_in,
            BLOCK_M=DEQUANT_BLOCK_M,
            BLOCK_G=DEQUANT_BLOCK_G,
            num_warps=4,
        )
        return out


class OwnedMoEInputs:
    """Send each normalized token to its three-rank row group.

    Each group transiently imports the two other packed weight shards for
    each of its three projection ranks. Finished latent, FP32 router logits
    and shared SiTU columns return only to their original TP shard owners.
    The full normalized hidden matrix never exists on another rank here.
    """

    def __init__(self, pipe, workspace, weights, fence):
        self.pipe, self.fence, self.rank = pipe, fence, pipe.rank
        self.groups = TP9_DCP3_GROUPS
        self.group = next(
            i for i, members in enumerate(self.groups) if self.rank in members
        )
        self.role = self.groups[self.group].index(self.rank)
        assignment = [
            next(
                3 * g + i
                for g, members in enumerate(self.groups)
                for i, r in enumerate(members)
                if r == (chunk - 1) % WORLD
            )
            for chunk in range(WORLD)
        ]
        self.assignment = torch.tensor(
            assignment, dtype=torch.int32, device=pipe.device
        )
        record_numeric_tensor(self.assignment)
        example = self.matrices(weights)
        self.L, self.E = example[0].out_dim, example[1].out_dim
        self.I = example[2].out_dim // 2
        self.packet_cols = self.L + 2 * self.E + self.I
        self.offsets = []
        used = 0
        for mat in example:
            offsets = []
            for t in mat.parts:
                offsets.append(used)
                used += _align(t.nbytes)
            self.offsets.append(offsets)
        self.weight_bytes = used
        self.panel_off = 2 * self.weight_bytes
        # Preserve the reference 2304-row cuBLAS geometry for the two narrow
        # projections. Only 1536 real group rows cross links. The remaining
        # rows are local padding and do not enter the consumer packets.
        self.reference_panel = pipe.arena_view(
            self.panel_off, (ROWS, WIDTH), torch.bfloat16
        )
        self.panel = self.reference_panel[:PANEL_ROWS]
        self.receive_off = self.panel_off + _align(self.reference_panel.nbytes)
        self.received = pipe.arena_view(
            self.receive_off, (3, PANEL_ROWS, self.packet_cols), torch.bfloat16
        )
        self.remote = {}
        for group_id in range(3):
            if group_id == self.group:
                continue
            base = self.remote_slot(self.group, group_id) * self.weight_bytes
            mats = []
            for mat, offsets in zip(example, self.offsets, strict=True):
                mats.append(
                    mat.from_parts(
                        [
                            pipe.arena_view(base + off, t.shape, t.dtype)
                            for off, t in zip(offsets, mat.parts, strict=True)
                        ]
                    )
                )
            self.remote[group_id] = tuple(mats)
        # Reuse the two full normalized MLP waves from the reference. They are
        # inactive for row-owned MoE layers; the dense first layer executes serially.
        private = workspace.view(torch.uint8).view(-1)
        cursor = 0

        def view(shape, dtype):
            nonlocal cursor
            size = math.prod(shape) * torch.empty((), dtype=dtype).element_size()
            out = private[cursor : cursor + size].view(dtype).view(shape)
            cursor += _align(size)
            return out

        self.owned_norm = view((2, OWNER_ROWS, WIDTH), torch.bfloat16)
        max_mat = max(WIDTH * 1408, *(m.out_dim * m.padded_in for m in example))
        self.expansion = view((max_mat,), torch.bfloat16)
        self.down = view((ROWS, self.L), torch.bfloat16)
        self.logits = view((ROWS, self.E), torch.float32)
        self.gate = view((PANEL_ROWS, self.I * 2), torch.bfloat16)
        self.activated = view((PANEL_ROWS, self.I), torch.bfloat16)
        self.packet = view((PANEL_ROWS, self.packet_cols), torch.bfloat16)
        if cursor > private.numel():
            raise ValueError(
                "MoE row panels exceed the inactive normalized-input scratch"
            )

    @staticmethod
    def matrices(layer):
        return tuple(
            Matrix.from_weight(w)
            for w in (
                layer["latent_down_rows"],
                layer["router"],
                layer["shared"]["gate_up"],
            )
        )

    @staticmethod
    def remote_slot(destination, source):
        assert source != destination
        return source - int(source > destination)

    def move_inputs(self, local):
        stream = torch.cuda.current_stream(self.pipe.device)
        self.reference_panel[PANEL_ROWS:].zero_()
        for dest_group in range(3):
            if dest_group == self.group:
                continue
            dest = self.groups[dest_group][self.role]
            block = (
                self.pipe.bases[dest]
                + self.remote_slot(dest_group, self.group) * self.weight_bytes
            )
            for mat, offsets in zip(local, self.offsets, strict=True):
                for value, offset in zip(mat.parts, offsets, strict=True):
                    self.pipe.copy(
                        block + offset, value.data_ptr(), value.nbytes, stream
                    )
        for wave in (0, 1):
            source = self.owned_norm[wave]
            off = self.panel_off + (wave * 3 + self.role) * source.nbytes
            for dest in self.groups[self.group]:
                self.pipe.copy(
                    self.pipe.bases[dest] + off,
                    source.data_ptr(),
                    source.nbytes,
                    stream,
                )
        self.fence()

    def run(self, local, moe_a, moe_b):
        self.move_inputs(local)
        stream = torch.cuda.current_stream(self.pipe.device)
        # Keep split-K intermediate reductions at FP32 in the captured cuBLAS calls.
        previous_reduction = (
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
        )
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
        try:
            for group_id in range(3):
                down, router, shared = (
                    local if group_id == self.group else self.remote[group_id]
                )
                torch.mm(
                    self.reference_panel,
                    down.expand(self.expansion)[:, : down.in_dim].t(),
                    out=self.down,
                )
                torch.ops.aten.mm.dtype_out(
                    self.reference_panel,
                    router.value.t(),
                    torch.float32,
                    out=self.logits,
                )
                torch.mm(
                    self.panel,
                    shared.expand(self.expansion)[:, : shared.in_dim].t(),
                    out=self.gate,
                )
                situ(self.gate, self.activated)
                self.packet[:, : self.L].copy_(self.down[:PANEL_ROWS])
                self.packet[:, self.L : self.L + 2 * self.E].copy_(
                    self.logits[:PANEL_ROWS].view(torch.bfloat16)
                )
                self.packet[:, self.L + 2 * self.E :].copy_(self.activated)
                owner = self.groups[group_id][self.role]
                dest = (
                    self.pipe.bases[owner]
                    + self.receive_off
                    + self.group * self.packet.nbytes
                )
                self.pipe.copy(dest, self.packet.data_ptr(), self.packet.nbytes, stream)
        finally:
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = (
                previous_reduction
            )
        self.fence()
        for wave, m in enumerate((moe_a, moe_b)):
            _launch(
                _unpack_inputs,
                (ROWS,),
                (
                    self.received.view(torch.int16),
                    self.assignment,
                    m.down.output.view(torch.int16),
                    m.router_projection.output.view(torch.int16),
                    m.shared.input.view(torch.int16),
                    wave,
                ),
                L=self.L,
                E2=2 * self.E,
                I=self.I,
                BLOCK=triton.next_power_of_2(max(self.L, self.E * 2, self.I)),
                num_warps=4,
            )
        self.fence()


class PreparedOwnedPrefill:
    def __init__(
        self, weights, workspace, context, ring, *, session, coordinator, name, ordered
    ):
        side = context.pcp_packets.side
        self.channel = SidePipeline(ring, side, ordered=ordered)
        device = workspace.device
        self.flag = torch.zeros((1, 64), device=device, dtype=torch.bfloat16)
        self.ready = PreparedAllGather(
            self.flag,
            torch.zeros((1, WORLD * 64), device=device, dtype=torch.bfloat16),
            runtime=side.ready,
            session=session,
            coordinator=coordinator,
            name=name + ".side_ready",
        )
        record_numeric_tensor(self.channel.terms)
        record_numeric_tensor(self.channel.waits)
        sample = next(layer for layer in weights.layers if "shared" in layer)
        self.inputs = OwnedMoEInputs(self.channel, workspace, sample, self.fence)
        chunk = (ring.rank + 1) % WORLD
        self.owned_slice = slice(chunk * OWNER_ROWS, (chunk + 1) * OWNER_ROWS)
        self.cold = True

    def fence(self):
        self.ready(self.flag)

    def mutable_storage(self):
        return (self.channel.counts, self.channel.epoch, self.flag)

    def warm_reduction(self, source, owned):
        if self.cold:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("side reduction must be warmed before graph capture")
            self.channel.warm(source, owned)
            torch.cuda.synchronize(self.channel.device)
            import torch.distributed as dist

            dist.barrier(group=self.channel.runtime.group)
            self.cold = False

    def layer(
        self,
        w,
        attention,
        kind,
        moe_a,
        moe_b,
        attn_in,
        out_a,
        out_b,
        mlp_a,
        mlp_b,
        total_a,
        total_b,
        res_a,
        res_b,
        mode,
        sources,
        eps,
        overlap,
        on_comp,
    ):
        # Attention inputs and AttnRes block commitments have already been materialized
        # on all ranks. KDA consumes its two chronological waves against the same recurrent state.
        pipe = self.channel
        owned = self.owned_slice
        self.warm_reduction(out_a, total_a[owned])
        if kind != "kda":
            attention.prepare_sparse_dual(
                attn_in, overlap_fn=overlap, on_comp_fn=on_comp
            )
        matrix = Matrix.from_weight(w["attention"]["output"])
        expanded_weight = matrix.expand(self.inputs.expansion)
        if kind == "kda":
            first = attention[0].pre_output(attn_in[:ROWS])
            overlap(
                lambda: pipe.project_reduce(
                    first, expanded_weight, None, out_a, total_a[owned], self.fence
                ),
                lambda: attention[1].pre_output(attn_in[ROWS:]),
            )
            second = attention[1].gated
        else:
            # The sparse head returns and the side fence share a readiness
            # channel. Drain that return before leasing the channel again.
            first = attention.sparse_output_features(0)
            pipe.project_reduce(
                first, expanded_weight, None, out_a, total_a[owned], self.fence
            )
            second = attention.sparse_output_features(1)
        pipe.project_reduce(
            second, expanded_weight, None, out_b, total_b[owned], self.fence
        )
        for wave, (tot, res) in enumerate(((total_a, res_a), (total_b, res_b))):
            res.substream(
                owned.start, owned.stop, output=self.inputs.owned_norm[wave]
            ).mix(
                tot[owned],
                mode,
                sources=sources,
                write=-1,
                score=w["mlp_res_score"],
                norm=w["post_attention_layernorm"],
                eps=eps,
                output_eps=eps,
            )
        self.inputs.run(self.inputs.matrices(w), moe_a, moe_b)
        # The two group projections return the original TP column layout. The original
        # router, EXL3 routed experts, shared down-projection and FP32 norm stay in use.
        moe_a.prefill_route_gather.pack_ring()
        overlap(moe_a.phase_route_ring, lambda: moe_a.shared.down(moe_a.shared.input))
        moe_b.prefill_route_gather.pack_ring()

        def route_and_execute_a():
            moe_a.phase_router()
            moe_a.phase_experts()

        overlap(moe_b.phase_route_ring, route_and_execute_a)

        def shared_and_route_b():
            moe_b.shared.down(moe_b.shared.input)
            moe_b.phase_router()

        overlap(moe_a.phase_expert_reduce, shared_and_route_b)
        matrix = Matrix.from_weight(w["latent_up"])
        expanded_weight = matrix.expand(self.inputs.expansion)
        overlap(
            lambda: pipe.project_reduce(
                moe_a.up_input,
                expanded_weight,
                moe_a.shared.down.output,
                mlp_a,
                total_a[owned],
                self.fence,
            ),
            moe_b.phase_experts,
        )
        res_a.prefix[owned].add_(total_a[owned])
        pipe.gather_prefix(res_a.prefix, self.fence)
        moe_b.phase_expert_reduce()
        pipe.project_reduce(
            moe_b.up_input,
            expanded_weight,
            moe_b.shared.down.output,
            mlp_b,
            total_b[owned],
            self.fence,
        )
        res_b.prefix[owned].add_(total_b[owned])
        pipe.gather_prefix(res_b.prefix, self.fence)
