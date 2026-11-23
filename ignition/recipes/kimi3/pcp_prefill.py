# SPDX-License-Identifier: Apache-2.0

"""Compute whole-head sparse MLA on nine strided query owners, then return the expanded TP heads."""

import itertools

import torch
import triton
import triton.language as tl
from b12x.attention import dense_mla

from ignition.components.collectives import PreparedAllGather
from ignition.components.dense_mla import PreparedDenseMLA
from ignition.components.linear import BatchedUnquantizedProjection
from ignition.components.peer_rows import SharedPeerRows

from .dcp import RECORD_BYTES, _launch
from .dsa_prefill import _filter_sort_selected, _quantize_prefill_queries
from .projections import prepare_projection


@triton.jit
def _owner_inputs(Norm, Positions, Rank, LocalNorm, LocalPositions,
                  WIDTH: tl.constexpr, BLOCK: tl.constexpr, TOTAL_TOKENS: tl.constexpr = 0):
    local = tl.program_id(0).to(tl.int64)
    row = local * 9 + tl.load(Rank).to(tl.int64)
    in_bounds = (row < TOTAL_TOKENS) if TOTAL_TOKENS > 0 else True
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    values = tl.load(Norm + row * WIDTH + col, mask=in_bounds & (col < WIDTH), other=0.)
    tl.store(LocalNorm + local * WIDTH + col, values, mask=col < WIDTH)
    if tl.program_id(1) == 0:
        pos = tl.load(Positions + row, mask=in_bounds, other=-1)
        tl.store(LocalPositions + local, pos)


@triton.jit
def _pack_heads(Expanded, Pack, first, half, ROWS: tl.constexpr, COLS: tl.constexpr, BLOCK: tl.constexpr):
    dest = tl.program_id(0) // half
    row = first + tl.program_id(0) % half
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    head_col = dest * COLS + col
    value = tl.load(Expanded + row * (96 * 128) + head_col, mask=(col < COLS) & (head_col < 96 * 128), other=0.)
    tl.store(Pack + (dest * ROWS + row) * COLS + col, value, mask=col < COLS)


@triton.jit
def _unpack_heads_out(Receive, Expanded, first, half, ROWS: tl.constexpr, TOTAL_TOKENS: tl.constexpr,
                      COLS: tl.constexpr, BLOCK: tl.constexpr):
    owner = tl.program_id(0) // half
    local_row = first + tl.program_id(0) % half
    global_row = local_row.to(tl.int64) * 9 + owner.to(tl.int64)
    if global_row >= TOTAL_TOKENS:
        return
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    val = tl.load(Receive + (owner.to(tl.int64) * ROWS + local_row.to(tl.int64)) * COLS + col,
                  mask=col < COLS, other=0.)
    tl.store(Expanded + global_row * COLS + col, val, mask=col < COLS)


_HANDLES = itertools.count(1)
_PACKETS = {}


def pcp_scratch_views(query, absorbed, selection_table, owned_rows, *, auxiliary_fn=None):
    """Reuse buffers whose active elements and lifetimes are disjoint in the all-head graph."""
    heads = 96
    expanded = query.view(-1)[:owned_rows * heads * 128].view(owned_rows, heads, 128)
    # TP9 allocates eleven physical heads per rank (99 across a group). The unused tail
    # beyond the 96 real absorbed heads covers the entire normalized latent input when
    # tokens == owned_rows * 9; padded dual-wave capacities fall back to a shared 1.4 MiB view.
    start = owned_rows * heads * RECORD_BYTES
    if start + owned_rows * 1536 <= absorbed.numel():
        norm = absorbed.view(-1)[start:start + owned_rows * 1536].view(owned_rows, 1536)
    elif auxiliary_fn is not None:
        norm = auxiliary_fn("pcp_norm", (owned_rows, 1536), absorbed.dtype)
    else:
        raise ValueError("PCP9 absorbed scratch cannot hold padded owner norm without auxiliary storage")
    # Only the leading owned_rows of the old TP selection table stay live as MLA indices.
    packet_elements = 9 * owned_rows * 11 * 128
    packets = selection_table[owned_rows:].view(torch.bfloat16).view(-1)[:packet_elements].view(9, owned_rows, 11 * 128)
    return norm, expanded, packets


class HeadPackets(SharedPeerRows):
    """Double-buffered receive banks per sender; stream-ordered ready gather joins device DMA nodes."""

    def __init__(self, group, device, *, rows, ipc, side_mode=None):
        super().__init__(group, device, rows=2 * rows + (2 if side_mode else 0), row_bytes=11 * 128 * 2, ipc=ipc)
        self.side = None
        if side_mode:
            from types import SimpleNamespace
            tail = self.staging[2 * rows:]
            self.staging = self.staging[:2 * rows]
            self.side = SimpleNamespace(world=self.world, staging=tail, ready=self.ready, ordered=side_mode=="ordered",
                                        peers=[p+self.staging.nbytes for p in self.peers])
        self.global_rows = rows
        self.bank_rows = rows
        self.bank_bytes = rows * 11 * 128 * 2
        self._bank_cursor = 0
        self.cross_stream = torch.cuda.Stream(device=device, priority=-1) if device.type == "cuda" else None
        self.handle = next(_HANDLES)
        _PACKETS[self.handle] = self

    def next_bank(self) -> int:
        bank = self._bank_cursor & 1
        self._bank_cursor += 1
        return bank

    def close(self):
        super().close()
        _PACKETS.pop(self.handle, None)


_SIDE_A_TP9 = (0, 1, 2, 3, 8)
_SIDE_B_TP9 = (4, 5, 6, 7)


@torch.library.custom_op("flare::kimi_pcp_packets", mutates_args=("local_receive",))
def _send_packets(packed: torch.Tensor, local_receive: torch.Tensor, handle: int, wave: int, bank: int) -> None:
    channel = _PACKETS[handle]
    world, rows, width = packed.shape
    half = rows // 2
    row_bytes = width * packed.element_size()
    chunk_bytes = half * row_bytes
    dst_offset = bank * channel.bank_bytes + (channel.owner * rows + wave * half) * row_bytes
    main_stream = torch.cuda.current_stream(packed.device)
    main_h = main_stream.cuda_stream
    if world == 9 and channel.cross_stream is not None:
        owner = channel.owner
        on_a = owner in _SIDE_A_TP9
        own_side = _SIDE_A_TP9 if on_a else _SIDE_B_TP9
        other_side = _SIDE_B_TP9 if on_a else _SIDE_A_TP9
        own_idx = own_side.index(owner)
        # Stagger cross-switch cascade destinations across ranks so no two ranks collide on the same target GPU,
        # while concurrently pushing local/intra-switch copies on main_stream.
        rot_other = own_idx % len(other_side)
        cross_dests = other_side[rot_other:] + other_side[:rot_other]
        local_dests = [owner]
        if owner < 8 and (owner ^ 1) in own_side:
            local_dests.append(owner ^ 1)
        for step in range(1, len(own_side)):
            cand = own_side[(own_idx + step) % len(own_side)]
            if cand not in local_dests:
                local_dests.append(cand)
        cross = channel.cross_stream
        cross.wait_stream(main_stream)
        cross_h = cross.cuda_stream
        for dest in cross_dests:
            src_offset = (dest * rows + wave * half) * row_bytes
            channel.ipc.cudaMemcpyAsync(channel.peers[dest] + dst_offset, packed.data_ptr() + src_offset,
                                        chunk_bytes, cross_h)
        for dest in local_dests:
            src_offset = (dest * rows + wave * half) * row_bytes
            channel.ipc.cudaMemcpyAsync(channel.peers[dest] + dst_offset, packed.data_ptr() + src_offset,
                                        chunk_bytes, main_h)
        main_stream.wait_stream(cross)
        return
    for step in range(world):
        dest = (channel.owner + step) % world
        src_offset = (dest * rows + wave * half) * row_bytes
        channel.ipc.cudaMemcpyAsync(channel.peers[dest] + dst_offset, packed.data_ptr() + src_offset,
                                    chunk_bytes, main_h)


@_send_packets.register_fake
def _fake_send_packets(packed, local_receive, handle, wave, bank):
    pass


class PreparedPcpAttention:
    def __init__(self, mla, weights, context, *, buffers, session, coordinator, name, workspace):
        sparse = mla.sparse.prefill
        self.rows, self.world, heads = sparse.total_local_rows, sparse.world, 96
        self.total_tokens = mla.query_norm.shape[0]
        self.channel = context.pcp_packets
        if (self.world != 9 or self.rows % 2 != 0 or self.rows * self.world > self.channel.global_rows
                or (self.rows // 2) * self.world < self.total_tokens // 2
                or sparse.partitioned or sparse.owned_selected is None
                or not mla.can_split_sparse or mla.rotary is not None):
            raise ValueError("Kimi PCP9 requires a dual-wave DSA graph within channel capacity and strided query ownership")
        self.half = self.rows // 2
        self.exact_rows = (self.rows * self.world == self.total_tokens)
        self.owner = (context.tp_shards or context.shards).owner
        self.norm, self.positions = mla.query_norm, mla.metadata.positions
        self.selected = sparse.owned_selected
        self.physical, self.counts = sparse.all_physical[:self.rows], sparse.all_counts[:self.rows]
        self.expanded_flat = mla.expanded
        self.output = mla.expanded.view(self.rows, self.world, 11 * 128) if self.exact_rows else None
        self.bank = self.channel.next_bank()
        bank_start = self.bank * self.channel.bank_rows
        self.receive = (self.channel.staging[bank_start:bank_start + self.world * self.rows]
                        .view(torch.bfloat16).view(self.world, self.rows, 11 * 128))
        device = self.norm.device

        def auxiliary(key, shape, dtype):
            if key not in buffers or buffers[key].numel() < int(torch.Size(shape).numel()):
                buffers[key] = torch.zeros(shape, dtype=dtype, device=device)
            return buffers[key].view(-1)[:int(torch.Size(shape).numel())].view(shape)

        def compact(original, width):
            # The head-sharded working buffers are inactive in this graph. Each covers 99 physical heads
            # per group of nine query rows, while the row-sharded calculation needs only the 96 real heads.
            count = self.rows * heads * width
            return original.view(-1)[:count].view(self.rows, heads, width)

        # The Q projection and tail copy finish before either value expansion starts. Both
        # expansion waves may therefore overwrite the old Q projection's output.
        self.input, self.expanded, self.packed = pcp_scratch_views(mla.query, mla.absorbed,
                                                                  sparse.all_physical, self.rows,
                                                                  auxiliary_fn=auxiliary)
        self.local_positions = auxiliary("positions", (self.rows,), self.positions.dtype)
        self.query = compact(mla.query, 192)
        self.absorbed = compact(mla.absorbed, RECORD_BYTES)
        self.encoded = compact(sparse.all_quantized, RECORD_BYTES)
        self.attended = compact(mla.attended, 512)
        self.flag = auxiliary("flag", (1, 64), torch.bfloat16)
        ready_output = auxiliary("ready", (1, self.world * 64), torch.bfloat16)
        self.ready = PreparedAllGather(self.flag, ready_output, runtime=self.channel.ready, session=session,
                                       coordinator=coordinator, name=name + ".head_packets_ready")
        self.project = prepare_projection(self.input, weights["q_b"], self.query.view(self.rows, -1),
                                          session=session, name=name + ".q_b", workspace=workspace)
        self.absorb = BatchedUnquantizedProjection(self.query[:, :, :128].transpose(0, 1), weights["key"],
            self.absorbed[:, :, :512].transpose(0, 1), major="n", session=session, name=name + ".absorb")
        caps = dense_mla.Caps(device=device, mode="decode", q_dtype=self.encoded.dtype, kv_dtype=context.slab.dtype,
            num_q_heads=heads, max_total_q=self.half, max_batch=self.half, page_size=1, max_cache_tokens=2048,
            max_page_table_width=2048, num_cache_pages=context.slab.shape[0], use_cuda_graph=True,
            partial_dtype=torch.float32, budget=dense_mla.Budget(max_splits=1))
        self.attentions, self.expansions = [], []
        starts = sparse.half_offsets[:self.half + 1]
        for wave in range(2):
            sl = slice(wave * self.half, (wave + 1) * self.half)
            self.attentions.append(PreparedDenseMLA(self.encoded[sl], context.slab.view(-1, 1, RECORD_BYTES),
                self.attended[sl], self.physical[sl], self.counts[sl], starts, caps=caps, scale=192**-.5,
                session=session, name=f"{name}.sparse_attention.w{wave}", workspace=workspace))
            self.expansions.append(BatchedUnquantizedProjection(self.attended[sl].transpose(0, 1), weights["value"],
                self.expanded[sl].transpose(0, 1), major="n", session=session, name=f"{name}.expand.w{wave}"))

    def take_rows(self):
        width = self.norm.shape[1]
        _launch(_owner_inputs, (self.rows, triton.cdiv(width, 512)),
                (self.norm, self.positions, self.owner, self.input, self.local_positions),
                TOTAL_TOKENS=self.total_tokens, WIDTH=width, BLOCK=512, num_warps=4)

    def sort_selection(self):
        _launch(_filter_sort_selected, (self.rows,),
                (self.selected, self.physical, self.counts, self.local_positions, 0, 0, self.rows, self.rows),
                FIRST_RANK=0, LOCAL_ROWS=16, RING=False, WORLD=9, TOPK=2048, num_warps=8)

    def project_query(self):
        self.project(self.input)
        self.absorb(self.query[:, :, :128].transpose(0, 1))
        self.absorbed[:, :, 512:].copy_(self.query[:, :, 128:])

    def compute_and_pack(self, wave):
        first = wave * self.half
        sl = slice(first, first + self.half)
        width = 96 * RECORD_BYTES
        source = self.absorbed.view(self.rows, width)
        target = self.encoded.view(self.rows, width)[sl]
        _launch(_quantize_prefill_queries, (self.half, triton.cdiv(width, 512)),
                (source, target, first, self.half, source.stride(0), target.stride(0)),
                TOTAL_COLS=width, BLOCK=512, num_warps=4)
        self.attentions[wave]()
        self.expansions[wave](self.attended[sl].transpose(0, 1))
        cols = self.packed.shape[2]
        _launch(_pack_heads, (self.world * self.half, triton.cdiv(cols, 512)),
                (self.expanded, self.packed, first, self.half), ROWS=self.rows, COLS=cols, BLOCK=512, num_warps=4)

    def send_and_sync(self, wave):
        _send_packets(self.packed, self.receive, self.channel.handle, wave, self.bank)
        self.ready(self.flag)

    def unpack_wave(self, wave):
        first = wave * self.half
        sl = slice(first, first + self.half)
        cols = self.packed.shape[2]
        if self.exact_rows:
            self.output[sl].copy_(self.receive[:, sl].transpose(0, 1))
        else:
            _launch(_unpack_heads_out, (self.world * self.half, triton.cdiv(cols, 512)),
                    (self.receive, self.expanded_flat, first, self.half),
                    ROWS=self.rows, TOTAL_TOKENS=self.total_tokens, COLS=cols, BLOCK=512, num_warps=4)

    def attend_and_return(self, wave):
        self.compute_and_pack(wave)
        self.send_and_sync(wave)
        self.unpack_wave(wave)
