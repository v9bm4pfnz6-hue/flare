# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Bootstrap coordination of b12x collectives over an established Gloo group."""

import json
from datetime import timedelta
from pathlib import Path

import torch.distributed as dist


def host_identity():
    """This boot of this host; ranks sharing it can map each other's memory through CUDA IPC."""
    return Path("/proc/sys/kernel/random/boot_id").read_text().strip()


def create_roce_runtime(group, device, *, max_tokens, pipe_tokens, hidden_size, gather_bytes, package_storage=None,
                        varlen_bytes=0, ring=False, ring_open=False):
    """Allocate RoCEnante for ranks on separate DGX Sparks: BF16 hidden reductions and logit gathers.

    One runtime serves every reduction and gather in rank-serial order. Reductions of up
    to `max_tokens` rows, and at least the two-shot threshold, run one-shot: every rank
    sends its whole payload to every peer, which is fastest for decode rows. Longer
    reductions, up to `pipe_tokens` rows, run as a pipelined two-shot reduce-scatter and
    all-gather, which moves a ring's bytes for prefill chunks.

    With `package_storage`, the pinned region is package host storage at a recorded address and
    the runtime is registered for export, so a native rank can rebuild the transport over it.
    `varlen_bytes` sizes each rank's contribution to variable-length gathers; zero prepares none.
    """
    from b12x.comm import roce

    if any(type(value) is not int or value <= 0 for value in (max_tokens, pipe_tokens, hidden_size, gather_bytes)):
        raise ValueError("RoCE capacities must be positive integers")
    # Below this size the runtime always reduces one-shot (b12x's two-shot threshold is 1 or 2 MiB).
    nbytes = max(max_tokens * hidden_size * 2, 2 << 20)
    pipe_bytes = pipe_tokens * hidden_size * 2
    if nbytes % 16 or pipe_bytes % 16 or gather_bytes % 16:
        raise ValueError("RoCE capacities must occupy complete 16-byte packs")
    import torch

    region = None if package_storage is None else (
        lambda size: package_storage.host_allocate("roce", (size,), torch.uint8).host_view)
    if type(varlen_bytes) is not int or varlen_bytes < 0 or varlen_bytes % 16:
        raise ValueError("variable-length gather capacity must be a nonnegative multiple of 16 bytes")
    runtime = roce.AllReduce(exchange_group=group, device=device, max_size=nbytes, max_gather_bytes=gather_bytes,
                             pipe_bytes=pipe_bytes, region_allocator=region,
                             ring=ring, **({"ring_open": True} if ring_open else {}),
                             **({"max_varlen_bytes": varlen_bytes} if varlen_bytes else {}))
    if package_storage is not None:
        package_storage.transports.append(runtime)
    return runtime

def create_all_reduce_runtime(group, device, *, max_tokens, hidden_size, ipc=None, element_bytes=2,
                              collective_tuning="static"):
    """Allocate one b12x IPC channel for the largest hidden activation.

    Every rank supplies identical capacities before preparing graph variants.
    The bootstrap retains the runtime until every native rank worker drains.
    """
    from b12x.comm.pcie import AllReduce

    if any(type(value) is not int or value <= 0 for value in (max_tokens, hidden_size)):
        raise ValueError("all-reduce capacities must be positive integers")
    if element_bytes not in (2, 4):
        raise ValueError("all-reduce storage must use two- or four-byte elements")
    if collective_tuning not in ("static", "runtime"):
        raise ValueError("collective_tuning must be static or runtime")
    nbytes = max_tokens * hidden_size * element_bytes
    if nbytes % 16:
        raise ValueError("all-reduce capacity must occupy complete 16-byte packs")
    return AllReduce.from_exchange_group(exchange_group=group, device=device, single_channel=True,
                                         max_size=nbytes, eager_buffer_bytes=nbytes, ipc=ipc,
                                         joint=collective_tuning == "runtime")


def create_all_gather_runtime(group, device, *, max_rows, columns, ipc=None):
    """Allocate b12x staging for serial BF16 column gathers in prepared graphs."""
    from b12x.comm.pcie import DcpAllToAll

    world_size = dist.get_world_size(group)
    if (world_size < 2 or type(max_rows) is not int or max_rows <= 0
            or type(columns) is not int or columns <= 0 or columns % (world_size * 64)):
        raise ValueError("column gathers require positive rows and 64-column-aligned rank partitions")
    return DcpAllToAll.from_exchange_group(exchange_group=group, device=device,
        max_batch_size=max_rows, total_heads=columns // 64, head_dim=64, stream_affine=False, ipc=ipc)


def create_single_round_all_reduce_runtime(group, device, *, max_tokens, hidden_size, ipc=None):
    """Own a BF16 transport channel that accumulates complete owner sums in FP32."""
    from b12x.comm.pcie import PCIeTwoShotBF16

    if any(type(value) is not int or value <= 0 for value in (max_tokens, hidden_size)):
        raise ValueError("all-reduce capacities must be positive integers")
    return PCIeTwoShotBF16.from_exchange_group(exchange_group=group, device=device,
        max_rows=max_tokens, row_elems=hidden_size, ipc=ipc)


def create_result_broadcast_runtime(group, device, *, layouts, ipc=None):
    """Allocate one local PCIe channel covering every declared result payload.

    Layouts describe captured operation fields, independently of request-slot storage.
    RoCE callers retain their existing variable-payload transport.
    """
    from ignition.components.collectives import packed_broadcast_layout

    sizes = [packed_broadcast_layout(layout.values())[1] for layout in layouts]
    if not sizes or min(sizes) <= 0:
        raise ValueError("result broadcasts require nonempty payload layouts")
    # Gather warps copy 512-byte segments. Use one segment per rank per row
    # so short results transfer fewer rows while large results keep every
    # copying lane active. All payload sizes share the same channel storage.
    max_rows = (max(sizes) + 511) // 512
    return create_all_gather_runtime(group, device, max_rows=max_rows,
        columns=256 * dist.get_world_size(group), ipc=ipc)


def create_dma_all_reduce_runtime(group, device, *, max_tokens, hidden_size, ipc=None, element_bytes=2,
                                 wire_mode=None, bf16_gather=False, tree=None, bf16_first_hop=False,
                                 bf16_direct=False, fp24_ring=False, mxfp16_ring=False):
    """Allocate a b12x copy-engine ring for prefill reductions in caller-owned shared storage.

    bf16_gather keeps the ring's ordered FP32 reduce-scatter and forwards a single
    BF16 rounding of every fully reduced owner chunk in the all-gather phase; the
    caller's BF16 store then observes the identical bits with half the gather wire.

    bf16_first_hop additionally declares that every FP32 packet reduced on the channel holds BF16 values
    (PreparedOwnerPacketAllReduce promotes BF16 activations): the first reduce hop then carries a rank's
    own chunk as BF16 and the receiver adds the same two values in FP32, with half the bytes on that hop.

    tree names a PCIe switch-tree topology of the ranks (b12x.comm.pcie._dma_tree). The channel
    then reduces BF16 tensors directly: BF16 values travel to the rank that sums them, FP32
    partial sums to each chunk's owner, and the owner's one BF16 rounding to every rank.
    """
    from b12x.comm.pcie import DmaAllReduce

    if any(type(value) is not int or value <= 0 for value in (max_tokens, hidden_size)):
        raise ValueError("all-reduce capacities must be positive integers")
    if element_bytes not in (2, 4):
        raise ValueError("all-reduce storage must use two- or four-byte elements")
    if type(bf16_gather) is not bool or bf16_gather and element_bytes != 2:
        raise ValueError("BF16 gather requires a two-byte activation declaration")
    if tree is not None and (type(tree) is not str or not tree or bf16_gather or element_bytes != 2):
        raise ValueError("a tree reduction names its topology and takes BF16 activations without the ring's gather")
    if type(bf16_first_hop) is not bool or bf16_first_hop and not bf16_gather:
        raise ValueError("a BF16 first hop belongs to the BF16 gather ring")
    if any(type(v) is not bool for v in (bf16_direct, fp24_ring, mxfp16_ring)) or (bf16_direct + fp24_ring + mxfp16_ring > 1):
        raise ValueError("bf16_direct, fp24_ring, and mxfp16_ring are mutually exclusive booleans")
    if (bf16_direct or fp24_ring or mxfp16_ring) and (bf16_gather or tree is not None or element_bytes != 2):
        raise ValueError("direct BF16/FP24/MXFP16 rings take two-byte activations without tree or FP32-packet gather")
    return DmaAllReduce(exchange_group=group, device=device, max_bytes=max_tokens * hidden_size * element_bytes,
                        ipc=ipc, fp8=wire_mode, bf16_gather=bf16_gather, **({} if tree is None else {"tree": tree}),
                        **({"bf16_first_hop": True} if bf16_first_hop else {}),
                        **({"bf16_direct": True} if bf16_direct else {}),
                        **({"fp24_ring": True} if fp24_ring else {}),
                        **({"mxfp16_ring": True} if mxfp16_ring else {}))


def create_fp32_reduction_runtime(group, device, *, max_bytes, ipc=None):
    """Allocate the dedicated FP32 owner-packet ring for the nine-rank vision reduction.

    The channel keeps the ring's ordered FP32 reduce-scatter and its all-gather phase
    rounds every fully reduced owner chunk to BF16 exactly once (`bf16_gather`). A
    caller that stores the reduced FP32 packet in BF16 therefore observes the bits the
    ring forwarded, and the gather wire carries half the payload. The channel takes no
    compressed wire mode, tree topology, BF16 first hop or direct ring mode.

    `max_bytes` is the byte extent of the largest padded owner packet, not a token and
    column count. The nine-rank vision reduction pads `ceil(P / 9) * 9` rows of 1024
    FP32 columns, so its largest capacity (P = 16,384) needs 16,389 * 1024 * 4 =
    67,129,344 bytes. The ring addresses every rank's shard as whole eight-element
    FP32 groups, so that full-capacity packet must divide into `world_size * 8`
    elements. b12x sizes the channel's slab and BF16 broadcast stage from `max_bytes`
    and rejects a capacity that cannot serve a packet of that extent.
    """
    from b12x.comm.pcie import DmaAllReduce

    if type(max_bytes) is not int or max_bytes <= 0 or max_bytes % 16:
        raise ValueError("FP32 reduction capacity must be a positive multiple of 16 bytes")
    world_size = dist.get_world_size(group)
    if world_size != 9:
        raise ValueError("the FP32 reduction channel serves the nine-rank vision reduction")
    if max_bytes % (world_size * 8 * 4):
        raise ValueError("FP32 reduction capacity must hold whole eight-element FP32 groups on every rank")
    return DmaAllReduce(exchange_group=group, device=device, max_bytes=max_bytes, ipc=ipc,
                        fp8="", bf16_gather=True, bf16_first_hop=False)


def create_head_exchange(group, device, *, max_rows, heads, head_dim, query_head_dim=None, ipc=None):
    """Allocate b12x staging for all-gathering head shards and LSE-combining partial attention.

    Queries may be wider than the combined values: latent attention gathers absorbed queries of
    `query_head_dim` and combines `head_dim` outputs.
    """
    from b12x.comm.pcie import DcpAllToAll

    world_size = dist.get_world_size(group)
    query_head_dim = head_dim if query_head_dim is None else query_head_dim
    if world_size < 2 or max_rows <= 0 or heads % world_size or head_dim % 8 or query_head_dim % 8:
        raise ValueError("head exchanges require multiple equal head shards and positive capacity")
    return DcpAllToAll.from_exchange_group(exchange_group=group, device=device, max_batch_size=max_rows,
        total_heads=heads, head_dim=head_dim, query_head_dim=query_head_dim, stream_affine=False, ipc=ipc)


def _validate_subgroup_partition(control_ranks, per_rank_groups, label):
    """Validate that per-rank group tuples either all equal control_ranks or partition it cleanly."""
    normalized = tuple(tuple(g) for g in per_rank_groups)
    if all(g == control_ranks for g in normalized):
        return
    by_rank = dict(zip(control_ranks, normalized, strict=True))
    seen = set()
    covered = []
    for rk, grp in by_rank.items():
        if rk not in grp or len(set(grp)) != len(grp) or not set(grp).issubset(by_rank):
            raise ValueError(f"{label} requires the complete control group or a disjoint partition of it")
        if any(by_rank[member] != grp for member in grp):
            raise ValueError(f"{label} subgroup membership disagrees across ranks: {by_rank}")
        if grp not in seen:
            seen.add(grp)
            covered.extend(grp)
    if len(covered) != len(control_ranks) or set(covered) != set(control_ranks):
        raise ValueError(f"{label} subgroups do not partition {control_ranks}: {sorted(seen)}")


def _tuning_results(contributions, *, local_rank=None):
    """Forward finalist shards in rank order and select ordinary race winners (per subgroup when partitioned)."""
    races = {}
    for item in contributions:
        grp = getattr(item, 'ranks', None)
        grp_key = None if grp is None else tuple(grp)
        races.setdefault((item.key, grp_key), []).append(item)
    results = []
    for (key, grp_ranks) in sorted(races, key=lambda pair: (pair[0], () if pair[1] is None else pair[1])):
        if local_rank is not None and grp_ranks is not None and local_rank not in grp_ranks:
            continue
        members = races[(key, grp_ranks)]
        policy = getattr(members[0], "finalist_policy", None)
        if any(getattr(item, "finalist_policy", None) != policy for item in members):
            raise ValueError("sharded finalist policies differ across ranks")
        if policy is not None:
            results.extend(members)
        else:
            completed = [item for item in members if item.assignment is not None]
            if not completed:
                raise RuntimeError(f"no rank completed a candidate of tuning race {key!r}")
            results.append(min(completed, key=lambda item: (item.latency_us, item.candidate_index)))
    return tuple(results)


class CollectivePreparation:
    """Authorize matching collective declarations and synchronize kernel entry.

    Local compilation may complete at different times on each rank. This
    coordinator releases a collective only after all group members report the
    same declaration. When the session shards tuning, it also relays b12x's
    two exchanges: every rank's cached selections, which b12x reconciles in
    rank order, and candidate results. Ordinary races use the fastest result;
    finalist races retain every shard for b12x to consolidate. It is unused
    after graph handoff.
    """

    def __init__(self, group, *, timeout=timedelta(minutes=2)):
        if dist.get_backend(group) != "gloo":
            raise ValueError("collective preparation requires a Gloo control group")
        self.group = group
        self.ranks = tuple(dist.get_process_group_ranks(group))
        self.timeout = timeout
        hosts = [None] * len(self.ranks)
        dist.all_gather_object(hosts, host_identity(), group=group)
        # Each rank's host, in group order; ranks on one host share its CPUs and CUDA IPC.
        self.hosts = tuple(hosts)
        self.local_ranks = self.hosts.count(host_identity())
        self._authorized_subgroups = set()

    @property
    def spans_hosts(self):
        return len(set(self.hosts)) > 1

    def same_on_every_rank(self, value):
        values = [None] * len(self.ranks)
        dist.all_gather_object(values, value, group=self.group)
        return all(item == values[0] for item in values)

    def share_selections(self, cache):
        """Adopt rank zero's cached kernel selections on every rank.

        Ranks on other hosts keep their own tuning caches, and independent races choose
        different kernels for about a quarter of GLM's requests. Compiled forwards bind rank
        zero's scratch layouts, so every rank must run the same selections.
        """
        records = [cache.records if dist.get_rank() == self.ranks[0] else None]
        dist.broadcast_object_list(records, src=self.ranks[0], group=self.group)
        if dist.get_rank() != self.ranks[0]:
            # The session's agreed records, which b12x's own cross-rank reconciliation sets, take
            # precedence over the rank's file. Saving a newly tuned key reloads that file, so
            # replacing only the loaded records would restore the rank's own choices.
            cache._agreed_records = dict(records[0])

    def agree_selections(self, selections):
        """Fail before compilation when ranks selected different kernels for the same request."""
        local = {item["name"]: (item["component"], json.dumps(item["config"], sort_keys=True))
                 for item in selections}
        gathered = [None] * len(self.ranks)
        dist.all_gather_object(gathered, local, group=self.group)
        root = gathered[0]
        differing = sorted(name for other in gathered[1:] for name, value in other.items()
                           if name in root and root[name] != value)
        if differing:
            raise RuntimeError(f"{len(differing)} kernel selections differ from rank zero's, such as "
                               f"{differing[:3]}; preparing again adopts rank zero's tuning decisions")

    def __call__(self, progress):
        if progress.ready_cache is not None or progress.ready_tuning:
            raise ValueError("collective preparation does not shard tuning candidates")
        pending = tuple((item.key, item.ranks) for item in progress.ready_collectives)
        local = (pending, progress.ready_collective_tuning)
        states = [None] * len(self.ranks)
        dist.all_gather_object(states, local, group=self.group)
        if not all(item[0] or item[1] is not None for item in states):
            return None
        if all(item[1] is not None for item in states):
            values = tuple(item[1] for item in states)
            sig = lambda v: (getattr(v, 'key', None), getattr(v, 'step', None))
            if any(sig(item) != sig(values[0]) for item in values[1:]):
                raise RuntimeError(f"collective tuning steps differ across ranks: {values}")
            _validate_subgroup_partition(self.ranks, (item.ranks for item in values), "collective tuning")
            own_ranks = tuple(progress.ready_collective_tuning.ranks)
            if own_ranks == self.ranks:
                return values
            by_rank = dict(zip(self.ranks, values, strict=True))
            return tuple(by_rank[rk] for rk in own_ranks)
        states = [item[0] for item in states]
        keys_only = [tuple(k for k, _ in st) for st in states]
        if any(ks != keys_only[0] for ks in keys_only[1:]):
            raise RuntimeError(f"collective preparation declarations differ across ranks: {states}")
        _validate_subgroup_partition(self.ranks, (st[0][1] for st in states), "collective preparation")
        key = states[0][0][0]
        for st in states:
            grp = tuple(st[0][1])
            if grp != self.ranks:
                self._authorized_subgroups.add((key, grp))
        return key

    def prepare(self, session, requests, *, progress=None, autotune=None):
        """Drive a mixed local/collective job until every rank has finished.

        A finished rank must still exchange readiness while its peers compile
        or finish local work. Returning on local completion can strand peers in
        their next control-group exchange.
        """
        job = None
        state = None
        error = None
        authorization = {"collective_key": None}
        try:
            while True:
                try:
                    if job is None:
                        job = session.begin(requests, autotune=autotune)
                    if state is None or not state.done:
                        state = job.advance(**authorization)
                        if progress is not None:
                            progress(state)
                except Exception as exc:  # noqa: BLE001 - Every rank must receive preparation failures.
                    error = exc
                pending = () if state is None else tuple((item.key, item.ranks) for item in state.ready_collectives)
                local = (state is not None and state.done, pending,
                         None if error is None else f"{type(error).__name__}: {error}",
                         None if state is None else state.ready_cache, () if state is None else tuple(state.ready_tuning),
                         None if state is None else state.ready_collective_tuning)
                states = [None] * len(self.ranks)
                dist.all_gather_object(states, local, group=self.group)
                failures = [(rank, item[2]) for rank, item in zip(self.ranks, states, strict=True) if item[2] is not None]
                if failures:
                    raise RuntimeError(f"rank preparation failed: {failures}") from error
                if all(item[0] for item in states):
                    return job.result()
                if any(item[0] for item in states) and any(item[1] or item[3] is not None or item[4] or item[5] is not None
                                                        for item in states):
                    raise RuntimeError("a rank finished before its peer's collective declaration")
                authorization = {"collective_key": None}
                if all(item[5] is not None for item in states):
                    values = tuple(item[5] for item in states)
                    sig = lambda v: (getattr(v, 'key', None), getattr(v, 'step', None))
                    if any(sig(v) != sig(values[0]) for v in values[1:]):
                        raise RuntimeError(f"collective tuning steps differ across ranks: {values}")
                    _validate_subgroup_partition(self.ranks, (v.ranks for v in values), "collective tuning")
                    if all(tuple(v.ranks) == self.ranks for v in values):
                        authorization = {"collective_tuning": values}
                    else:
                        by_rank = dict(zip(self.ranks, values, strict=True))
                        own_ranks = tuple(state.ready_collective_tuning.ranks)
                        authorization = {"collective_tuning": tuple(by_rank[rk] for rk in own_ranks)}
                    continue
                if all(item[3] is not None for item in states):
                    # Each rank reconciles every rank's cached selections, rank zero's first.
                    authorization = {"cache": tuple(item[3] for item in states)}
                    continue
                if all(item[4] for item in states):
                    races = [sorted(contribution.key for contribution in item[4]) for item in states]
                    if any(keys != races[0] for keys in races[1:]):
                        reference = set(races[0])
                        counts = dict(zip(self.ranks, map(len, races), strict=True))
                        differences = {}
                        for rank, keys in zip(self.ranks[1:], races[1:], strict=True):
                            missing, extra = reference - set(keys), set(keys) - reference
                            if missing or extra:
                                differences[rank] = {"missing": len(missing), "extra": len(extra),
                                                     "examples": sorted(missing | extra)[:2]}
                        raise RuntimeError(f"tuning races differ across ranks: counts={counts}, differences={differences}")
                    all_contribs = [contribution for item in states for contribution in item[4]]
                    has_sub = any(getattr(c, 'ranks', None) is not None and tuple(c.ranks) != self.ranks for c in all_contribs)
                    own_rk = dist.get_rank() if (has_sub and dist.is_initialized()) else None
                    results = _tuning_results(all_contribs, local_rank=own_rk)
                    authorization = {"tuning": results[0] if len(results) == 1 else results}
                    continue
                ready = [item[1] for item in states]
                if all(ready):
                    keys_only = [tuple(k for k, _ in st) for st in ready]
                    if any(ks != keys_only[0] for ks in keys_only[1:]):
                        raise RuntimeError(f"collective preparation declarations differ across ranks: {ready}")
                    _validate_subgroup_partition(self.ranks, (st[0][1] for st in ready), "collective preparation")
                    key = ready[0][0][0]
                    for st in ready:
                        grp = tuple(st[0][1])
                        if grp != self.ranks:
                            self._authorized_subgroups.add((key, grp))
                    authorization = {"collective_key": key}
                elif all(item[1] or item[3] is not None or item[4] or item[5] is not None for item in states):
                    pending = {
                        rank: {
                            "collectives": item[1],
                            "cache": None if item[3] is None else tuple(item[3].records),
                            "tuning": tuple(contribution.key for contribution in item[4]),
                            "collective_tuning": None if item[5] is None else (item[5].key, item[5].step),
                        }
                        for rank, item in zip(self.ranks, states, strict=True)
                    }
                    raise RuntimeError(f"ranks reached incompatible preparation exchanges: {pending}")
        except BaseException as failure:
            try:
                if job is not None:
                    if state is not None and state.done:
                        job.result().close()
                    else:
                        job.close()
            except BaseException as cleanup:  # noqa: BLE001 - Preserve the distributed failure.
                failure.add_note(f"preparation cleanup failed: {cleanup!r}")
            raise

    def barrier(self, key, ranks):
        ranks = tuple(ranks)
        if ranks != self.ranks and (key, ranks) not in self._authorized_subgroups:
            raise ValueError(f"collective {key!r} does not span its control group")
        dist.monitored_barrier(group=self.group, timeout=self.timeout, wait_all_ranks=True)
