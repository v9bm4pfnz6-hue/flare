# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Sharded Kimi K3/K3.1 DSpark draft: Qwen3 sliding-window layers, context projections and the Markov head."""

from dataclasses import dataclass

import torch

from ignition.components.weights import DirectWeightLoader, MLPWeights
from ignition.preparation.checkpoint import inspect_indexed_checkpoint


@dataclass(frozen=True)
class DraftLayerWeights:
    qkv: object
    output: object
    query_norm: torch.Tensor
    key_norm: torch.Tensor
    input_norm: torch.Tensor
    post_attention_norm: torch.Tensor
    mlp: MLPWeights


@dataclass(frozen=True)
class DraftWeights:
    """One rank's draft weights.

    ``projection`` holds this rank's rows of the auxiliary-state combination, gathered across ranks;
    ``context_kv`` stacks every layer's key and value rows, so accepted target states reach all draft
    caches through one projection. Attention heads are partitioned by complete GQA groups so non-divisible
    tensor-parallel sizes (such as TP9 on 96 Q / 16 KV heads) keep exact GQA head ratios on every rank
    with zero-padded tail ranks contributing exact zero to the all-reduce. The embedding is column-sharded
    like the target's. The output head is the target's when omitted or identical, or quantized separately
    when ``draft_head_quantization`` is set. In FP8 Markov mode both ``markov_w1`` and ``markov_w2`` are
    replicated row-scaled E4M3 tables to score the full vocabulary locally without collective traffic.
    """

    projection: object
    hidden_norm: torch.Tensor
    context_kv: object
    norm: torch.Tensor
    embedding: torch.Tensor
    head: object | None
    markov_embedding: object
    markov_head: object
    layers: tuple[DraftLayerWeights, ...]

    @classmethod
    def load(cls, snapshot, config, device, shard, *, target_head, progress=None, online_mxfp8=False,
             target_embedding=None, draft_head_quantization=None, markov_head_quantization=None):
        from ignition.components.weights import quantize_bf16_linear_as_mxfp8

        mxfp8_rows = lambda weight: quantize_bf16_linear_as_mxfp8(weight, retain_scale_rows=False)
        stored = mxfp8_rows if online_mxfp8 else lambda weight: weight
        # The Kimi K3.1 draft body MXFP8 conversion includes both uses of the draft K/V weights.
        convert_qkv = config.dsa is not None and online_mxfp8
        d = config.draft
        d.validate_shard(shard)
        c, hidden = d.text, config.hidden
        # Partition by complete GQA groups so every rank keeps heads_q / heads_kv == group_size.
        group_size = d.heads // d.kv_heads
        kv_h0, kv_h1 = shard.padded_partition(d.kv_heads)
        q_h0, q_h1 = kv_h0 * group_size, kv_h1 * group_size
        q_rows = (q_h0 * d.head_dim, q_h1 * d.head_dim)
        kv_rows = (kv_h0 * d.head_dim, kv_h1 * d.head_dim)
        intermediate = shard.padded_partition(c["intermediate_size"], alignment=32)
        vocabulary = shard.padded_partition(config.vocabulary, alignment=64)
        hidden_cols = shard.padded_partition(hidden, alignment=64)
        manifest = inspect_indexed_checkpoint(snapshot)
        layers, context = [], []
        with DirectWeightLoader(manifest, device, progress=progress, progress_label="Load draft weights") as loader:
            def matrix(name, rows=None, columns=None):
                value = loader.load_padded_tensor(name + ".weight", rows=rows, columns=columns)
                if value.dtype != torch.bfloat16 or value.ndim != 2:
                    raise ValueError(f"Kimi K3 DSpark requires BF16 matrices: {name}")
                return value

            projection = matrix("fc", rows=hidden_cols)
            if projection.shape[1] != len(d.auxiliary_layers) * hidden:
                raise ValueError("DSpark fc must combine one hidden state per auxiliary layer")
            projection = stored(projection)
            hidden_norm, norm = loader.load_tensors(("hidden_norm.weight", "norm.weight"))
            for index in range(d.layers):
                prefix = f"layers.{index}"
                key = matrix(prefix + ".self_attn.k_proj", rows=kv_rows)
                value = matrix(prefix + ".self_attn.v_proj", rows=kv_rows)
                qkv = torch.cat((matrix(prefix + ".self_attn.q_proj", rows=q_rows), key, value))
                if convert_qkv:
                    qkv = mxfp8_rows(qkv)
                context.extend((key, value))
                output = stored(matrix(prefix + ".self_attn.o_proj", columns=q_rows))
                query_norm, key_norm, input_norm, post_norm = loader.load_tensors(tuple(prefix + name for name in
                    (".self_attn.q_norm.weight", ".self_attn.k_norm.weight", ".input_layernorm.weight",
                     ".post_attention_layernorm.weight")))
                mlp = MLPWeights(stored(torch.cat([matrix(prefix + ".mlp." + name, rows=intermediate)
                                                   for name in ("gate_proj", "up_proj")])),
                                 stored(matrix(prefix + ".mlp.down_proj", columns=intermediate)))
                layers.append(DraftLayerWeights(qkv, output, query_norm, key_norm, input_norm, post_norm, mlp))
            context_kv = torch.cat(context)
            context.clear()
            if convert_qkv:
                context_kv = mxfp8_rows(context_kv)
            if target_embedding is None or "embed_tokens.weight" in manifest.tensors:
                embedding = matrix("embed_tokens", columns=hidden_cols)
            else:
                embedding = target_embedding
            if (embedding is None or embedding.dtype != torch.bfloat16
                    or embedding.shape != (config.vocabulary, hidden_cols[1] - hidden_cols[0])):
                raise ValueError("DSpark requires a BF16 embedding shard from the draft or target checkpoint")
            head = target_head
            if target_embedding is None or "lm_head.weight" in manifest.tensors:
                head = matrix("lm_head", rows=vocabulary)
            if (head is None or head.dtype != torch.bfloat16
                    or head.shape != (vocabulary[1] - vocabulary[0], hidden)):
                raise ValueError("DSpark requires a BF16 vocabulary head shard from the draft or target checkpoint")
            if draft_head_quantization is None:
                head = None if head is target_head or torch.equal(head, target_head) else head
            else:
                from ignition.components.vocabulary import mxfp8_draft_head, nvfp4_draft_head

                head = {"mxfp8": mxfp8_draft_head, "nvfp4": nvfp4_draft_head}[draft_head_quantization](head)
            replicate = markov_head_quantization == "fp8"
            markov_embedding = matrix("markov_head.markov_w1")
            markov_head = matrix("markov_head.markov_w2", rows=None if replicate else vocabulary)
            if markov_embedding.shape[1] != d.markov_rank or markov_head.shape[1] != d.markov_rank:
                raise ValueError("DSpark Markov projections disagree with markov_rank")
            if replicate:
                from ignition.components.markov_sampling import fp8_markov_head

                markov_embedding = fp8_markov_head(markov_embedding)
                markov_head = fp8_markov_head(markov_head)
        return cls(projection, hidden_norm, context_kv, norm, embedding, head, markov_embedding,
                   markov_head, tuple(layers))
