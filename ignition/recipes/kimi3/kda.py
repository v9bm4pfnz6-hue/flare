# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Kimi K3 KDA with fused input projections and a full-rank output gate."""

import torch
from b12x.sequence import gdn_decode, kda_prefill, short_conv

from ignition.components.gated_norm import PreparedGatedRMSNorm
from ignition.components.recurrent import prepare_sequence_binding
from ignition.components.kda_speculation import _record, _record_fused, register_recording
from ignition.preparation.tuning import register_finalizer

from .projections import prepare_projection


class PreparedKDA:
    """`fused_verify` runs a recording verify layer's convolution, recurrence and output norm as one
    b12x launch, bit-identical to the three launches (gated output, records, convolution and
    recurrent state); a geometry the fused kernel refuses keeps the three launches."""

    def __init__(self, weights, source, state, metadata, *, mode, eps, session, name, workspace, buffers, records=None,
                 allocator=None, fused_verify=False, dual_wave=False, out_pad_rows=0):
        mode = "decode" if mode == "verify" else mode
        self.records, self.state, self.metadata = records, state, metadata
        tokens, hidden = source.shape
        heads, width = state.recurrent.shape[1], state.recurrent.shape[1] * 128
        device = source.device

        def buffer(key, channels):
            if key not in buffers or buffers[key].shape[0] < tokens:
                buffers[key] = (torch.zeros((tokens, channels), dtype=torch.bfloat16, device=device) if allocator is None
                                else allocator.zeros((tokens, channels), torch.bfloat16))
            return buffers[key][:tokens]

        self.forget = buffer("forget_input", 128)
        raw_g = buffer("raw_g", width)
        mixed = buffer("mixed", 3 * width)
        recurrence, gated = buffer("recurrence", width), buffer("gated", width)
        columns = (4 * width + 128 + heads + 7) // 8 * 8
        self.input = buffer("input", columns)
        qkv, self.forget_source, gate, beta, _ = self.input.split(
            (3 * width, 128, width, heads, columns - 4 * width - 128 - heads), dim=-1)
        self.dual_wave = bool(dual_wave and mode == 'prefill' and tokens % 2 == 0)
        if self.dual_wave:
            half = tokens // 2
            pad_r = max(half, int(out_pad_rows))
            for k_pad in ('output_w0', 'output_w1'):
                if k_pad not in buffers or buffers[k_pad].shape[0] < pad_r:
                    buffers[k_pad] = (torch.zeros((pad_r, hidden), dtype=torch.bfloat16, device=device) if allocator is None
                                      else allocator.zeros((pad_r, hidden), torch.bfloat16))
            self.out_pads = (buffers['output_w0'][:pad_r], buffers['output_w1'][:pad_r])
            self.half = half
            self.projections = {}
            self.half_projections = (
                {key: prepare_projection(x, weights[key], y, session=session,
                    name=f'{name}.{key}.w0', workspace=workspace) for key, x, y in (
                        ('input', source[:half], self.input[:half]),
                        ('forget', self.forget[:half], raw_g[:half]),
                        ('output', gated[:half], self.out_pads[0][:half]))},
                {key: prepare_projection(x, weights[key], y, session=session,
                    name=f'{name}.{key}.w1', workspace=workspace) for key, x, y in (
                        ('input', source[half:], self.input[half:]),
                        ('forget', self.forget[half:], raw_g[half:]),
                        ('output', gated[half:], self.out_pads[1][:half]))},
            )
        else:
            out_buf = buffer("output", hidden)
            self.output_buffer = out_buf
            self.projections = {key: prepare_projection(x, weights[key], y, session=session,
                name=name + "." + key, workspace=workspace) for key, x, y in (
                    ("input", source, self.input), ("forget", self.forget, raw_g),
                    ("output", gated, out_buf))}
        sequences = metadata.query_start_loc.numel() - 1
        conv_args = dict(x=qkv, conv_weight=weights["convolution"], query_start_loc=metadata.query_start_loc,
            state_slot_ids=metadata.convolution_slots, state_is_fresh=metadata.fresh,
            num_accepted_tokens=metadata.accepted_tokens, num_seqs=metadata.num_seqs, num_tokens=metadata.num_tokens,
            conv_state=state.convolution, out=mixed)
        caps = short_conv.Caps(device=device, mode=mode, channels=3 * width, kernel_size=4,
            max_tokens=tokens, max_seqs=sequences, max_state_slots=state.convolution.shape[0],
            max_speculative_tokens=state.convolution.shape[-1] - 3)
        plan = short_conv.plan(caps, invocation=short_conv.invocation_from_tensors(**conv_args))
        prepare_sequence_binding(plan, conv_args, session=session, name=name + ".conv", mode=mode,
            public_bind=short_conv.bind, bind_plan=True, workspace=workspace,
            set_binding=lambda binding: setattr(self, "convolution", binding))
        recurrent = state.recurrent if records is None else state.recurrent[:records[0].shape[0]]
        common = dict(raw_g=raw_g.view(tokens, heads, 128), raw_beta=beta, A_log=weights["A_log"],
            dt_bias=weights["dt_bias"].view(heads, 128), recurrent_state=recurrent,
            num_seqs=metadata.num_seqs, num_tokens=metadata.num_tokens,
            output=(gated if mode == "decode" else recurrence).view(tokens, heads, 128))
        self.options, self.mode = {"lower_bound": -5.0}, mode
        if mode == "decode":
            self.options["eps"] = eps
            caps = gdn_decode.Caps(device=device, max_tokens=tokens, max_seqs=sequences,
                max_state_slots=recurrent.shape[0], key_heads=heads, value_heads=heads,
                state_index_columns=metadata.state_indices.shape[1], gate_activation="sigmoid", null_state_index=0,
                recover_speculative_state=records is not None)
            args = dict(common, mixed_qkv=mixed, z=gate.view(tokens, heads, 128), norm_weight=weights["norm"],
                query_start_loc=metadata.query_start_loc, num_accepted_tokens=metadata.accepted_tokens,
                state_indices=metadata.state_indices)
            if records is not None:
                args.update(correction_cache=records[0], kg_cache=records[1])
                self.handle = register_recording(self)
                self.reads = [mixed, raw_g, beta, gate, recurrent, metadata.query_start_loc,
                              metadata.state_indices, metadata.num_seqs, metadata.num_tokens]
            plan = gdn_decode.plan(caps, invocation=gdn_decode.invocation_from_tensors(caps, **args))
            bind, method = gdn_decode.bind_kda, "bind_kda"
        else:
            caps = kda_prefill.Caps(device=device, max_tokens=tokens, max_seqs=sequences,
                max_state_slots=state.recurrent.shape[0], heads=heads, null_state_index=0)
            q, k, v = (x.view(tokens, heads, 128) for x in mixed.split(width, dim=-1))
            args = dict(common, q=q, k=k, v=v, cu_seqlens=metadata.query_start_loc,
                initial_state_indices=metadata.initial_state_indices, final_state_indices=metadata.final_state_indices,
                checkpoint_state_indices=metadata.checkpoint_state_indices, checkpoint_offsets=metadata.checkpoint_offsets)
            plan = kda_prefill.plan(caps, invocation=kda_prefill.invocation_from_tensors(**args))
            bind, method = kda_prefill.bind, "bind"
            self.norm = PreparedGatedRMSNorm(recurrence.view(tokens, heads, 128), gate.view(tokens, heads, 128),
                weights["norm"], gated.view(tokens, heads, 128), metadata.num_tokens, eps=eps)
        self.plan = plan
        prepare_sequence_binding(plan, args, session=session, name=name + ".recurrence", mode=mode,
            public_bind=bind, bind_method=method, workspace=workspace, run_options=self.options,
            set_binding=lambda binding: setattr(self, "recurrence", binding))
        self.gated = gated
        self.fused = None
        if records is not None and fused_verify:
            self.fused_reads = [self.input, raw_g, recurrent, weights["convolution"], metadata.query_start_loc,
                                metadata.state_indices, metadata.convolution_slots, metadata.fresh,
                                metadata.accepted_tokens, metadata.num_seqs, metadata.num_tokens]
            register_finalizer(session, self._prepare_fused, workspace=workspace)

    def _prepare_fused(self):
        """After both bindings exist: prepare the one-launch verify, or keep the three launches."""
        try:
            self.fused = gdn_decode.prepare_kda_fused_verify(self.recurrence, self.convolution)
        except ValueError as error:  # geometry the fused kernel does not cover (e.g. tuned block_v=16)
            import warnings

            warnings.warn(f"KDA fused verify disabled for this layer: {error}", stacklevel=2)
            self.fused = None

    def run_in_half(self, wave: int, source_half):
        hp = self.half_projections[wave]
        sl = slice(0, self.half) if wave == 0 else slice(self.half, 2 * self.half)
        hp['input'](source_half)
        self.forget[sl].copy_(self.forget_source[sl])
        hp['forget'](self.forget[sl])

    def run_core(self):
        short_conv.run(self.convolution)
        kda_prefill.run(self.recurrence, **self.options)
        self.norm()

    def run_out_half(self, wave: int):
        sl = slice(0, self.half) if wave == 0 else slice(self.half, 2 * self.half)
        return self.half_projections[wave]['output'](self.gated[sl])

    def __call__(self, source):
        return self.projections["output"](self.pre_output(source))

    def pre_output(self, source):
        p = self.projections
        p["input"](source)
        self.forget.copy_(self.forget_source)
        p["forget"](self.forget)
        fused = self.fused
        if fused is not None and (fused.binding is not self.recurrence or fused.conv is not self.convolution):
            self._prepare_fused()  # bindings were replaced after preparation (context plans)
            fused = self.fused
        if fused is not None:
            _record_fused(self.fused_reads, self.gated, *self.records, self.state.convolution, self.handle)
            return self.gated
        short_conv.run(self.convolution)
        if self.records is not None:
            _record(self.reads, self.gated, *self.records, self.handle)
        elif self.mode == "decode":
            gdn_decode.run_kda(self.recurrence, **self.options)
        else:
            kda_prefill.run(self.recurrence, **self.options)
            self.norm()
        return self.gated
