"""Expert routing counters for the ML5 MoE layers (ML5_ROUTE_STATS=<dir>).

Appended to moe.py by patch_ampere.py. Wraps `sigmoid_bias_routing`, counts
per layer how often each expert is picked and how much routing weight it gets,
and saves the counters every 2000 router calls (eager mode only).
"""

import os as _rs_os

if _rs_os.environ.get("ML5_ROUTE_STATS"):
    _rs_dir = _rs_os.environ["ML5_ROUTE_STATS"]
    _rs_orig = sigmoid_bias_routing
    _rs_layers: dict = {}
    _rs_calls = [0]

    def sigmoid_bias_routing(*args, **kwargs):  # noqa: F811
        weights, ids = _rs_orig(*args, **kwargs)
        biases = kwargs.get("router_biases")
        if biases is None:
            return weights, ids
        key = biases.data_ptr()
        num_experts = biases.shape[0]
        entry = _rs_layers.get(key)
        if entry is None:
            entry = _rs_layers[key] = (
                len(_rs_layers),
                torch.zeros(num_experts, dtype=torch.float64, device=ids.device),
                torch.zeros(num_experts, dtype=torch.float64, device=ids.device),
            )
        _, counts, mass = entry
        flat = ids.reshape(-1).long()
        valid = flat >= 0
        sel = flat.clamp(min=0)
        counts.index_add_(0, sel, valid.double())
        mass.index_add_(0, sel, weights.reshape(-1).double() * valid.double())
        _rs_calls[0] += 1
        if _rs_calls[0] % 2000 == 0:
            _rs_os.makedirs(_rs_dir, exist_ok=True)
            torch.save(
                {i: (c.cpu(), m.cpu()) for i, c, m in _rs_layers.values()},
                _rs_os.path.join(_rs_dir, f"route_{_rs_os.getpid()}.pt"),
            )
        return weights, ids

# REAP saliency (ML5_REAP_STATS=<dir>): for every MoE layer and expert, the
# sum over routed tokens of gate weight * L2 norm of that expert's own output,
# the routed-token count and the summed gate weight. A second expert pass per
# layer computes the per-expert outputs (each token copy routed to one expert
# with weight 1, the other slots padded with -1). Eager mode only.
if _rs_os.environ.get("ML5_REAP_STATS"):
    _rp_dir = _rs_os.environ["ML5_REAP_STATS"]
    _rp_routing = sigmoid_bias_routing
    _rp_override: list = [None]
    _rp_last: list = [None]
    _rp_layers: dict = {}
    _rp_calls = [0]

    def sigmoid_bias_routing(*args, **kwargs):  # noqa: F811
        if _rp_override[0] is not None:
            return _rp_override[0]
        result = _rp_routing(*args, **kwargs)
        _rp_last[0] = result
        return result

    _rp_init = MistralLatentMoE.__init__
    _rp_forward = MistralLatentMoE.forward

    def _rp_new_init(self, *args, **kwargs):
        _rp_init(self, *args, **kwargs)
        self._reap_prefix = kwargs.get("prefix", "")

    def _rp_new_forward(self, ffn_input, router_input, down_proj_input, *,
                        scatter=None, gather_routed=None):
        assert scatter is None and gather_routed is None, "REAP stats need TP1"
        _rp_last[0] = None
        out = _rp_forward(self, ffn_input, router_input, down_proj_input)
        last = _rp_last[0]
        if last is None:
            return out
        weights, ids = last
        with torch.no_grad():
            routed_input, _ = self.routed_expert_down_proj(down_proj_input)
            n, k = ids.shape
            num_experts = self.gate.weight.shape[0]
            rep = routed_input.repeat_interleave(k, dim=0)
            ov_ids = torch.full((n * k, k), -1, dtype=ids.dtype, device=ids.device)
            ov_ids[:, 0] = ids.reshape(-1)
            ov_w = torch.zeros((n * k, k), dtype=weights.dtype, device=weights.device)
            ov_w[:, 0] = 1.0
            logits = torch.zeros((n * k, num_experts), dtype=torch.float32,
                                 device=ids.device)
            _rp_override[0] = (ov_w, ov_ids)
            try:
                per = self.experts(rep, logits)
            finally:
                _rp_override[0] = None
            norms = per.float().norm(dim=-1)
            if _rs_os.environ.get("ML5_REAP_CHECK") and _rp_calls[0] < 200:
                router_logits, _ = self.gate(router_input)
                full = self.experts(routed_input, router_logits).float()
                recon = (per.float().view(n, k, -1) * weights.float()[..., None]).sum(1)
                err = (recon - full).norm() / full.norm().clamp(min=1e-9)
                print(f"REAP check call {_rp_calls[0]} n={n} rel_err={err.item():.4f}",
                      flush=True)
            flat = ids.reshape(-1).long()
            valid = (flat >= 0).double()
            sel = flat.clamp(min=0)
            g = weights.reshape(-1).double() * valid
            entry = _rp_layers.get(id(self))
            if entry is None:
                z = lambda: torch.zeros(num_experts, dtype=torch.float64,
                                        device=ids.device)
                entry = _rp_layers[id(self)] = (
                    len(_rp_layers), self._reap_prefix, z(), z(), z(), z())
            _, _, sal, cnt, gsum, nsum = entry
            sal.index_add_(0, sel, g * norms.double())
            cnt.index_add_(0, sel, valid)
            gsum.index_add_(0, sel, g)
            nsum.index_add_(0, sel, norms.double() * valid)
        _rp_calls[0] += 1
        save = _rs_os.path.join(_rp_dir, "SAVE")
        if _rp_calls[0] % 1000 == 0 or _rs_os.path.exists(save):
            if _rs_os.path.exists(save):
                _rs_os.remove(save)
            _rs_os.makedirs(_rp_dir, exist_ok=True)
            torch.save(
                {i: {"prefix": p, "saliency_sum": s.cpu(), "count": c.cpu(),
                     "gate_sum": gs.cpu(), "norm_sum": ns.cpu()}
                 for i, p, s, c, gs, ns in _rp_layers.values()},
                _rs_os.path.join(_rp_dir, f"reap_{_rs_os.getpid()}.pt"),
            )
        reset = _rs_os.path.join(_rp_dir, "RESET")
        if _rs_os.path.exists(reset):
            for entry in _rp_layers.values():
                for acc in entry[2:]:
                    acc.zero_()
            _rs_os.remove(reset)
        return out

    MistralLatentMoE.__init__ = _rp_new_init
    MistralLatentMoE.forward = _rp_new_forward
