"""Expert offloading at batch 1: every expert in host memory, an LRU cache of experts on the GPU (Eliseev & Mazur 2023).

After a layer's router runs, the host copies the picked experts that are not in the layer's GPU slots (evicting the
least recently used); the MoE kernels read the slot stack with slot numbers for expert ids, so the output is
bit-identical to the resident engine. The decode step's graph is cut after every router. Prefill copies a whole layer's
experts into a staging buffer on the GPU (StagedExperts).
"""

import contextlib
import dataclasses
from collections import OrderedDict
from dataclasses import dataclass
from functools import partial

import torch
from safetensors import safe_open
from torch import Tensor

from nano_inkling.host_experts import GB, HostExperts, PageLocked
from nano_inkling.model import PackedExperts
from nano_inkling.weights import E2M1_VALUES, MXFP8Weight, NVFP4Weight, _num_layers, _read_expert

ExpertWeight = NVFP4Weight | MXFP8Weight

# Host copies start on 512-byte boundaries.
HOST_ALIGN = 512
# Halvings of plan_slots' search for the largest per-layer slot count that fits the budget.
BISECTION_STEPS = 60
EMPTY = -1  # slot table entry of an expert that is not on the GPU


@dataclass(frozen=True)
class OffloadConfig:
    budget_gb: float = 4.0  # GB of GPU memory for expert slots
    fraction: float | None = None  # instead of budget_gb: this fraction of each layer's experts


def weight_fields(w: ExpertWeight) -> list[str]:
    if isinstance(w, NVFP4Weight):
        return ["packed", "block_scale", "global_scale"]
    return ["data", "block_scale"]


def empty_stack(w: ExpertWeight, n_experts: int, device) -> ExpertWeight:
    tensors = {}
    for name in weight_fields(w):
        t = getattr(w, name)
        tensors[name] = torch.empty((n_experts, *t.shape[1:]), dtype=t.dtype, device=device)
    return dataclasses.replace(w, **tensors)


def _page_locked_copies(tensors: list[Tensor]) -> tuple[list[Tensor], PageLocked]:
    sizes = [-(-t.nbytes // HOST_ALIGN) * HOST_ALIGN for t in tensors]
    memory = PageLocked(sum(sizes))
    copies, offset = [], 0
    for t, size in zip(tensors, sizes):
        copy = memory.buf[offset : offset + t.nbytes].view(t.dtype).view(t.shape)
        copy.copy_(t)
        copies.append(copy)
        offset += size
    assert copies[0].is_pinned(), "registered memory should count as pinned (else copies are synchronous)"
    return copies, memory


def load_host_experts(ckpt, device) -> tuple[dict[int, dict[str, ExpertWeight]], list[PageLocked]]:
    host, buffers = {}, []
    with safe_open(str(ckpt), framework="pt") as f:
        for layer in range(_num_layers(f)):
            host[layer] = {}
            for which, name in (("gate_up", "w13"), ("down", "w2")):
                w = _read_expert(f, layer, name, deinterleave=True, device=device, tiled=True)
                fields = weight_fields(w)
                copies, memory = _page_locked_copies([getattr(w, field) for field in fields])
                host[layer][which] = dataclasses.replace(w, **dict(zip(fields, copies)))
                buffers.append(memory)
                del w
    torch.cuda.empty_cache()
    return host, buffers


def plan_slots(n_experts: int, top_k: int, bytes_per_expert: list[float], budget: float) -> list[int]:
    """Slots per layer: clamp(floor(t), top_k, n_experts) for the largest t within the budget."""

    def slots(t: float) -> list[int]:
        return [min(n_experts, max(top_k, int(t))) for _ in bytes_per_expert]

    def cost(t: float) -> float:
        return sum(n * b for n, b in zip(slots(t), bytes_per_expert))

    if cost(0) > budget:
        raise ValueError(f"budget {budget / GB:.2f} GB < {cost(0) / GB:.2f} GB (top_k slots for every layer)")
    lo, hi = 0.0, float(n_experts)
    if cost(hi) <= budget:
        return slots(hi)
    for _ in range(BISECTION_STEPS):
        mid = (lo + hi) / 2
        if cost(mid) <= budget:
            lo = mid
        else:
            hi = mid
    return slots(lo)


class StagedExperts(PackedExperts):
    def __init__(self, offload: "ExpertOffload", layer: int, which: str):
        self.offload, self.layer, self.which = offload, layer, which
        self.nvfp4 = isinstance(offload.host[layer][which], NVFP4Weight)
        self.device = offload.device
        self.lut = E2M1_VALUES.to(self.device)

    @property
    def w(self) -> ExpertWeight:
        return self.offload.staged_weights(self.layer, self.which)


class ExpertOffload(HostExperts):
    def __init__(self, eng, ckpt, cfg: OffloadConfig):
        self.eng, self.device = eng, eng.device
        self.n_experts, self.top_k = eng.cfg.n_experts, eng.cfg.top_k
        self.host, self._host_buffers = load_host_experts(ckpt, self.device)
        self.n_layers = len(self.host)
        # Layers whose experts have the same format and shapes share one stack of slots.
        self.group = [tuple((type(w).__name__, tuple(tuple(getattr(w, f).shape) for f in weight_fields(w)))
                            for w in self.host[layer].values()) for layer in range(self.n_layers)]
        self.bytes_per_expert = [sum(getattr(w, f).nbytes for w in self.host[layer].values() for f in weight_fields(w))
                                 / self.n_experts for layer in range(self.n_layers)]
        self.copy_stream = torch.cuda.Stream(self.device)
        self.staging: dict = {}  # (which, group) -> a GPU copy of one layer's experts
        self.staged: dict = {}  # which -> the layer whose experts are in staging
        self.configure(cfg)

    def experts_for_model(self, layer: int) -> tuple[StagedExperts, StagedExperts]:
        return StagedExperts(self, layer, "gate_up"), StagedExperts(self, layer, "down")

    def configure(self, cfg: OffloadConfig) -> None:
        torch.cuda.synchronize()
        self.cfg, self.decode_graphs = cfg, None
        self.pool = self.pool_w = self.pool_px = None
        torch.cuda.empty_cache()
        if cfg.fraction is not None:
            n = min(self.n_experts, max(self.top_k, int(cfg.fraction * self.n_experts)))
            self.slots = [n] * self.n_layers
        else:
            self.slots = plan_slots(self.n_experts, self.top_k, self.bytes_per_expert, cfg.budget_gb * GB)

        # Each layer owns slots first_slot[l] .. first_slot[l] + slots[l] - 1 of its group's stack.
        self.first_slot, group_size = [], {}
        for layer in range(self.n_layers):
            group = self.group[layer]
            self.first_slot.append(group_size.get(group, 0))
            group_size[group] = self.first_slot[layer] + self.slots[layer]
        self.pool = {}
        for group, n in group_size.items():
            example = self.host[self.group.index(group)]
            self.pool[group] = {which: empty_stack(w, n, self.device) for which, w in example.items()}
        packed = {group: {which: PackedExperts(w) for which, w in stacks.items()}
                  for group, stacks in self.pool.items()}
        self.pool_w = [self.pool[group] for group in self.group]
        self.pool_px = [packed[group] for group in self.group]
        self.pool_gb = sum(n * self.bytes_per_expert[self.group.index(group)] for group, n in group_size.items()) / GB

        # table[l, e]: the slot of expert e of layer l, or EMPTY.
        shape = (self.n_layers, self.n_experts)
        self.table = torch.full(shape, EMPTY, dtype=torch.int32, device=self.device)
        self.table_host = torch.full(shape, EMPTY, dtype=torch.int32).pin_memory()
        self.route_out = torch.zeros(self.top_k, dtype=torch.int32, device=self.device)
        self.route_host = torch.zeros(self.top_k, dtype=torch.int32).pin_memory()
        self.reset()

    def reset(self) -> None:
        torch.cuda.synchronize()
        self.lru = [OrderedDict() for _ in range(self.n_layers)]  # expert -> slot, least recent first
        # free slots, popped lowest first
        self.free = [list(range(self.first_slot[l] + self.slots[l] - 1, self.first_slot[l] - 1, -1))
                     for l in range(self.n_layers)]
        self.table_host.fill_(EMPTY)
        self.table.fill_(EMPTY)
        self.copied_at: dict[tuple[int, int], int] = {}  # (layer, expert) -> its copy batch
        self.events: dict[int, torch.cuda.Event] = {}  # copy batch -> its end on copy_stream
        self.batch_no = 0  # copy batches queued
        self.waited = 0  # the compute stream has waited for batches up to this one
        self.reset_stats()

    def reset_stats(self) -> None:
        self.stats = dict(accesses=0, hits=0, demand_bytes=0.0, demand_copies=0)

    def moe(self, layer: int, x: Tensor, moe_path: str | None = None) -> Tensor:
        assert x.shape[0] == 1, "expert offloading runs at batch 1"
        idx, top_w = self.route(layer, x)
        self.route_out.copy_(idx.view(-1))
        if self.capturing is not None:
            self.capturing.cut(partial(self._demand, layer))  # the host's work between the graphs
        else:
            self._demand(layer)
        slots = self.table[layer].index_select(0, idx.view(-1)).view(idx.shape)
        experts = self.pool_px[layer]
        return self.run_gpu_experts(x, slots, top_w, experts["gate_up"], experts["down"], moe_path)

    def _demand(self, layer: int) -> None:
        self.route_host.copy_(self.route_out, non_blocking=True)
        torch.cuda.current_stream().synchronize()  # the one host sync per layer of this mode
        routed = self.route_host.tolist()
        self.stats["accesses"] += len(routed)
        self.stats["hits"] += sum(e in self.lru[layer] for e in routed)
        self._fetch(layer, routed)
        # The GPU waits only for copies still in flight (the newest batch covers the older ones).
        newest = max(self.copied_at.get((layer, e), 0) for e in routed)
        if newest > self.waited:
            torch.cuda.current_stream().wait_event(self.events[newest])
            self.waited = newest
            self.events = {b: ev for b, ev in self.events.items() if b > newest}

    def _fetch(self, layer: int, experts: list[int]) -> None:
        """Give every expert a slot (least recently used out first); copy in the missing ones."""
        lru, missing = self.lru[layer], []
        for e in experts:
            if e in lru:
                lru.move_to_end(e)
                continue
            slot = self._take_slot(layer, keep=experts)
            lru[e] = slot
            self.table_host[layer, e] = slot
            missing.append((e, slot))
        if missing:
            self._copy_in(layer, missing)

    def _take_slot(self, layer: int, keep: list[int]) -> int:
        if self.free[layer]:
            return self.free[layer].pop()
        lru = self.lru[layer]
        victim = next(e for e in lru if e not in keep)
        slot = lru.pop(victim)
        self.table_host[layer, victim] = EMPTY
        self.copied_at.pop((layer, victim), None)
        return slot

    def _copy_in(self, layer: int, missing: list[tuple[int, int]]) -> None:
        self.batch_no += 1
        with torch.cuda.stream(self.copy_stream):
            for e, slot in missing:
                for which, stack in self.pool_w[layer].items():
                    host = self.host[layer][which]
                    for field in weight_fields(host):
                        getattr(stack, field)[slot].copy_(getattr(host, field)[e], non_blocking=True)
                self.copied_at[(layer, e)] = self.batch_no
            done = torch.cuda.Event()
            done.record(self.copy_stream)
        self.events[self.batch_no] = done
        # on the compute stream: every later kernel sees the new table
        self.table[layer].copy_(self.table_host[layer], non_blocking=True)
        self.stats["demand_bytes"] += len(missing) * self.bytes_per_expert[layer]
        self.stats["demand_copies"] += len(missing)

    def step(self, n_rows: int) -> Tensor:
        assert n_rows == 1, "expert offloading runs at batch 1"
        if not self.eng.ops.graphs:
            return self.eng.step_fn(n_rows)
        if self.decode_graphs is None:
            self.decode_graphs, self.logits = self.capture_decode_step()
            torch.cuda.empty_cache()
            self.reset()  # the cache starts cold
        self.decode_graphs.replay()
        return self.logits

    def staged_weights(self, layer: int, which: str) -> ExpertWeight:
        group = self.group[layer]
        if (which, group) not in self.staging:
            self.staging = {key: w for key, w in self.staging.items() if key[1] == group}
            self.staging[(which, group)] = empty_stack(self.host[layer][which], self.n_experts, self.device)
            self.staged.pop(which, None)
        staging = self.staging[(which, group)]
        if self.staged.get(which) != layer:
            # on the compute stream: the previous layer's kernels finish reading first
            host = self.host[layer][which]
            for field in weight_fields(host):
                getattr(staging, field).copy_(getattr(host, field), non_blocking=True)
            self.staged[which] = layer
        return staging

    @contextlib.contextmanager
    def prefill_session(self):
        try:
            yield
        finally:
            self.release_staging()

    def release_staging(self) -> None:
        self.staging, self.staged = {}, {}
        torch.cuda.empty_cache()

    def close(self) -> None:
        torch.cuda.synchronize()
        self.decode_graphs = self.logits = None
        self.pool = self.pool_w = self.pool_px = None
        self.release_staging()

    def report(self) -> dict:
        s = self.stats
        return {"pool_GB": round(self.pool_gb, 3), "slots_per_layer": self.slots,
                "host_GB": round(sum(self.bytes_per_expert) * self.n_experts / GB, 3),
                "hit_rate": s["hits"] / max(1, s["accesses"]), **s}
