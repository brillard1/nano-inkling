"""What the two host-expert backends share (offload.ExpertOffload: an LRU cache of experts on the GPU;
cpu_experts.CpuExperts: the experts not on the GPU run on the CPU). Both stop the GPU's decode step where the host has
work to do, so the step is captured as a chain of CUDA graphs with host work between them (GraphSegments).
"""

import gc
import mmap
from typing import Callable

import torch
from torch import Tensor

from nano_inkling.kernels import moe as moe_kernels
from nano_inkling.model import PackedExperts, experts_torch, route_torch

GB = 1e9
# Eager decode steps before a capture: the first compiles and allocates, the second runs as captured.
WARMUP_STEPS = 2


class GraphSegments:
    """A step captured as several CUDA graphs, cut wherever the host must work in between.

    During the capture, cut(work) ends the current graph and starts the next one. replay() runs graph 0, then work 0,
    then graph 1, and so on; the last graph has no work after it.
    """

    def __init__(self, pool=None):
        self.pool = pool if pool is not None else torch.cuda.graph_pool_handle()
        self.graphs: list[torch.cuda.CUDAGraph] = []
        self.host_work: list[Callable[[], None] | None] = []

    def begin(self) -> None:
        graph = torch.cuda.CUDAGraph()
        graph.capture_begin(pool=self.pool)
        self.graphs.append(graph)

    def cut(self, work: Callable[[], None]) -> None:
        self.graphs[-1].capture_end()
        self.host_work.append(work)
        self.begin()

    def end(self) -> None:
        self.graphs[-1].capture_end()
        self.host_work.append(None)

    def replay(self) -> None:
        for graph, work in zip(self.graphs, self.host_work):
            graph.replay()
            if work is not None:
                work()


class HostExperts:
    embed_host: Tensor | None = None  # the embedding table, when it is kept in host memory
    runs_prefill_moe = False  # prefill_moe() runs the MoE of prefill chunks
    prefill_by_decode = False  # prefill token by token through the decode step
    prefill_chunk: int | None = None  # prompt tokens per prefill chunk (None: the engine's default)

    capturing: GraphSegments | None = None  # the graphs being captured, if a capture is running
    decode_graphs: GraphSegments | None = None  # the decode step, captured
    logits: Tensor | None = None  # its output
    _side_stream: torch.cuda.Stream | None = None

    def route(self, layer: int, x: Tensor) -> tuple[Tensor, Tensor]:
        w = self.eng.model.layers[layer]
        if self.eng.ops.moe_kernel:
            return moe_kernels.route(x, w.router, w.router_bias)
        return route_torch(x, w.router, w.router_bias, self.eng.cfg)

    def run_gpu_experts(self, x: Tensor, slots: Tensor, weights: Tensor, gate_up: PackedExperts,
                        down: PackedExperts, path: str | None) -> Tensor:
        if self.eng.ops.moe_kernel:
            return moe_kernels.expert_forward(x, slots, weights, gate_up.w, down.w, path=path)
        return experts_torch(x, slots, weights, gate_up, down, self.eng.cfg)

    def drop_graphs(self) -> None:
        self.decode_graphs = None

    def side_stream(self) -> torch.cuda.Stream:
        if self._side_stream is None:
            self._side_stream = torch.cuda.Stream()
        self._side_stream.wait_stream(torch.cuda.current_stream())
        return self._side_stream

    def capture_graphs(self, fn, pool=None) -> tuple[Tensor, GraphSegments]:
        graphs, stream = GraphSegments(pool), self.side_stream()
        self.capturing = graphs
        try:
            with torch.cuda.stream(stream):
                graphs.begin()
                out = fn()
                graphs.end()
        finally:
            self.capturing = None
            torch.cuda.current_stream().wait_stream(stream)
            torch.cuda.synchronize()
        return out, graphs

    def capture_decode_step(self) -> tuple[GraphSegments, Tensor]:
        eng = self.eng
        state = eng.step_state(1)
        saved = [t.clone() for t in state]
        token, saved_token = eng.tok[:1], saved[-2]
        stream = self.side_stream()
        with torch.cuda.stream(stream):
            for _ in range(WARMUP_STEPS):
                eng.step_fn(1)
                eng.pos[:1] -= 1
                token.copy_(saved_token)
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()
        gc.collect()  # free garbage now, not during the capture
        unregister_deferred()
        logits, graphs = self.capture_graphs(lambda: eng.step_fn(1))
        for t, s in zip(state, saved):
            t.copy_(s)
        return graphs, logits


# Page-locked buffers freed during a CUDA graph capture, unregistered once it is over.
_DEFERRED: list = []


def unregister_deferred() -> None:
    while _DEFERRED and not torch.cuda.is_current_stream_capturing():
        _, buf = _DEFERRED.pop()
        torch.cuda.cudart().cudaHostUnregister(buf.data_ptr())


class PageLocked:
    def __init__(self, nbytes: int):
        unregister_deferred()
        self.mm = mmap.mmap(-1, max(nbytes, 1))
        self.buf = torch.frombuffer(self.mm, dtype=torch.uint8)
        err = torch.cuda.cudart().cudaHostRegister(self.buf.data_ptr(), self.buf.numel(), 0)
        assert int(err) == 0, f"cudaHostRegister failed ({err})"

    def __del__(self):
        try:
            # cudaHostUnregister is not allowed during a CUDA graph capture: defer it
            if torch.cuda.is_current_stream_capturing():
                _DEFERRED.append((self.mm, self.buf))
                return
            torch.cuda.cudart().cudaHostUnregister(self.buf.data_ptr())
        except (AttributeError, TypeError):  # interpreter shutdown
            pass
