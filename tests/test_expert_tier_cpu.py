"""CPU contract tests for the expert-tier preflight, defer finalize and MTP modes.

Header-only: the synthetic safetensors collection never opens a file, so these run with
no GPU and no compiled extension. Run with pytest (or directly: it exits 0 on success).
"""
from __future__ import annotations

import importlib.util
import os
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
GIB = 1024 ** 3
E = 2
IN, OUT, K = 64, 32, 4


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _trellis_bytes(in_features: int, out_features: int) -> int:
    return (in_features // 16) * (out_features // 16) * 16 * K * 2


class FakeStc:
    def __init__(self):
        self.tensor_file_map = {}
        self.file_headers = {}

    def find_stc(self, key):
        return self

    def get_tensor_sizes(self, prefix: str):
        keys = [k for k in self.tensor_file_map if k == prefix or k.startswith(prefix + ".")]
        out = []
        for key in keys:
            beg, end = self.file_headers["f.safetensors"][key]["data_offsets"]
            out.append(end - beg)
        return out


def _add(stc: FakeStc, key: str, dtype: str, shape, size: int):
    stc.tensor_file_map[key] = "f.safetensors"
    stc.file_headers.setdefault("f.safetensors", {"_header_offset": 0})[key] = {
        "dtype": dtype, "shape": list(shape), "data_offsets": [0, size]}


class Lin:
    def __init__(self, key, in_features, out_features):
        self.key = key
        self.in_features = in_features
        self.out_features = out_features
        self.out_dtype = None


def build_stc() -> FakeStc:
    """One full-gated K=4 expert layer, EXL3 mul1 codebook, nine tensors + mul1 per expert."""
    stc = FakeStc()
    for e in range(E):
        for proj, (i, o) in (("gate_proj", (IN, OUT)), ("up_proj", (IN, OUT)), ("down_proj", (OUT, IN))):
            key = f"model.layers.0.mlp.experts.{e}.{proj}"
            _add(stc, key + ".trellis", "I16", [i // 16, o // 16, 16 * K], _trellis_bytes(i, o))
            _add(stc, key + ".suh", "F16", [i], i * 2)
            _add(stc, key + ".svh", "F16", [o], o * 2)
            _add(stc, key + ".mul1", "I32", [], 4)
    return stc


def build_module(stc: FakeStc):
    mk = lambda e, p, i, o: Lin(f"model.layers.0.mlp.experts.{e}.{p}", i, o)
    return SimpleNamespace(
        key = "model.layers.0.mlp", gated = True, num_experts = E, num_experts_per_tok = 1,
        num_local_experts = E, routing_first = None, tp_mode = None,
        gates = [mk(e, "gate_proj", IN, OUT) for e in range(E)],
        ups = [mk(e, "up_proj", IN, OUT) for e in range(E)],
        downs = [mk(e, "down_proj", OUT, IN) for e in range(E)],
        config = SimpleNamespace(stc = stc), cpu_split_first = None, cpu_offload = False)


def build_model(stc: FakeStc):
    mlp = build_module(stc)
    block = SimpleNamespace(key = "model.layers.0", layer_idx = 0, modules = [mlp], caps = {})
    return SimpleNamespace(modules = [block])


def expert_bytes() -> int:
    one = 3 * (_trellis_bytes(IN, OUT) + IN * 2 + OUT * 2 + 4)
    return E * one


def slot_bytes() -> int:
    tensors = [_trellis_bytes(IN, OUT), IN * 2, OUT * 2,
               _trellis_bytes(IN, OUT), IN * 2, OUT * 2,
               _trellis_bytes(OUT, IN), OUT * 2, IN * 2]
    aligned = sum((s + 255) // 256 * 256 for s in tensors)
    return (aligned + 255) // 256 * 256


@pytest.fixture(scope = "module")
def es():
    module = _load("expert_store_tier_cpu", ROOT / "exllamav3" / "modules" / "expert_store.py")
    yield module
    sys.modules.pop("expert_store_tier_cpu", None)


@pytest.fixture(scope = "module")
def dm(es):
    """device_map with the expert store visible to its lazy ``.modules.expert_store`` import."""
    if "exllamav3" not in sys.modules:
        pkg = types.ModuleType("exllamav3")
        pkg.__path__ = [str(ROOT / "exllamav3")]
        sys.modules["exllamav3"] = pkg
    if "exllamav3.util" not in sys.modules:
        util = types.ModuleType("exllamav3.util")
        util.__path__ = [str(ROOT / "exllamav3" / "util")]
        sys.modules["exllamav3.util"] = util
        _load("exllamav3.util.arch_list", ROOT / "exllamav3" / "util" / "arch_list.py")
    modules_pkg = sys.modules.get("exllamav3.modules")
    if modules_pkg is None:
        modules_pkg = types.ModuleType("exllamav3.modules")
        modules_pkg.__path__ = [str(ROOT / "exllamav3" / "modules")]
        sys.modules["exllamav3.modules"] = modules_pkg
    sys.modules["exllamav3.modules.expert_store"] = es
    modules_pkg.expert_store = es
    sys.modules["exllamav3"].modules = modules_pkg
    _load("exllamav3.memory_guard", ROOT / "exllamav3" / "memory_guard.py")
    module = _load("exllamav3.device_map", ROOT / "exllamav3" / "device_map.py")
    yield module
    for name in ("exllamav3.device_map", "exllamav3.memory_guard", "exllamav3.modules.expert_store"):
        sys.modules.pop(name, None)


def test_plan_tier_subtracts_experts_and_adds_pool_and_ring(es, monkeypatch):
    monkeypatch.setenv("EXL3_EXPERT_BUDGET_GIB", "1")
    monkeypatch.setenv("EXL3_EXPERT_RING", "128")
    stc = build_stc()
    plan = es.plan_tier([build_model(stc)], "cuda:0")
    assert plan.modules == 1
    assert not plan.auto
    assert plan.component_expert_bytes == (expert_bytes(),)
    assert plan.expert_bytes == expert_bytes()
    assert plan.slot_bytes == slot_bytes()
    assert plan.pool_bytes == 1 * GIB
    assert plan.ring_bytes == 128 * slot_bytes()


def test_plan_tier_marks_auto_without_a_pool(es, monkeypatch):
    monkeypatch.setenv("EXL3_EXPERT_BUDGET_GIB", "auto")
    plan = es.plan_tier([build_model(build_stc())], "cuda:0")
    assert plan.auto and plan.pool_bytes == 0
    assert plan.expert_bytes == expert_bytes()


def test_plan_tier_off_without_budget(es, monkeypatch):
    monkeypatch.delenv("EXL3_EXPERT_BUDGET_GIB", raising = False)
    plan = es.plan_tier([build_model(build_stc())], "cuda:0")
    assert plan.modules == 0 and plan.expert_bytes == 0 and plan.pool_bytes == 0


def test_resident_fallback_keeps_expert_bytes(es, monkeypatch):
    """A layer probe() rejects must not be subtracted: its experts still load resident."""
    monkeypatch.setenv("EXL3_EXPERT_BUDGET_GIB", "1")
    stc = build_stc()
    model = build_model(stc)
    model.modules[0].modules[0].routing_first = "linear"       # probe rejects not-full-gated
    plan = es.plan_tier([model], "cuda:0")
    assert plan.modules == 0 and plan.expert_bytes == 0


def test_defer_finalize_skips_and_then_runs(es, monkeypatch):
    calls = []
    config = SimpleNamespace(_expert_store = SimpleNamespace(finalize = lambda: calls.append(1)))
    monkeypatch.setenv("EXL3_EXPERT_DEFER_FINALIZE", "1")
    assert es.finalize_at_load_end(config) is None
    assert calls == []
    monkeypatch.delenv("EXL3_EXPERT_DEFER_FINALIZE")
    assert es.finalize_at_load_end(config) is config._expert_store
    assert calls == [1]


def test_reduce_budget_for_resident_saves_and_restores(es, monkeypatch):
    monkeypatch.setenv("EXL3_EXPERT_BUDGET_GIB", "90")
    prev = es.reduce_budget_for_resident(3 * GIB // 2)
    assert prev == "90" and abs(float(os.environ["EXL3_EXPERT_BUDGET_GIB"]) - 88.5) < 1e-6
    es.restore_budget(prev)
    assert os.environ["EXL3_EXPERT_BUDGET_GIB"] == "90"


def test_resident_budget_hold_hides_and_restores(es, monkeypatch):
    monkeypatch.setenv("EXL3_EXPERT_BUDGET_GIB", "88.5")
    with es.resident_budget_hold():
        assert "EXL3_EXPERT_BUDGET_GIB" not in os.environ
    assert os.environ["EXL3_EXPERT_BUDGET_GIB"] == "88.5"


def test_reduce_budget_refuses_auto_and_overspend(es, monkeypatch):
    monkeypatch.setenv("EXL3_EXPERT_BUDGET_GIB", "auto")
    with pytest.raises(ValueError, match = "explicit"):
        es.reduce_budget_for_resident(GIB)
    monkeypatch.setenv("EXL3_EXPERT_BUDGET_GIB", "1")
    with pytest.raises(ValueError, match = "no pool"):
        es.reduce_budget_for_resident(2 * GIB)


def test_component_weight_bytes_subtracts_expert_bytes(dm):
    stc = build_stc()
    model = build_model(stc)
    config = SimpleNamespace(stc = stc)
    plain, _ = dm.component_weight_bytes(model, config)
    tiered, _ = dm.component_weight_bytes(model, config, expert_bytes = expert_bytes())
    assert plain == expert_bytes()
    assert tiered == 0


def test_guard_accepts_pool_and_refuses_too_large_budget(dm, es, monkeypatch):
    mg = sys.modules["exllamav3.memory_guard"]
    monkeypatch.setattr(mg, "device_total_bytes", lambda _i: 118 * GIB)
    monkeypatch.setattr(mg, "device_free_bytes", lambda _i: 118 * GIB)
    monkeypatch.setattr(mg, "host_available_bytes", lambda: 120 * GIB)
    monkeypatch.setattr(mg, "is_unified_device", lambda _i: True)
    monkeypatch.setenv("EXL3_EXPERT_RING", "128")
    stc = build_stc()
    model = build_model(stc)
    config = SimpleNamespace(stc = stc)

    monkeypatch.setenv("EXL3_EXPERT_BUDGET_GIB", "1")
    report = dm.check_single_device_guard(model, config, None, 0, guard_mode = "auto",
                                          tier_components = [0], logger = lambda *_a: None)
    # pool (1 GiB) + ring replaces the 7 KiB of experts: the load is planned, not refused.
    assert report is not None and report.ok

    monkeypatch.setenv("EXL3_EXPERT_BUDGET_GIB", "200")
    with pytest.raises(mg.OOMGuardError, match = "refused the load"):
        dm.check_single_device_guard(model, config, None, 0, guard_mode = "auto",
                                     tier_components = [0], logger = lambda *_a: None)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
