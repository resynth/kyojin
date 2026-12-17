"""ds41_env.sh on CPU: budget precedence (no sticky auto), chunk / tier-PF / reserve coupling, GPU selection.

The launcher is sourced in a scratch tree with a fake pack and a no-op python env (DS41_PYENV), then the resolved
EXL3_EXPERT_* / DS41_* knobs are dumped and asserted. Auto-pool cases need >= 40 GiB MemAvailable (the box has it;
small CI boxes skip them). GPU-selection cases run `python` from a fake bin on PATH (the real picker imports torch).
"""
from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
ENV_SH = ROOT / "tools" / "ds41" / "ds41_env.sh"

UNSET = "<unset>"


def avail_gib() -> int:
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable"):
            return int(line.split()[1]) // (1024 * 1024)
    return 0


needs_room = pytest.mark.skipif(avail_gib() < 40, reason="auto-pool cases need >= 40 GiB MemAvailable")


def make_world(tmp_path: Path, hip: str = "0") -> dict[str, str]:
    pack = tmp_path / "pack"
    pack.mkdir(exist_ok=True)
    (pack / "config.json").write_text("{}\n")
    (pack / "shard.safetensors").write_bytes(b"\0" * 16)
    pyenv = tmp_path / "noop_pyenv.sh"
    pyenv.write_text("#!/usr/bin/env bash\n:\n")
    work = tmp_path / "work"
    work.mkdir(exist_ok=True)
    env = {"DS41_ENV_SH": str(ENV_SH), "DS41_PACK": str(pack), "DS41_PYENV": str(pyenv), "DS41_WORK": str(work),
           "DS41_VALIDATE": "0", "DS41_TIER": "1", "DS41_ENGRAM_DIR": ""}
    if hip is not None:
        env["HIP_VISIBLE_DEVICES"] = hip
    return env


def run_env(base: dict[str, str], script: str, **over: str) -> subprocess.CompletedProcess:
    env = {"PATH": os.environ["PATH"], "HOME": os.environ.get("HOME", "/tmp"), **base, **over}
    return subprocess.run(["bash", "-c", script], env=env, capture_output=True, text=True, timeout=300)


def knobs(proc: subprocess.CompletedProcess) -> dict[str, str]:
    out = {}
    for line in proc.stdout.splitlines():
        key, sep, value = line.partition("=")
        if sep and key.isidentifier():
            out[key] = value
    return out


SOURCE = f'''
source "$DS41_ENV_SH"
rc=$?
echo "rc=$rc"
echo "BUDGET=${{EXL3_EXPERT_BUDGET_GIB-{UNSET}}}"
echo "RESERVE=${{EXL3_EXPERT_RESERVE_GIB-{UNSET}}}"
echo "CHUNK=${{DS41_CHUNK-{UNSET}}}"
echo "PF=${{EXL3_TIER_PF_CHUNK-{UNSET}}}"
echo "HVD=${{HIP_VISIBLE_DEVICES-{UNSET}}}"
'''

STICKY = f'''
source "$DS41_ENV_SH"
echo "first=${{EXL3_EXPERT_BUDGET_GIB-{UNSET}}}"
export DS41_BUDGET_GIB=96
source "$DS41_ENV_SH"
echo "second=${{EXL3_EXPERT_BUDGET_GIB-{UNSET}}}"
echo "RESERVE=${{EXL3_EXPERT_RESERVE_GIB-{UNSET}}}"
'''

RE_SOURCE = f'''
export DS41_BUDGET_GIB=96
source "$DS41_ENV_SH"
echo "fixed=${{EXL3_EXPERT_BUDGET_GIB-{UNSET}}}"
unset DS41_BUDGET_GIB
source "$DS41_ENV_SH"
echo "leftover=${{EXL3_EXPERT_BUDGET_GIB-{UNSET}}}"
echo "leftover_reserve=${{EXL3_EXPERT_RESERVE_GIB-{UNSET}}}"
export DS41_BUDGET_GIB=auto
source "$DS41_ENV_SH"
echo "explicit=${{EXL3_EXPERT_BUDGET_GIB-{UNSET}}}"
echo "explicit_reserve=${{EXL3_EXPERT_RESERVE_GIB-{UNSET}}}"
unset EXL3_EXPERT_BUDGET_GIB DS41_BUDGET_GIB
source "$DS41_ENV_SH"
echo "clean=${{EXL3_EXPERT_BUDGET_GIB-{UNSET}}}"
echo "clean_reserve=${{EXL3_EXPERT_RESERVE_GIB-{UNSET}}}"
'''


# ---- budget precedence ----------------------------------------------------------------------------------


@needs_room
def test_budget_sticky_regression(tmp_path):
    p = knobs(run_env(make_world(tmp_path), STICKY))
    assert p["first"] == "auto"
    assert p["second"] == "96" and p["RESERVE"] == UNSET


@needs_room
def test_budget_store_knob_leftover_pins_re_source(tmp_path):
    """Documented precedence: a store knob left in the shell (also the script's own export) is honored as input on
    re-source; auto comes back via DS41_BUDGET_GIB=auto or by unsetting the knob."""
    p = knobs(run_env(make_world(tmp_path), RE_SOURCE))
    assert p["fixed"] == "96"
    assert p["leftover"] == "96" and p["leftover_reserve"] == UNSET
    assert p["explicit"] == "auto" and abs(float(p["explicit_reserve"]) - 24.5) < 0.06
    assert p["clean"] == "auto" and abs(float(p["clean_reserve"]) - 24.5) < 0.06


def test_summary_names_the_budget_source(tmp_path):
    proc = run_env(make_world(tmp_path), SOURCE, DS41_BUDGET_GIB="96")
    assert "budget 96 GiB (from DS41_BUDGET_GIB)" in proc.stderr
    proc = run_env(make_world(tmp_path), SOURCE, EXL3_EXPERT_BUDGET_GIB="96")
    assert "budget 96 GiB (from EXL3_EXPERT_BUDGET_GIB)" in proc.stderr


@needs_room
def test_budget_auto_and_default_are_auto(tmp_path):
    for over in ({"DS41_BUDGET_GIB": "auto"}, {}):
        p = knobs(run_env(make_world(tmp_path), SOURCE, **over))
        assert p["rc"] == "0" and p["BUDGET"] == "auto" and p["RESERVE"] == "24.5"


def test_budget_store_knob_alone(tmp_path):
    p = knobs(run_env(make_world(tmp_path), SOURCE, EXL3_EXPERT_BUDGET_GIB="96"))
    assert p["BUDGET"] == "96" and p["RESERVE"] == UNSET


def test_budget_wrapper_beats_store_knob_and_warns(tmp_path):
    proc = run_env(make_world(tmp_path), SOURCE, DS41_BUDGET_GIB="96", EXL3_EXPERT_BUDGET_GIB="80")
    p = knobs(proc)
    assert p["BUDGET"] == "96" and p["RESERVE"] == UNSET
    assert "overrides EXL3_EXPERT_BUDGET_GIB=80" in proc.stderr


@pytest.mark.parametrize("bad", ["abc", "8.", ".5", "8.5.1"])
def test_budget_invalid_value_refused(tmp_path, bad):
    proc = run_env(make_world(tmp_path), SOURCE, DS41_BUDGET_GIB=bad)
    assert knobs(proc)["rc"] == "2" and "invalid budget" in proc.stderr


# ---- chunk / tier PF / reserve coupling -----------------------------------------------------------------


@needs_room
def test_chunk_couples_pf_and_reserve(tmp_path):
    p = knobs(run_env(make_world(tmp_path), SOURCE, DS41_CHUNK="16384"))
    assert p["CHUNK"] == "16384" and p["PF"] == "16384" and p["RESERVE"] == "20.5"


@needs_room
def test_pf_chunk_beats_chunk_for_the_reserve(tmp_path):
    p = knobs(run_env(make_world(tmp_path), SOURCE, DS41_CHUNK="16384", EXL3_TIER_PF_CHUNK="32768"))
    assert p["PF"] == "32768" and p["RESERVE"] == "24.5"


@needs_room
def test_ctx_scales_the_auto_reserve(tmp_path):
    p = knobs(run_env(make_world(tmp_path), SOURCE, DS41_CTX="1048576"))
    assert abs(float(p["RESERVE"]) - 28.35) < 0.06
    p = knobs(run_env(make_world(tmp_path), SOURCE, DS41_CTX="262144"))
    assert abs(float(p["RESERVE"]) - 25.05) < 0.06


@needs_room
def test_invalid_chunk_refused(tmp_path):
    proc = run_env(make_world(tmp_path), SOURCE, DS41_CHUNK="big")
    assert knobs(proc)["rc"] == "2" and "invalid DS41_CHUNK" in proc.stderr


def test_tier_off_leaves_the_store_knobs_unset(tmp_path):
    p = knobs(run_env(make_world(tmp_path), SOURCE, DS41_TIER="0"))
    assert p["BUDGET"] == UNSET and p["RESERVE"] == UNSET and p["CHUNK"] == "2048" and p["PF"] == UNSET


# ---- GPU selection ---------------------------------------------------------------------------------------


def test_hip_visible_devices_preset_survives(tmp_path):
    p = knobs(run_env(make_world(tmp_path), SOURCE, HIP_VISIBLE_DEVICES="1"))
    assert p["HVD"] == "1"


def test_fake_picker_via_ds41_pick_gpu(tmp_path):
    fakebin = tmp_path / "bin"
    fakebin.mkdir(exist_ok=True)
    (fakebin / "python").write_text("#!/bin/sh\necho 3\n")
    (fakebin / "python").chmod(0o755)
    picker = tmp_path / "pick_gpu.py"
    picker.write_text("import sys\nprint('ok')\n")
    env = make_world(tmp_path, hip=None)
    env["PATH"] = f"{fakebin}:{os.environ['PATH']}"
    p = knobs(run_env(env, SOURCE, DS41_PICK_GPU=str(picker)))
    assert p["HVD"] == "3"


def test_picker_failure_is_an_error(tmp_path):
    fakebin = tmp_path / "bin"
    fakebin.mkdir(exist_ok=True)
    (fakebin / "python").write_text("#!/bin/sh\nexit 1\n")
    (fakebin / "python").chmod(0o755)
    picker = tmp_path / "pick_gpu.py"
    picker.write_text("import sys\nsys.exit(1)\n")
    env = make_world(tmp_path, hip=None)
    env["PATH"] = f"{fakebin}:{os.environ['PATH']}"
    proc = run_env(env, SOURCE, DS41_PICK_GPU=str(picker))
    assert knobs(proc)["rc"] == "6" and "pick_gpu.py gfx1151 failed" in proc.stderr


@pytest.mark.skipif((ROOT.parent / "bin" / "pick_gpu.py").exists() or Path("/home/m/engines/pick_gpu.py").exists(),
                    reason="a real pick_gpu.py is on the search path (box)")
def test_no_picker_warns_and_defaults_to_zero(tmp_path):
    proc = run_env(make_world(tmp_path, hip=None), SOURCE, DS41_PICK_GPU="")
    p = knobs(proc)
    assert p["HVD"] == "0" and "no pick_gpu.py" in proc.stderr
