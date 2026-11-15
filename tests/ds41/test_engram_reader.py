"""Engram row readers: the three backends must return identical bytes, and the load-time guard must warn when
the fast path is unavailable. Bench finding (striped NVMe, DS4.1 1017): the native C++ gather pool is ~3.5x
faster than the Python pool on random 4 KiB row reads (6.4 s vs 22.2 s per 32K-token prefill), so the silent
downgrade that make_reader used to perform cost ~20% of DS4.1 prefill. CPU-only tests.

The native gather needs O_DIRECT, so the fixture prefers an O_DIRECT-capable directory (the repo tree is
normally on ext4) over pytest's tmp_path (often tmpfs, where the native gather errors — the guard warns)."""
import importlib
import os
import pathlib
import shutil

import pytest
import torch

from exllamav3.dsv41 import engram as eg

N_ROWS = 64
W_BYTES = 256
S_BYTES = 8
ROW_BYTES = W_BYTES + S_BYTES


def _odirect_dir(tmp_path):
    for trial in (pathlib.Path(os.getcwd()), tmp_path):
        p = trial / "engramReaderTest"
        try:
            p.mkdir(parents=True, exist_ok=True)
        except OSError:
            continue
        probe = p / ".odirect_probe"
        probe.write_bytes(b"x" * 4096)
        try:
            fd = os.open(str(probe), os.O_RDONLY | getattr(os, "O_DIRECT", 0))
            os.close(fd)
        except OSError:
            continue
        return p
    return None


@pytest.fixture()
def segs(request):
    base = _odirect_dir(request.getfixturevalue("tmp_path"))
    if base is None:
        pytest.skip("no O_DIRECT-capable directory (native gather needs it)")
    w = torch.randint(0, 255, (N_ROWS, W_BYTES), dtype=torch.uint8)
    s = torch.randint(0, 255, (N_ROWS, S_BYTES), dtype=torch.uint8)
    wp, sp = base / "rows.wt", base / "rows.sc"
    wp.write_bytes(w.contiguous().numpy().tobytes())
    sp.write_bytes(s.contiguous().numpy().tobytes())
    segs = [(str(wp), 0, W_BYTES, W_BYTES), (str(sp), 0, S_BYTES, S_BYTES)]
    return segs, w, s, base


@pytest.fixture()
def fresh_guard():
    eg._SLOW_WARNED = False
    yield
    eg._SLOW_WARNED = False


def _check_rows(segfile_reader_out, rows, w, s):
    flat = segfile_reader_out.reshape(-1, ROW_BYTES)
    for i, r in enumerate(rows):
        torch.testing.assert_close(flat[i, :256], w[r], check_dtype=False)
        torch.testing.assert_close(flat[i, 256:], s[r], check_dtype=False)


def test_reader_kinds_agree(segs):
    seg, w, s, base = segs
    runs = [("direct", "DirectRowReader"), ("parallel", "ParallelRowReader"), ("native", "NativeRowReader")]
    ref = None
    rows = list(range(N_ROWS)) + [3, 40, 7, 0, 55]
    for kind, cls in runs:
        reader = eg.make_reader(seg, allow_buffered=True, kind=kind)
        try:
            assert type(reader).__name__ == cls, (kind, type(reader).__name__)
            out = reader.read_rows(rows)
            _check_rows(out, rows, w, s)
            packed = out.reshape(-1).numpy().tobytes()
            if ref is None:
                ref = packed
            else:
                assert packed == ref, f"{kind} reader disagrees with the reference bytes"
        finally:
            reader.close()


def test_native_rows(segs, fresh_guard, capsys):
    seg, w, s, base = segs
    reader = eg.make_reader(seg, allow_buffered=True, kind="native")
    try:
        assert type(reader).__name__ == "NativeRowReader", "native build: use the g++ machine for this test"
        out = reader.read_rows([5, 6, 40, 63])
        _check_rows(out, [5, 6, 40, 63], w, s)
    finally:
        reader.close()
    out = capsys.readouterr()
    assert "-- engram rows:" not in out.out                          # fast path: no downgrade warning


def test_native_runtime_failure_falls_back(segs, fresh_guard, capsys, monkeypatch):
    """A gather error at read time (not at construction: e.g. an O_DIRECT-less filesystem is only seen when the
    first batch is submitted) must chain to the Python pool internally, with the one-time guard warning, and keep
    returning the same bytes."""
    seg, w, s, base = segs
    reader = eg.make_reader(seg, allow_buffered=True, kind="native")
    assert type(reader).__name__ == "NativeRowReader"
    real = importlib.import_module("exllamav3.modules.dsv41_fn.engram_io")

    calls = {"gather": 0}

    class FakeLib:
        def ds_engram_pool_gather(self, *a):
            calls["gather"] += 1
            return 1

        def ds_engram_pool_free(self, *a):
            return 0

    monkeypatch.setattr(real, "_gather_lib", lambda: FakeLib())
    try:
        rows = [5, 6, 40, 63]
        _check_rows(reader.read_rows(rows), rows, w, s)               # first call falls back, bytes intact
        assert type(reader._fb).__name__ == "ParallelRowReader"
        r1, b1 = reader.reads, reader.bytes_read
        assert r1 > 0                                                 # fallback reads are accounted on our counters
        _check_rows(reader.read_rows(rows), rows, w, s)               # subsequent calls stay on the fallback
        assert calls["gather"] == 1
        assert reader.reads > r1 and reader.bytes_read > b1           # counters accumulate, they do not reset
    finally:
        reader.close()
    out = capsys.readouterr()
    assert out.out.count("-- engram rows:") == 1
    assert "'native' row reader unavailable" in out.out


def test_downgrade_warns_once(segs, fresh_guard, capsys, monkeypatch):
    """A NativeRowReader build failure must make auto fall to the Python pool and emit the one-time guard
    warning exactly once across repeated make_reader calls (server-launch behavior; costs ~20% of prefill)."""
    seg, w, s, base = segs
    real = importlib.import_module("exllamav3.modules.dsv41_fn.engram_io")

    def _raised(*a, **k):
        raise ImportError("no C++ compiler (test)")

    monkeypatch.setattr(real, "NativeRowReader", _raised)
    reader = eg.make_reader(seg, allow_buffered=True, kind="auto")
    try:
        assert type(reader).__name__ == "ParallelRowReader"
        rows = [0, 1, 2, 9]
        _check_rows(reader.read_rows(rows), rows, w, s)
        reader.read_rows(rows)                                       # second call, still silent
    finally:
        reader.close()
    out = capsys.readouterr()
    assert out.out.count("-- engram rows:") == 1
    assert "'native' row reader unavailable" in out.out
    assert "~3.5x" in out.out


def test_window_merge_in_plan(segs):
    seg, w, s, base = segs
    reader = eg.make_reader(seg, allow_buffered=True, kind="parallel")
    try:
        plan = reader._plan(list(range(8)))                          # 256 B rows: rows 0..7 share one sector
        assert len(plan) == 2                                        # one weight window + one scale window
        plan = reader._plan([0, 1, 30, 63, 2])                       # spread rows touch several sectors
        assert len(plan) > 2
        starts = [(p, a) for p, a, _n, _items in plan]
        assert starts == sorted(starts)
    finally:
        reader.close()


def test_buffered_fallback_warns(tmp_path, fresh_guard, capsys, monkeypatch):
    """A filesystem without O_DIRECT must switch to buffered reads and say so (page-cache pressure)."""
    w = torch.randint(0, 255, (N_ROWS, W_BYTES), dtype=torch.uint8)
    s = torch.randint(0, 255, (N_ROWS, S_BYTES), dtype=torch.uint8)
    wp, sp = tmp_path / "rows.wt", tmp_path / "rows.sc"
    wp.write_bytes(w.contiguous().numpy().tobytes())
    sp.write_bytes(s.contiguous().numpy().tobytes())
    seg = [(str(wp), 0, W_BYTES, W_BYTES), (str(sp), 0, S_BYTES, S_BYTES)]

    real_open = os.open

    def no_direct(path, flags, mode=511):
        if flags & os.O_DIRECT:
            raise OSError(22, "O_DIRECT unsupported (test)")
        return real_open(path, flags, mode)

    monkeypatch.setattr(os, "open", lambda p, f, m=511: no_direct(p, f, m))
    reader = eg.make_reader(seg, allow_buffered=True, kind="parallel")
    try:
        assert reader.direct is False
        out_t = reader.read_rows([0, 1, 2])
        _check_rows(out_t, [0, 1, 2], w, s)
    finally:
        reader.close()
    out = capsys.readouterr()
    assert "O_DIRECT unsupported" in out.out
