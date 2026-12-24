"""Small, data-free checks for both the PMF checkpoint format and the Rust CPU / browser solver."""

import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
from contextlib import ExitStack

import numpy as np
import pytest

from src.pmf.solver import fit

AREA = Path(__file__).resolve().parents[1] / "research" / "ftir_hips_chem"
CHECKS = AREA / "workflows" / "pmf_exploratory" / "published_checks"
CRATE = AREA / "pmf_rust"


def module(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


runs = module(CHECKS / "blank_runs.py")
pmf = module(CHECKS / "14_every_blank_set.py")
native = module(CRATE / "native.py")


def fake(data, ids, setting):
    n = len(ids)
    scores = np.zeros((n, 3, 6, 8), np.float32)
    scores[..., 3:] = 20
    return dict(
        sets=ids,
        objective=np.ones((n, 3)),
        iterations=np.full((n, 3), 50),
        converged=np.ones((n, 3), bool),
        rise=np.zeros((n, 3, 6)),
        scores=scores,
    )


def test_coverage_and_last_part():
    order = np.random.default_rng(12).permutation(50388)
    groups = runs.blocks(order, pmf.PART)
    assert len(groups) == 100 and len(groups[-1]) == 492
    np.testing.assert_array_equal(np.concatenate(groups), order)


def test_restart_uses_only_remaining_sets(tmp_path):
    calls = []
    parts = runs.blocks(np.array([3, 5, 0, 2, 1, 4, 6]), 5)

    def fail_once(data, ids, setting):
        if calls:
            raise InterruptedError
        calls.extend(ids)
        return fake(data, ids, setting)

    with pytest.raises(InterruptedError):
        runs.run(None, tmp_path, ["standard"], parts, 1, 2, fail_once, 2)
    assert not (tmp_path / "standard" / "000.npz").exists()
    assert runs.status(tmp_path, ["standard"], parts) == 0

    def resume(data, ids, setting):
        calls.extend(ids)
        return fake(data, ids, setting)

    runs.run(None, tmp_path, ["standard"], parts, 1, 2, resume, 3)
    runs.run(None, tmp_path, ["standard"], parts, 1, 2, resume, 1)
    np.testing.assert_array_equal(calls, np.concatenate(parts))
    assert runs.status(tmp_path, ["standard"], parts) == 7
    assert runs.status(tmp_path, ["standard", "robust"], parts) == 0
    runs.run(None, tmp_path, ["robust"], parts, 2, 2, fake, 5)
    assert runs.status(tmp_path, ["standard", "robust"], parts) == 2


def test_incompatible_run_and_part_rejected(tmp_path):
    src = tmp_path / "input"
    src.write_bytes(b"first bundle")
    out = tmp_path / "results"
    ids = np.array([3, 1])
    runs.run(None, out, ["standard"], [ids], 1, 1, fake, 4)
    with pytest.raises(ValueError, match="adopt-legacy"):
        runs.bind(out, src, {"step": 4})
    runs.bind(out, src, {"step": 4}, adopt=True)
    runs.bind(out, src, {"step": 4})
    with pytest.raises(ValueError, match="differs"):
        runs.bind(out, src, {"step": 1})
    src.write_bytes(b"second bundle")
    with pytest.raises(ValueError, match="differs"):
        runs.bind(out, src, {"step": 4}, adopt=True)
    with pytest.raises(ValueError, match="order"):
        runs.collect(out, ["standard"], [ids[::-1]])
    for key in ("scores", "objective", "rise", "iterations", "converged"):
        z = fake(None, ids, None)
        z[key] = np.full(z[key].shape, np.nan)
        with pytest.raises(ValueError, match=key):
            runs.validate(z, ids, "test")
    z = fake(None, ids, None)
    z["scores"][1, 0, 0, 3] = 12
    with pytest.raises(ValueError, match="shares"):
        runs.validate(z, ids, "test")


@pytest.fixture(scope="module")
def rust():
    if not shutil.which("cargo"):
        pytest.skip("native comparison needs cargo")
    subprocess.run(["cargo", "build", "--locked", "--release"], cwd=CRATE, check=True)
    return native.library()


def synthetic():
    rng = np.random.default_rng(357)
    g = rng.uniform(0.1, 1, (13, 5))
    h = rng.uniform(0.1, 1, (5, 17))
    g[:5] = np.eye(5)
    h[:, :5] = np.eye(5)
    x = g @ h
    x[0, 3] = -0.21
    u = np.linspace(0.01, 0.02, x.shape[1])
    return x, u


@pytest.mark.parametrize("limit", list(pmf.LIMIT.values()))
def test_reference_objective_and_reconstruction(rust, limit):
    x, u = synthetic()
    g, h = pmf.start(x, u[None], 1)
    G, H, metrics = native.fit(rust, x, u, g[0], h[0], limit)
    ref = fit(
        x,
        np.tile(u, (len(x), 1)),
        5,
        seed=1,
        loss="huber" if limit else "quadratic",
        delta=limit or 4.0,
        max_iter=10000,
        tol=1e-7,
    )
    assert metrics[0] == ref["metrics"]["iterations"]
    assert bool(metrics[1]) == ref["metrics"]["converged"]
    np.testing.assert_allclose(G[0] @ H[0].T, ref["G"] @ ref["H"], rtol=1e-7, atol=1e-8)
    np.testing.assert_allclose(metrics[2], ref["metrics"]["objective"], rtol=1e-9)
    # An independent physical-unit objective for every successive rotation.
    r = np.abs((x - G @ H.swapaxes(1, 2)) / u)
    loss = np.where(r > limit, limit * (2 * r - limit), r * r) if limit else r * r
    np.testing.assert_allclose(loss.sum(axis=(1, 2)), metrics[2:], rtol=1e-9)
    with pytest.raises(ValueError, match="dimensions"):
        native.fit(rust, x, u[:-1], g[0], h[0], limit)


def test_integration_and_report(rust, tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(CHECKS))
    x, u = synthetic()
    rng = np.random.default_rng(39)
    src = tmp_path / "synthetic.npz"
    np.savez(
        src,
        X=x,
        F=rng.random((5, 17)),
        K=rng.random((13, 5)),
        V=np.ones(13),
        blank=rng.normal(size=(13, 17)) * u,
        ids=[f"ETAD-{i:04d}-7" for i in range(13)],
    )
    d = pmf.Data(src, 1)
    with ExitStack() as stack:
        solver = pmf.rust_solver(stack, 2)
        pmf.run(d, tmp_path, ["standard"], 1, solver=solver, chunk=4)
        t = pmf.read(d, tmp_path, "standard")
        assert t.shape[0] == 13 * 3 * 6 and t.set.nunique() == 13
        np.testing.assert_allclose(t.filter(regex="^share_").sum(axis=1), 100, atol=1e-4)
        assert runs.status(tmp_path, ["standard"], [d.order]) == 13


def test_wasm_matches_native(rust):
    if not shutil.which("node"):
        pytest.skip("needs Node")
    sysroot = subprocess.check_output(["rustc", "--print", "sysroot"], text=True).strip()
    target = "wasm32-unknown-unknown"
    if not (Path(sysroot) / "lib/rustlib" / target).exists():
        pytest.skip("needs the Rust wasm32-unknown-unknown target")
    subprocess.run(
        ["cargo", "build", "--locked", "--release", "--target", target],
        cwd=CRATE,
        env={**os.environ, "RUSTFLAGS": "-C target-feature=+simd128"},
        check=True,
    )
    x, u = synthetic()
    g, h = pmf.start(x, u[None], 1)
    G, H, metrics = native.fit(rust, x, u, g[0], h[0], 4.0)
    js = """
    const fs = require('node:fs');
    const [x,u,g,h]=JSON.parse(fs.readFileSync(0,'utf8'))
    const code = fs.readFileSync('target/wasm32-unknown-unknown/release/pmf5.wasm')
    const api = new WebAssembly.Instance(new WebAssembly.Module(code)).exports
    const [a,b,c,d,e]=[x.length,u.length,g.length*6,h.length*6,8].map(n=>api.buffer(n))
    const view=(ptr,n)=>new Float64Array(api.memory.buffer,ptr,n)
    ;[x,u,g,h].forEach((v,i)=>view([a,b,c,d][i],v.length).set(v))
    if(api.pmf_fit(g.length/5,u.length,a,b,c,d,4,e)) throw Error('PMF failed')
    console.log(JSON.stringify([[...view(c,g.length*6)],[...view(d,h.length*6)],[...view(e,8)]]))
    """
    payload = json.dumps([a.ravel().tolist() for a in (x, u, g, h)])
    result = json.loads(
        subprocess.check_output(["node", "-e", js], input=payload, text=True, cwd=CRATE)
    )
    for observed, expected in zip(result, (G, H, metrics)):
        np.testing.assert_allclose(observed, expected.ravel(), rtol=1e-7, atol=1e-8)


def test_all_part_numbers_and_cross_method_coverage(tmp_path):
    """Exercise all 300 files and a disjoint restart without fitting the private observations."""
    parts = runs.blocks(np.random.default_rng(12).permutation(50388), 504)
    calls = {m: [] for m in pmf.LIMIT}

    def record(data, ids, setting):
        calls[setting].extend(ids)
        return fake(data, ids, setting)

    runs.run(None, tmp_path, pmf.LIMIT, parts, 51, 100, record, 504)
    assert runs.status(tmp_path, pmf.LIMIT, parts) == 50388 - 50 * 504
    runs.run(None, tmp_path, pmf.LIMIT, parts, 1, 100, record, 504)
    assert runs.status(tmp_path, pmf.LIMIT, parts) == 50388
    for ids in calls.values():
        np.testing.assert_array_equal(np.sort(ids), np.arange(50388))


@pytest.mark.parametrize("compressed", [True, False])
def test_browser_metadata_only(tmp_path, compressed):
    from hashlib import sha256

    builder = module(CRATE / "build_web.py")
    fields = {key: np.ones(shape) for key, shape in builder.SHAPES.items()}
    fields["X"] = np.asfortranarray(fields["X"])
    fields["ids"] = np.array([f"ETAD-{i:04d}-7" for i in range(19)])
    bundle = tmp_path / "synthetic.npz"
    save = np.savez_compressed if compressed else np.savez
    save(bundle, **fields)
    meta = builder.describe(bundle)
    assert meta["hash"] == sha256(bundle.read_bytes()).hexdigest()
    assert meta["fields"]["X"]["columnMajor"]
    assert not meta["fields"]["F"]["columnMajor"]
    assert meta["fields"]["blank"]["compressed"] == compressed
    assert len(json.dumps(meta)) < 2000
    fields["V"][0] = 0
    save(bundle, **fields)
    with pytest.raises(ValueError, match="volumes"):
        builder.describe(bundle)


def test_report_only_compares_the_same_sets(tmp_path, monkeypatch):
    from types import SimpleNamespace

    monkeypatch.setattr(pmf, "figures", lambda *args: None)
    data = SimpleNamespace(
        sets=np.array([np.arange(12), np.arange(1, 13)]),
        ids=[f"ETAD-{i:04d}-7" for i in range(13)],
        K=np.ones((3, 5)),
        X=np.ones((3, 12)),
        name=str,
    )
    parts = [np.array([0]), np.array([1])]
    runs.run(None, tmp_path, pmf.LIMIT, parts, 1, 1, fake, 1)
    runs.run(None, tmp_path, ["standard"], parts, 2, 2, fake, 1)
    pmf.report(data, tmp_path)
    text = (tmp_path / "report.md").read_text()
    assert "1 of 2" in text and "**1** distinct sets" in text


def test_confirm_close_skips_empty_parts_and_resumes(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import pandas as pd

    monkeypatch.syspath_prepend(str(CHECKS))
    monkeypatch.setattr(pmf, "PART", 2)
    data = SimpleNamespace(order=np.array([1, 2, 0, 3, 4]), name=str)
    parts = runs.blocks(data.order, pmf.PART)
    calls = []

    def screen(data, ids, setting):
        z = fake(data, ids, setting)
        z["scores"][..., 0] = 0.25
        z["scores"][ids == 4, 1, 2, 0] = 0.14
        return z

    def recheck(data, ids, setting):
        calls.extend((setting, int(i)) for i in ids)
        return fake(data, ids, setting)

    runs.run(data, tmp_path, ["standard"], parts, 1, 3, screen, 2)
    pmf.confirm_close(data, tmp_path, recheck, 1)
    runs.run(data, tmp_path, ["robust"], parts, 3, 3, screen, 2)
    pmf.confirm_close(data, tmp_path, recheck, 1)
    assert calls == [("standard", 4), ("robust", 4)]
    report = pd.read_csv(tmp_path / "all_close_all_wavenumbers.csv")
    assert report.set.tolist() == [4, 4]
    np.testing.assert_allclose(report.misfit_every_fourth, 0.14)
    assert (report.misfit == 0).all()


cuda = module(AREA / "pmf_cuda" / "backend.py")


@pytest.mark.parametrize(("channels", "n"), [(398, 65), (1591, 2)])
def test_cuda_batch_scoring_matches_individual_states(channels, n):
    from types import SimpleNamespace

    rng = np.random.default_rng(39)
    data = SimpleNamespace(
        F=rng.random((5, channels)),
        V=rng.uniform(0.5, 1, 101),
        K=rng.random((101, 5)),
    )
    g = rng.random((n, 6, 101, 5))
    h = rng.random((n, 6, channels, 5))
    # Include a zero source, a tie and a batch straddling the 64-start boundary.
    g[0, :, :, 3] = h[0, :, :, 3] = 0
    g[-1, :, :, 1] = g[-1, :, :, 0]
    h[-1, :, :, 1] = h[-1, :, :, 0]
    expected = np.array(
        [pmf.score_aligned(data, a, *native.align(data.F, b)) for a, b in zip(g, h)]
    )
    np.testing.assert_allclose(
        cuda.batch_scores(data, g, h, native.align), expected, atol=1e-6, rtol=1e-6
    )


def test_cuda_layout_and_seed_order():
    from types import SimpleNamespace

    rng = np.random.default_rng(25)
    ids = np.array([27, 4])
    data = SimpleNamespace(
        X=rng.random((101, 398)),
        error=lambda selected: np.repeat(selected[:, None], 398, axis=1),
        F=rng.random((5, 398)),
        V=np.ones(101),
        K=rng.random((101, 5)),
    )

    def launch(inputs, limit, outputs):
        assert limit == 4.0
        cuda.validate_buffers(398, inputs, outputs)
        np.testing.assert_array_equal(inputs[2][:, 0], np.tile(ids, 3))
        for alt in [inputs[0].astype("f4"), inputs[0][:, ::-1], inputs[0][:-1]]:
            with pytest.raises(ValueError, match="buffer"):
                cuda.validate_buffers(398, [alt, *inputs[1:]], outputs)
        g, h, info = outputs
        g[:] = inputs[3][:, None]
        h[:] = inputs[4][:, None]
        info[:, 0] = 50
        info[:, 1] = 1
        info[:, 2:] = np.arange(1, 7)[:, None] + np.arange(6)

    launch.channels = 398
    result = cuda.solve(launch, data, ids, 4.0, pmf.start, pmf.SEEDS, native.align)
    runs.validate(result, ids, "test")
    np.testing.assert_array_equal(result["objective"], [[1, 3, 5], [2, 4, 6]])
    np.testing.assert_array_equal(result["rise"][1, 0], np.arange(6) * 50)
    with pytest.raises(ValueError, match="uncertainty"):
        cuda.solve(launch, data, np.array([0]), 4.0, pmf.start, pmf.SEEDS, native.align)


@pytest.mark.skipif(os.getenv("AETH_TEST_CUDA") != "1", reason="requires an NVIDIA CUDA device")
@pytest.mark.parametrize("channels", [398, 1591])
def test_cuda_against_rust_on_device(rust, channels):
    from types import SimpleNamespace

    rng = np.random.default_rng(15)
    g, h = rng.random((101, 5)), rng.random((5, channels))
    x = g @ h + rng.normal(0, 0.02, (101, channels))
    x[0, 0] = -0.2
    data = SimpleNamespace(
        X=x, error=lambda ids: np.full((len(ids), channels), 0.02), F=h, V=np.ones(101), K=g
    )
    with ExitStack() as stack:
        cpu = pmf.rust_solver(stack, 1)
        gpu = pmf.cuda_solver(stack, channels)
        for method in pmf.LIMIT:
            ids = np.array([0])
            actual = runs.validate(gpu(data, ids, method), ids, "cuda")
            expected = cpu(data, ids, method)
            for key in ["sets", "iterations", "converged"]:
                np.testing.assert_array_equal(actual[key], expected[key])
            for key in ["objective", "rise", "scores"]:
                np.testing.assert_allclose(actual[key], expected[key], rtol=1e-6, atol=1e-6)
