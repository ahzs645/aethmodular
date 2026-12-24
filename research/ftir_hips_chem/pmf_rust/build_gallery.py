"""Install the solver in the gallery as WebAssembly, with a record of the source it was built from.

    rustup target add wasm32-unknown-unknown
    python research/ftir_hips_chem/pmf_rust/build_gallery.py

The module holds code only. The gallery gives it spectra it already publishes (gallery/app/src/lib/publicPmf.ts).
"""
import hashlib
import json
import os
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
GALLERY = HERE.parents[2] / "gallery/app/src/lib/pmf5"
WASM = HERE / "target/wasm32-unknown-unknown/release/pmf5.wasm"
SOURCES = ("Cargo.toml", "Cargo.lock", "src/lib.rs")


def source_hash():
    digest = hashlib.sha256()
    for name in SOURCES:
        digest.update(name.encode() + b"\0" + (HERE / name).read_bytes())
    return digest.hexdigest()


def main():
    flags = "-C target-feature=+simd128"
    command = "cargo build --release --locked --target wasm32-unknown-unknown".split()
    subprocess.run(command, cwd=HERE, env={**os.environ, "RUSTFLAGS": flags}, check=True)
    body = WASM.read_bytes()
    rustc = subprocess.run(["rustc", "--version"], capture_output=True, text=True, check=True)
    (GALLERY / WASM.name).write_bytes(body)
    record = dict(source="research/ftir_hips_chem/pmf_rust", source_sha256=source_hash(),
                  wasm_sha256=hashlib.sha256(body).hexdigest(), bytes=len(body),
                  rustc=rustc.stdout.strip(), flags=flags)
    (GALLERY / "pmf5.build.json").write_text(json.dumps(record, indent=1) + "\n")
    print(GALLERY / WASM.name, f"{len(body):,} bytes")


if __name__ == "__main__":
    main()
