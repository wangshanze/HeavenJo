"""Single-source-of-truth Rust Core loader (`heavenjo_rs`).

HeavenJo uses the compiled Rust engine (`heavenjo_rs`) as its ONLY authoritative physics,
controller, airframe parameter, sensor, batch-simulation, and MAVLink core.
Silent fallback to any secondary Python dynamics implementation is strictly prohibited.
"""

from __future__ import annotations

try:
    import heavenjo_rs as rust_core
except ImportError as exc:
    raise ImportError(
        "HeavenJo requires the compiled Rust core extension `heavenjo_rs`, which is not installed "
        "in the active Python environment. Silent fallback to a duplicate Python physics engine is "
        "disabled by design to guarantee bit-exact parity across RL, Studio, and PX4 SITL.\n"
        "Install or build it with:\n"
        "  maturin develop --release -m crates/heavenjo-py/Cargo.toml\n"
        "or install the prebuilt wheel from `dist/`."
    ) from exc

__all__ = ["rust_core"]
