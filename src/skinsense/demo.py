"""Build the simulated demo: realistic fake catalogue + reviews -> trained bundle.

    python run.py demo          # build (if needed) and launch the app
    python -m skinsense.demo    # build only
"""
from __future__ import annotations

from pathlib import Path

from . import config as C

SIM_DIR = C.ROOT / "data" / "simulated"
DEMO_BUNDLE = C.MODELS / "demo_bundle.joblib"
DEMO_REPORTS = C.REPORTS / "demo"


def build_demo(n_products: int = 1200, n_users: int = 9000, seed: int = 7, force: bool = False) -> Path:
    from .pipeline import main
    from .simulate import simulate
    if DEMO_BUNDLE.exists() and not force:
        return DEMO_BUNDLE
    simulate(SIM_DIR, n_products=n_products, n_users=n_users, seed=seed)
    main(["--data-dir", str(SIM_DIR), "--reports", str(DEMO_REPORTS), "--models", str(C.MODELS),
          "--bundle-name", DEMO_BUNDLE.name, "--demo", "--sample", "0"])
    return DEMO_BUNDLE


if __name__ == "__main__":
    print(build_demo(force=True))
