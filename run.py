"""SkinSense command-line launcher.

    python run.py demo                    # build simulated demo (first time ~30 s) and open the app
    python run.py app                     # open the app (real bundle if trained, else demo)
    python run.py train --data-dir data/raw [--sample 200000]
    python run.py train-vit --data-dir data/skin_images
    python run.py simulate [--out data/simulated] [--products 1200] [--users 9000]
    python run.py import-india --ecom <e-commerce csv> [--nykaa <nykaa csv>]
    python run.py import-purplle --file <Indian skincare dataset csv> [--nykaa <nykaa products csv>]
    python run.py fetch-images [--limit 300]
    python run.py import-catalogue --nykaa <nykaa products csv> [--obf <Open Beauty Facts csv.gz>]
    python run.py status                     (products, Indian products, photos, shop links)
    python run.py train-concerns --data-dir <Roboflow export folder> [--check]   (real product photos from Open Beauty Facts)
    python run.py import-nykaa --reviews <nykaa reviews csv> [--products <nykaa products csv>]
    python run.py eval-chat
    python run.py test
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))


def launch_app():
    try:
        import streamlit  # noqa: F401
    except ImportError:
        sys.exit("Streamlit is not installed: pip install -r requirements.txt")
    subprocess.run([sys.executable, "-m", "streamlit", "run", str(ROOT / "app" / "app.py")], check=False)


def main():
    ap = argparse.ArgumentParser(description="SkinSense launcher")
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("demo"); d.add_argument("--rebuild", action="store_true")
    d.add_argument("--products", type=int, default=1200); d.add_argument("--users", type=int, default=9000)
    d.add_argument("--no-app", action="store_true")
    sub.add_parser("app")
    sub.add_parser("train", add_help=False)
    sub.add_parser("train-vit", add_help=False)
    s = sub.add_parser("simulate"); s.add_argument("--out", default=str(ROOT / "data" / "simulated"))
    s.add_argument("--products", type=int, default=1200); s.add_argument("--users", type=int, default=9000)
    s.add_argument("--seed", type=int, default=7)
    sub.add_parser("import-india", add_help=False)
    sub.add_parser("import-nykaa", add_help=False)
    sub.add_parser("fetch-images", add_help=False)
    sub.add_parser("import-purplle", add_help=False)
    sub.add_parser("train-concerns", add_help=False)
    sub.add_parser("status", add_help=False)
    sub.add_parser("import-catalogue", add_help=False)
    sub.add_parser("eval-chat")
    sub.add_parser("test")
    a, extra = ap.parse_known_args()
    if extra and a.cmd not in ("train", "train-vit", "import-india", "import-nykaa", "fetch-images", "import-purplle", "train-concerns", "import-catalogue"):
        ap.error(f"unrecognized arguments: {' '.join(extra)}")

    if a.cmd == "demo":
        from skinsense.demo import build_demo, DEMO_BUNDLE
        if DEMO_BUNDLE.exists() and not a.rebuild:
            try:                                   # bundled models may come from other library versions
                from skinsense.engine import SkinSenseEngine
                SkinSenseEngine(DEMO_BUNDLE)
            except Exception as ex:
                print(f"Bundled models incompatible with your libraries ({type(ex).__name__}); retraining.")
                a.rebuild = True
        print("Building simulated demo..." if a.rebuild or not (ROOT / "models" / "demo_bundle.joblib").exists()
              else "Demo bundle found.")
        print("Bundle:", build_demo(a.products, a.users, force=a.rebuild))
        if not a.no_app:
            launch_app()
    elif a.cmd == "app":
        launch_app()
    elif a.cmd == "train":
        from skinsense.pipeline import main as train_main
        train_main(extra)
    elif a.cmd == "train-vit":
        subprocess.run([sys.executable, str(ROOT / "scripts" / "train_vit.py"), *extra], check=False)
    elif a.cmd == "simulate":
        from skinsense.simulate import simulate
        print(simulate(a.out, a.products, a.users, seed=a.seed))
    elif a.cmd == "import-india":
        from skinsense.import_india import main as import_main
        import_main(extra)
    elif a.cmd == "import-nykaa":
        from skinsense.import_nykaa import main as nykaa_main
        nykaa_main(extra)
    elif a.cmd == "import-catalogue":
        from skinsense.import_catalogue import main as catalogue_main
        catalogue_main(extra)
    elif a.cmd == "status":
        from skinsense.status import main as status_main
        status_main()
    elif a.cmd == "train-concerns":
        from skinsense.concern_model import main as concerns_main
        concerns_main(extra)
    elif a.cmd == "import-purplle":
        from skinsense.import_purplle import main as purplle_main
        purplle_main(extra)
    elif a.cmd == "fetch-images":
        from skinsense.fetch_images import main as images_main
        images_main(extra)
    elif a.cmd == "eval-chat":
        subprocess.run([sys.executable, str(ROOT / "scripts" / "eval_chat.py")], check=False)
    elif a.cmd == "test":
        subprocess.run([sys.executable, "-m", "pytest", "-q", str(ROOT / "tests")], check=False)


if __name__ == "__main__":
    main()
