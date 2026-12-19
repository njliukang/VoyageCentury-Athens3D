"""
Download & bake verified HuggingFace Objaverse real museum 3D scans for all 6 Classical Athens temples.
Run standalone to refresh assets/models/statues/*.npz and *_albedo.png.
"""
import os
import sys
import tempfile
import requests

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, BASE_DIR)
from world.glb_loader import DracoUnsupportedError, STATUES_DIR, parse_and_bake_glb


STATUE_SOURCES = [
    (
        "athena_parthenos",
        [
            ("Nashville Parthenon Alan LeQuire Athena Parthenos", "https://huggingface.co/datasets/allenai/objaverse/resolve/main/glbs/000-058/09ad140fb2ce4c59a4d8fcae730c4526.glb"),
            ("Classical Museum Athena Statue", "https://huggingface.co/datasets/allenai/objaverse/resolve/main/glbs/000-004/13aeef293ae14570aed1c34b70e97177.glb"),
        ],
        52000,
    ),
    (
        "athena_promachos",
        [
            ("Classical Museum Standing Athena Statue", "https://huggingface.co/datasets/allenai/objaverse/resolve/main/glbs/000-004/13aeef293ae14570aed1c34b70e97177.glb"),
            ("Phidias Bronze Athena Lemnia Reconstruction", "https://huggingface.co/datasets/allenai/objaverse/resolve/main/glbs/000-091/e738ce61df4f47079fb93c136cbb44fc.glb"),
        ],
        62000,
    ),
    (
        "caryatid",
        [
            ("British Museum Erechtheion Caryatid", "https://huggingface.co/datasets/allenai/objaverse/resolve/main/glbs/000-027/d98b01ccbe464c21ba52312e78e65a55.glb"),
            ("Classical Museum Caryatid", "https://huggingface.co/datasets/allenai/objaverse/resolve/main/glbs/000-090/ef629d08018f467daaf41c7a5c20e885.glb"),
        ],
        42000,
    ),
    (
        "nike_victory",
        [
            ("Musee du Louvre Winged Victory of Samothrace", "https://huggingface.co/datasets/allenai/objaverse/resolve/main/glbs/000-140/c9f3ba56674a4cf3b2b11616290207ea.glb"),
            ("Nike of Samothrace Photogrammetry Scan", "https://huggingface.co/datasets/allenai/objaverse/resolve/main/glbs/000-075/51fdc0b0632749afbd67c943119f7bcc.glb"),
        ],
        36000,
    ),
    (
        "zeus_olympia",
        [
            ("Zeus Statue (Full Classical Sculpture)", "https://huggingface.co/datasets/allenai/objaverse/resolve/main/glbs/000-087/216d3aff33b9439f87bd0e79c677f9eb.glb"),
            ("3DHDScan Museum Zeus Statue", "https://huggingface.co/datasets/allenai/objaverse/resolve/main/glbs/000-072/a524bb3767a44d30b0dd02190568fae7.glb"),
        ],
        52000,
    ),
    (
        "hephaestus_vulcan",
        [
            ("Bronze Statue Apollo Belvedere Museum Scan", "https://huggingface.co/datasets/allenai/objaverse/resolve/main/glbs/000-043/9b67614ab3f9422d9f6c88fb4fdd60cc.glb"),
            ("3DHDScan Classical Zeus Sculpture", "https://huggingface.co/datasets/allenai/objaverse/resolve/main/glbs/000-072/a524bb3767a44d30b0dd02190568fae7.glb"),
            ("Phidias Bronze Athena Lemnia Reconstruction", "https://huggingface.co/datasets/allenai/objaverse/resolve/main/glbs/000-091/e738ce61df4f47079fb93c136cbb44fc.glb"),
        ],
        60000,
    ),
]


def main():
    force_names = set(sys.argv[1:])
    os.makedirs(STATUES_DIR, exist_ok=True)
    hdr = {"User-Agent": "Athens3D/1.0"}
    with tempfile.TemporaryDirectory() as tmpdir:
        for name, candidates, max_tris in STATUE_SOURCES:
            npz_out = os.path.join(STATUES_DIR, f"{name}.npz")
            if os.path.isfile(npz_out) and name not in force_names and "all" not in force_names:
                print(f"[{name}] Cached at {npz_out}, skipping download.", flush=True)
                continue
            ok = False
            for label, url in candidates:
                print(f"[{name}] Trying {label}: {url}", flush=True)
                try:
                    r = requests.get(url, headers=hdr, timeout=60, allow_redirects=True)
                    r.raise_for_status()
                    glb_path = os.path.join(tmpdir, f"{name}.glb")
                    with open(glb_path, "wb") as f:
                        f.write(r.content)
                    info = parse_and_bake_glb(glb_path, name, out_dir=STATUES_DIR, max_tris=max_tris)
                    dims = [round(v, 3) for v in info["raw_dims"]]
                    print(
                        f"  OK! tris={info['raw_tris']}->{info['baked_tris']} | dims={dims} | "
                        f"albedo={info['albedo']} | {info['npz_kb']} KB",
                        flush=True,
                    )
                    ok = True
                    break
                except DracoUnsupportedError as e:
                    print(f"  Draco unsupported, trying fallback: {e}", flush=True)
                except Exception as e:
                    print(f"  Failed ({type(e).__name__}: {e}), trying fallback...", flush=True)
            if not ok:
                raise RuntimeError(f"All candidates failed for statue {name}")


if __name__ == "__main__":
    main()
