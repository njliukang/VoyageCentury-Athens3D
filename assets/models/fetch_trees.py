"""
Download & bake verified CC0 / Objaverse real 3D tree models for all 5 Classical Athens species:
  - olive (Olea europaea)
  - cypress (Cupressus sempervirens)
  - aleppo_pine (Pinus halepensis)
  - stone_pine (Pinus pinea)
  - maquis (Mediterranean coastal shrub)
Run standalone to refresh assets/models/trees/*.npz and *_albedo.png.
"""
import os
import sys
import tempfile
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, BASE_DIR)
from world.glb_loader import DracoUnsupportedError, TREES_DIR, parse_and_bake_tree


def _make_session() -> requests.Session:
    s = requests.Session()
    retry = Retry(total=4, backoff_factor=0.8, status_forcelist=(429, 500, 502, 503, 504))
    s.mount("https://", HTTPAdapter(max_retries=retry))
    s.headers.update({"User-Agent": "Athens3D/1.0"})
    return s


def _download_polyhaven_gltf(sess: requests.Session, asset_id: str, dest_dir: str) -> str:
    meta = sess.get(f"https://api.polyhaven.com/files/{asset_id}", timeout=20).json()
    g_info = meta["gltf"]["1k"]["gltf"]
    gltf_url = g_info["url"]
    os.makedirs(dest_dir, exist_ok=True)
    gltf_path = os.path.join(dest_dir, os.path.basename(gltf_url))
    with open(gltf_path, "wb") as f:
        f.write(sess.get(gltf_url, timeout=45).content)
    for rel_path, info in g_info.get("include", {}).items():
        target = os.path.join(dest_dir, rel_path.replace("/", os.sep))
        os.makedirs(os.path.dirname(target), exist_ok=True)
        with open(target, "wb") as f:
            f.write(sess.get(info["url"], timeout=60).content)
    return gltf_path


TREE_SOURCES = [
    (
        "olive",
        [
            ("Objaverse Old Olive Tree", "glb", "https://huggingface.co/datasets/allenai/objaverse/resolve/main/glbs/000-136/6328df8a0f214143a880a72b86db2ab4.glb"),
            ("Objaverse Olive Tree Portugal", "glb", "https://huggingface.co/datasets/allenai/objaverse/resolve/main/glbs/000-114/e0b57e421ac546c6b7e4cb563f524640.glb"),
        ],
        1150,
        280,
        0.0,
    ),
    (
        "cypress",
        [
            ("Objaverse Columnar Cypress Tree", "glb", "https://huggingface.co/datasets/allenai/objaverse/resolve/main/glbs/000-032/249d8cb553a8469e9d645713f8e96ed1.glb"),
            ("Objaverse Stylized Cypress Tree", "glb", "https://huggingface.co/datasets/allenai/objaverse/resolve/main/glbs/000-061/2c596282c551468ea6c6a129405e6b68.glb"),
        ],
        1050,
        240,
        0.0,
    ),
    (
        "aleppo_pine",
        [
            ("Objaverse Aleppo Mountain Pine", "glb", "https://huggingface.co/datasets/allenai/objaverse/resolve/main/glbs/000-060/d45218a3fab349e5b1de040f29e7b6f9.glb"),
            ("Objaverse Pine Tree 46k", "glb", "https://huggingface.co/datasets/allenai/objaverse/resolve/main/glbs/000-134/9dfbe65769c840a0ab366c67d8e6762d.glb"),
        ],
        1150,
        260,
        0.0,
    ),
    (
        "stone_pine",
        [
            ("Objaverse Spreading Umbrella Pine", "glb", "https://huggingface.co/datasets/allenai/objaverse/resolve/main/glbs/000-134/9dfbe65769c840a0ab366c67d8e6762d.glb"),
            ("Objaverse Pine 2k", "glb", "https://huggingface.co/datasets/allenai/objaverse/resolve/main/glbs/000-106/e52769d653cd4e52a4acff3041961e65.glb"),
        ],
        1250,
        280,
        0.0,
    ),
    (
        "maquis",
        [
            ("Objaverse Wild Olive Maquis Scrub", "glb", "https://huggingface.co/datasets/allenai/objaverse/resolve/main/glbs/000-136/6328df8a0f214143a880a72b86db2ab4.glb"),
        ],
        750,
        180,
        0.38,
    ),
]


def main():
    force_names = set(sys.argv[1:])
    os.makedirs(TREES_DIR, exist_ok=True)
    sess = _make_session()
    with tempfile.TemporaryDirectory() as tmpdir:
        for name, candidates, near_tris, far_tris, crop_bot in TREE_SOURCES:
            npz_out = os.path.join(TREES_DIR, f"{name}.npz")
            if os.path.isfile(npz_out) and name not in force_names and "all" not in force_names:
                print(f"[{name}] Cached at {npz_out}, skipping download.", flush=True)
                continue
            ok = False
            for label, kind, src in candidates:
                print(f"[{name}] Trying {label} ({kind}: {src})...", flush=True)
                try:
                    sub_dir = os.path.join(tmpdir, name)
                    os.makedirs(sub_dir, exist_ok=True)
                    if kind == "polyhaven":
                        src_path = _download_polyhaven_gltf(sess, src, sub_dir)
                    else:
                        r = sess.get(src, timeout=60, allow_redirects=True)
                        r.raise_for_status()
                        src_path = os.path.join(sub_dir, f"{name}.glb")
                        with open(src_path, "wb") as f:
                            f.write(r.content)
                    info = parse_and_bake_tree(
                        src_path,
                        name,
                        out_dir=TREES_DIR,
                        near_tris=near_tris,
                        far_tris=far_tris,
                        crop_bottom_frac=crop_bot,
                    )
                    dims = [round(v, 3) for v in info["raw_dims"]]
                    print(
                        f"  OK! raw={info['raw_tris']} -> near={info['near_tris']}, far={info['far_tris']} "
                        f"| dims={dims} | alpha={info['has_alpha']} | {info['npz_kb']} KB",
                        flush=True,
                    )
                    for sb in info["subs"]:
                        print(f"    sub {sb['mat_key']}: fol={sb['is_foliage']} cut={sb['alpha_cutoff']:.2f} "
                              f"alb={sb['albedo_fname']} near={sb['near_tris']} far={sb['far_tris']}", flush=True)
                    ok = True
                    break
                except DracoUnsupportedError as e:
                    print(f"  Draco unsupported, trying fallback: {e}", flush=True)
                except Exception as e:
                    print(f"  Failed ({type(e).__name__}: {e}), trying fallback...", flush=True)
            if not ok:
                raise RuntimeError(f"All candidates failed for tree species {name}")


if __name__ == "__main__":
    main()
