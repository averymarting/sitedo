"""
Watermark / logo detector v7.4 - restored accuracy + integral-image speed
"""
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import time

import cv2
import numpy as np

# ------------------------------ SETTINGS ------------------------------
LOGO_FOLDER = "logos"
INPUT_FOLDER = "input"
OUTPUT_FOLDER = "output"

# Where to look first: (left, top, right, bottom) fractions 0-1.
SEARCH_REGION = (0.0, 0.0, 1.0, 0.40)

# Retries, strict -> loose:  (search_whole_image, threshold 0-1)
ATTEMPTS = [
    (False, 0.55),
    (False, 0.42),
    (True, 0.60),
    (True, 0.50),
]
MIN_COVER = 0.40            # at least this share of logo strokes must be found
BLUR_STRENGTH = 0.25        # blur amount (fraction of logo size)
BLUR_PADDING = 4            # extra pixels blurred around the detected logo
SAVE_ONLY_MATCHES = False   # True = only save images where logo was found
MIN_SCALE = 0.15            # smallest logo size (fraction of image width)
MAX_SCALE = 0.95            # largest logo size (fraction of image width)
WORKERS = max(1, os.cpu_count() or 1)
# ----------------------------------------------------------------------

BASE = Path(__file__).resolve().parent
EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
N_BINS = 8
SPREAD = np.ones((5, 5), np.uint8)
LMAX = np.ones((25, 25), np.uint8)
WORK_MAX_W, WORK_MIN_W = 640, 400
EARLY_ACCEPT = 0.85

HITS = {}


# ---------------------------------------------------------------- io
def read_image(path, flags=cv2.IMREAD_UNCHANGED):
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
        return cv2.imdecode(data, flags)
    except Exception:
        return None


def save_image(path, img):
    ext = Path(path).suffix.lower()
    params = [cv2.IMWRITE_JPEG_QUALITY, 92] if ext in (".jpg", ".jpeg") else []
    ok, buf = cv2.imencode(ext, img, params)
    if ok:
        buf.tofile(str(path))


# ----------------------------------------------------------- features
def gradient_bins(gray, boost):
    if boost:
        gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    g = cv2.GaussianBlur(gray, (3, 3), 0)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.magnitude(gx, gy)
    ang = np.arctan2(gy, gx) % np.pi
    bins = np.floor(ang / np.pi * N_BINS + 0.5).astype(np.int32) % N_BINS
    return bins, mag


def strong_points(mag, abs_min):
    return (mag > 0.3 * cv2.dilate(mag, LMAX)) & (mag > abs_min)


def feature_maps(gray):
    bins, mag = gradient_bins(gray, boost=True)
    strong = strong_points(mag, 15.0)
    B = [((bins == b) & strong).astype(np.float32) for b in range(N_BINS)]
    D = [cv2.dilate(x, SPREAD) for x in B]
    return [
        np.maximum(D[b], 0.5 * np.maximum(D[(b - 1) % N_BINS], D[(b + 1) % N_BINS]))
        for b in range(N_BINS)
    ]


def template_points(gray):
    bins, mag = gradient_bins(gray, boost=False)
    strong = strong_points(mag, max(8.0, 0.08 * float(mag.max())))
    T = [((bins == b) & strong).astype(np.float32) for b in range(N_BINS)]
    return T, np.array([t.sum() for t in T], dtype=np.float32)


# --------------------------------------------------------------- logo
def load_logo(path, debug=False):
    img = read_image(path)
    if img is None:
        raise SystemExit(f"Cannot read logo file: {path}")
    if img.ndim == 3 and img.shape[2] == 4 and img[:, :, 3].min() < 250:
        gray = img[:, :, 3]
        ys, xs = np.where(gray > 10)
        if len(xs) == 0:
            raise SystemExit(f"Logo is fully transparent: {path}")
        gray = gray[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    else:
        gray = img if img.ndim == 2 else cv2.cvtColor(img[:, :, :3], cv2.COLOR_BGR2GRAY)
    gray = np.ascontiguousarray(gray)
    aspect = gray.shape[0] / gray.shape[1]

    base_w = 200
    base = cv2.resize(gray, (base_w, max(8, int(base_w * aspect))), interpolation=cv2.INTER_CUBIC)
    T, nb = template_points(base)
    if nb.sum() < 40:
        raise SystemExit(
            f"No clear edges found in logo {Path(path).name}. "
            "Use a sharper / larger logo image."
        )
    if debug:
        vis = (np.clip(sum(T), 0, 1) * 255).astype(np.uint8)
        save_image(BASE / f"debug_{Path(path).stem}.png", vis)

    return {
        "name": Path(path).name,
        "gray": gray,
        "aspect": aspect,
        "weights": (nb / nb.sum()).astype(np.float32),
    }


# -------------------------------------------------------------- image
def prepare(img_bgr):
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    w0 = gray.shape[1]
    f = 1.0
    if w0 > WORK_MAX_W:
        f = WORK_MAX_W / w0
    elif w0 < WORK_MIN_W:
        f = WORK_MIN_W / w0
    if f != 1.0:
        gray = cv2.resize(
            gray,
            None,
            fx=f,
            fy=f,
            interpolation=cv2.INTER_AREA if f < 1 else cv2.INTER_CUBIC,
        )
    H, W = gray.shape
    pad = int(0.12 * W)
    g = cv2.copyMakeBorder(gray, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
    S = feature_maps(g)
    has_energy = [bool(s.max() > 0) for s in S]
    return {
        "f": f,
        "pad": pad,
        "W": W,
        "H": H,
        "S": S,
        "has_energy": has_energy,
        "regions": {},
    }


def region_maps(prep, whole):
    key = bool(whole or not SEARCH_REGION)
    if key not in prep["regions"]:
        W, H, pad = prep["W"], prep["H"], prep["pad"]
        if key:
            rx0, ry0, rx1, ry1 = 0, 0, W + 2 * pad, H + 2 * pad
        else:
            rx0, ry0 = int(SEARCH_REGION[0] * W), int(SEARCH_REGION[1] * H)
            rx1 = int(SEARCH_REGION[2] * W) + 2 * pad
            ry1 = int(SEARCH_REGION[3] * H) + 2 * pad
        S = [np.ascontiguousarray(s[ry0:ry1, rx0:rx1]) for s in prep["S"]]
        active_bins = {b for b in range(N_BINS) if prep["has_energy"][b] and S[b].max() > 0}
        prep["regions"][key] = (S, rx0, ry0, active_bins, {})
    return prep["regions"][key]


def get_wmap_integral(S, active_bins, logo, icache):
    name = logo["name"]
    if name not in icache:
        weights = logo["weights"]
        wmap = None
        for b in active_bins:
            w = float(weights[b])
            if w > 0.0:
                term = S[b] if w == 1.0 else S[b] * w
                wmap = term if wmap is None else wmap + term
        if wmap is None:
            wmap = np.zeros_like(S[0], dtype=np.float32)
        icache[name] = cv2.integral(wmap)
    return icache[name]


def search_logo(prep, logo, whole):
    S, rx0, ry0, active_bins, icache = region_maps(prep, whole)
    if not active_bins:
        return 0.0, None, 0.0

    rh, rw = S[0].shape
    W, pad, f = prep["W"], prep["pad"], prep["f"]
    w_int = get_wmap_integral(S, active_bins, logo, icache)
    gray, aspect = logo["gray"], logo["aspect"]
    done = {}

    def run(target_w):
        w = int(round(target_w))
        h = int(round(w * aspect))
        key = (w, h)
        if key in done:
            return done[key]
        res = None
        if 50 <= w < rw and 12 <= h < rh:
            t = cv2.resize(
                gray,
                (w, h),
                interpolation=cv2.INTER_AREA if w < gray.shape[1] else cv2.INTER_CUBIC,
            )
            T, nb = template_points(t)
            N = float(nb.sum())
            if N >= 40:
                cov = None
                for b in active_bins:
                    if nb[b] > 0:
                        m = cv2.matchTemplate(S[b], T[b], cv2.TM_CCORR)
                        cov = m if cov is None else cov + m
                if cov is not None:
                    cov = cov / N
                    ch, cw = cov.shape
                    E = (
                        w_int[h : h + ch, w : w + cw]
                        - w_int[:ch, w : w + cw]
                        - w_int[h : h + ch, :cw]
                        + w_int[:ch, :cw]
                    ).astype(np.float32) * (1.0 / float(w * h))
                    sc = (cov - E) / np.maximum(1.0 - E, 0.3)
                    sc[cov < MIN_COVER] = 0.0
                    _, best, _, loc = cv2.minMaxLoc(sc)
                    res = (float(best), float(cov[loc[1], loc[0]]), loc, w, h)
        done[key] = res
        return res

    coarse = np.geomspace(W * MIN_SCALE, W * MAX_SCALE, 14)
    results = [run(tw) for tw in coarse]
    scores = [r[0] if r else -1.0 for r in results]
    i = int(np.argmax(scores))
    for tw in np.geomspace(coarse[max(i - 1, 0)], coarse[min(i + 1, len(coarse) - 1)], 7):
        run(tw)

    cands = [r for r in done.values() if r]
    if not cands:
        return 0.0, None, 0.0
    sc, cov, loc, w, h = max(cands, key=lambda r: r[0])
    x = (loc[0] + rx0 - pad) / f
    y = (loc[1] + ry0 - pad) / f
    return sc, (x, y, w / f, h / f), cov


def detect(img, logos):
    prep = prepare(img)
    cache, top = {}, (0.0, None, "")
    order = sorted(range(len(logos)), key=lambda i: -HITS.get(i, 0))

    for whole, thr in ATTEMPTS:
        best = (0.0, None, -1, 0.0)
        for li in order:
            key = (whole, li)
            if key not in cache:
                cache[key] = search_logo(prep, logos[li], whole)
            sc, box, cov = cache[key]
            if sc > best[0]:
                best = (sc, box, li, cov)
            if sc >= EARLY_ACCEPT:
                break
        sc, box, li, cov = best
        label = (
            f"{'whole image' if whole else 'top area'} >= {thr}, "
            f"logo {logos[li]['name'] if li >= 0 else '-'}, cover {cov:.2f}"
        )
        if sc > top[0]:
            top = (sc, box, label)
        if box is not None and sc >= thr:
            HITS[li] = HITS.get(li, 0) + 1
            return True, sc, box, label
    return False, top[0], top[1], "no attempt passed"


def blur_box(img, box):
    ih, iw = img.shape[:2]
    x, y, w, h = box
    x1, y1 = max(0, int(x - BLUR_PADDING)), max(0, int(y - BLUR_PADDING))
    x2, y2 = min(iw, int(x + w + BLUR_PADDING)), min(ih, int(y + h + BLUR_PADDING))
    if x2 <= x1 or y2 <= y1:
        return
    k = max(15, int(max(x2 - x1, y2 - y1) * BLUR_STRENGTH)) | 1
    img[y1:y2, x1:x2] = cv2.GaussianBlur(img[y1:y2, x1:x2], (k, k), 0)


def main():
    t0 = time.perf_counter()
    input_dir, output_dir = BASE / INPUT_FOLDER, BASE / OUTPUT_FOLDER
    logo_dir = BASE / LOGO_FOLDER
    for d in (input_dir, output_dir, logo_dir):
        d.mkdir(exist_ok=True)

    logo_paths = sorted(p for p in logo_dir.iterdir() if p.suffix.lower() in EXTS)
    if not logo_paths and (BASE / "logo.png").exists():
        logo_paths = [BASE / "logo.png"]
    if not logo_paths:
        print(f"No logo found. Put your logo image(s) in: {logo_dir}")
        return
    files = sorted(p for p in input_dir.iterdir() if p.suffix.lower() in EXTS)
    if not files:
        print(f"No images found. Put your images in: {input_dir}")
        return

    logos = [load_logo(p, debug=True) for p in logo_paths]
    print(f"{len(logos)} logo version(s): {', '.join(l['name'] for l in logos)}")
    print(f"Scanning {len(files)} images with {WORKERS} thread(s)...\n")

    found = 0

    def process_one(path):
        p = Path(path)
        img = read_image(p, cv2.IMREAD_COLOR)
        if img is None:
            return p.name, None, 0.0, "unreadable"
        ok, score, box, how = detect(img, logos)
        if ok:
            blur_box(img, box)
        if ok or not SAVE_ONLY_MATCHES:
            save_image(output_dir / p.name, img)
        return p.name, ok, score, how

    def report(r):
        nonlocal found
        name, ok, score, how = r
        if ok:
            found += 1
            print(f"  MATCH  {name}  score {score:.2f}  [{how}]")
        elif ok is None:
            print(f"  skipped (unreadable): {name}")
        else:
            print(f"  -      {name}  best score {score:.2f}")

    if WORKERS > 1 and len(files) > 1:
        with ThreadPoolExecutor(max_workers=WORKERS) as ex:
            for r in ex.map(process_one, [str(p) for p in files]):
                report(r)
    else:
        for pth in files:
            report(process_one(pth))

    elapsed = time.perf_counter() - t0
    print(f"\nDone in {elapsed:.1f}s. {found} of {len(files)} images matched.\nOutput folder: {output_dir}")


if __name__ == "__main__":
    main()
