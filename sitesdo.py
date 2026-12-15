#!/usr/bin/env python3
"""
sitesdo.py

1. Opens each listing page, auto-scrolls, and collects the gallery LINK and
   title from every ".item-post" element.
2. Opens each gallery and collects the full-size .jpg URLs (data-full-src) from
   "#eb-gallery", plus the tags from ".block-tags".
3. For each gallery: downloads ALL new images, (optionally) removes a watermark
   from the top-left / top-right corner, crops them, uploads them to
   <mega_folder>/<gallery title>/ (via rclone), logs
   File Name | Caption | Folder | Hashtags to a Google Sheet, then records the
   image URLs in urls_already_downloaded.txt at the ROOT of the Mega remote.

A URL is recorded only after its upload AND sheet row succeed, so anything
that fails is retried on the next run.

A gallery URL can also be passed directly instead of a listing page.

Usage:
    python sitesdo.py --url "https://example.com/page" --folder-name "MyFolder"
    python sitesdo.py --url "..." --folder-name "X" --watermark auto
    (--watermark: off | auto | left | right | both)
    (--wm-method: blur (default) | fill ; --wm-blur 30 = blur strength)

Env vars (GitHub Actions): PAGE_URL, MEGA_FOLDER_NAME, MAX_IDLE_SCROLLS,
MAX_ALBUMS, SPREADSHEET_ID, SHEET_TAB, DOWNLOAD_CONCURRENCY, UPLOAD_TRANSFERS,
RCLONE_CONFIG_PATH, RCLONE_REMOTE_NAME, GOOGLE_APPLICATION_CREDENTIALS,
WATERMARK_MODE, WM_METHOD, WM_BLUR, WM_WIDTH_PERCENT, WM_HEIGHT_PERCENT
"""

import argparse
import datetime
import math
import os
import re
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.parse import urljoin, urlparse

import cv2
import numpy as np
import requests
from PIL import Image, ImageFilter
from playwright.sync_api import sync_playwright
from google.oauth2.service_account import Credentials
from googleapiclient.discovery import build

SHEETS_SCOPES = ["https://www.googleapis.com/auth/spreadsheets"]
ITEM_SELECTOR = ".item-post"
GALLERY_SELECTOR = "#eb-gallery a.thumb-card, #eb-gallery a[data-full-src]"
TAG_SELECTOR = ".block-tags .tags a"
DOWNLOAD_DIR = Path("downloaded_images")
DEDUP_FILENAME = "urls_already_downloaded.txt"
DEDUP_LOCAL_PATH = Path(DEDUP_FILENAME)
GALLERY_IDLE_SCROLLS = 3

DEFAULT_SPREADSHEET_ID = "1OQns3xUPeTQslsw0FaD-a85DAM0Sc_L6BnaGDMqGPmY"
SHEET_HEADER = ["File Name", "Caption", "Folder", "Hashtags"]

# ---------------- CROP SETTINGS ----------------
CROP_BOTTOM = True
CROP_LEFT = True
CROP_RIGHT = True
CROP_TOP = False

TOLERANCE = 18            # general content sensitivity (0-255)
BOTTOM_TOLERANCE = 30     # stricter for bottom: ignores faint shadows/noise near the bottom
NOISE_PIXELS = 3          # min content pixels for a row/column to count
BOTTOM_NOISE_PIXELS = 8   # stricter for bottom rows

PADDING = 10              # padding for left/right/top
BOTTOM_PADDING = 0        # padding kept at bottom (0 = tightest)

EXTRA_BOTTOM_PERCENT = 4  # EXTRA crop from bottom, as % of image height (after detection)
EXTRA_BOTTOM_PX = 20      # plus this many extra pixels from the bottom

MIN_SIZE = 50
# -----------------------------------------------

# ------------- WATERMARK SETTINGS --------------
WM_MODES = ("off", "auto", "left", "right", "both")
WM_METHODS = ("blur", "fill")
WM_DEFAULT_METHOD = "blur"        # blur = Gaussian blur on the logo area | fill = repaint it
WM_DEFAULT_BLUR = 30.0            # Gaussian blur radius (same meaning as PIL GaussianBlur)
WM_DEFAULT_WIDTH_PERCENT = 32.0   # manual left/right/both: box width, % of image width
WM_DEFAULT_HEIGHT_PERCENT = 18.0  # manual left/right/both: box height, % of image height

# auto mode: images are measured as if they were WM_NORM_WIDTH px wide
WM_NORM_WIDTH = 1000
WM_PATCH_W = 380          # TOP strip only (in 1000-px-wide units): how far in from the corner we look
WM_PATCH_H = 110          # TOP strip only: how far down from the very top we look (not the whole image)
WM_MIN_IMAGES = 8         # images needed before auto mode trusts what it learned
WM_MIN_HITS = 0.50        # share of the learned logo outline an image must contain
WM_SHIFT = 6              # logo may sit a few px off between images: search +-6 px
WM_SHIFT_STEP = 2
WM_FORCE_SHARE = 0.40     # corner counts as 'logo present' if found in >=40% of a gallery's images
WM_FORCE_MIN_IMAGES = 4   # need at least this many images before forcing
WM_MASK_PAD = 6           # small padding around the logo shape (keeps blur off the photo)
WM_MAX_GAP = 30           # only keep logo parts within this many px (vertically) of the main logo text
WM_MIN_RECUR = 0.45       # an outline pixel must appear in >=45% of images to count as logo
WM_CORE_MIN_DELTA = 0.15  # outline pixels must recur clearly more than chance
WM_FSR_MAX_PIXELS = 60000 # bigger areas use the faster (lower quality) fill
WM_DEBUG_DIR = Path("wm_debug")
WM_DEBUG_SAMPLES = 8      # before/after pictures saved per run
# -----------------------------------------------

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
)

LISTING_JS = """
els => els.map(el => {
    const a = el.querySelector('a.wrap_image[href]')
           || el.querySelector('.info h2 a[href]')
           || el.querySelector('a[href]');
    const heading = el.querySelector('.info h2 a, h2.elips a, h2.elips');
    const img = el.querySelector('img');
    let title = heading ? heading.textContent.trim() : '';
    if (!title && img) title = (img.getAttribute('alt') || '').trim();
    return {href: a ? a.getAttribute('href') : null, title};
})
"""

GALLERY_JS = """
els => els.map(a => {
    const img = a.querySelector('img');
    return {
        full: a.getAttribute('data-full-src'),
        thumb: img ? img.getAttribute('src') : null,
        href: a.getAttribute('href')
    };
})
"""

TAGS_JS = "els => els.map(a => a.textContent.replace(/\\s+/g, ' ').trim()).filter(Boolean)"


def log(msg: str):
    ts = datetime.datetime.now().strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def env_float(name: str, default: float) -> float:
    raw = os.environ.get(name, "").strip()
    try:
        return float(raw) if raw else default
    except ValueError:
        return default


def parse_urls(raw: list[str]) -> list[str]:
    """Split on newlines and commas, drop blanks and duplicates."""
    urls = []
    for item in raw:
        for part in re.split(r"[\n,]", item):
            u = part.strip()
            if u and u not in urls:
                urls.append(u)
    return urls


def parse_args():
    p = argparse.ArgumentParser(description="Scrape galleries and upload to Mega.nz")
    p.add_argument("--url", action="append", default=None,
                   help="Listing or gallery URL. Repeatable; commas/newlines also work.")
    p.add_argument("--folder-name", default=os.environ.get("MEGA_FOLDER_NAME"),
                   help="Parent Mega folder; one subfolder is made per gallery")
    p.add_argument("--max-idle-scrolls", type=int,
                   default=int(os.environ.get("MAX_IDLE_SCROLLS") or 8))
    p.add_argument("--max-albums", type=int,
                   default=int(os.environ["MAX_ALBUMS"]) if os.environ.get("MAX_ALBUMS") else None,
                   help="Number of albums to download in full per run (blank = all)")
    p.add_argument("--spreadsheet-id",
                   default=os.environ.get("SPREADSHEET_ID", DEFAULT_SPREADSHEET_ID))
    p.add_argument("--sheet-tab", default=os.environ.get("SHEET_TAB") or None)
    p.add_argument("--download-concurrency", type=int,
                   default=int(os.environ.get("DOWNLOAD_CONCURRENCY") or 10))
    p.add_argument("--upload-transfers", type=int,
                   default=int(os.environ.get("UPLOAD_TRANSFERS") or 8))
    p.add_argument("--rclone-config",
                   default=os.environ.get("RCLONE_CONFIG_PATH", "rclone.conf"))
    p.add_argument("--rclone-remote",
                   default=os.environ.get("RCLONE_REMOTE_NAME", "mega"))

    # Optional watermark removal (OFF by default)
    p.add_argument("--watermark", choices=WM_MODES,
                   default=(os.environ.get("WATERMARK_MODE") or "off").strip().lower(),
                   help="off | auto (detect corner automatically) | left | right | both")
    p.add_argument("--wm-method", choices=WM_METHODS,
                   default=(os.environ.get("WM_METHOD") or WM_DEFAULT_METHOD).strip().lower(),
                   help="blur = blur the logo area | fill = repaint it from its surroundings")
    p.add_argument("--wm-blur", type=float,
                   default=env_float("WM_BLUR", WM_DEFAULT_BLUR),
                   help="blur strength (Gaussian radius) when --wm-method blur")
    p.add_argument("--wm-width-percent", type=float,
                   default=env_float("WM_WIDTH_PERCENT", WM_DEFAULT_WIDTH_PERCENT),
                   help="left/right/both only: box width as %% of image width")
    p.add_argument("--wm-height-percent", type=float,
                   default=env_float("WM_HEIGHT_PERCENT", WM_DEFAULT_HEIGHT_PERCENT),
                   help="left/right/both only: box height as %% of image height")

    args = p.parse_args()
    args.urls = parse_urls((args.url or []) + [os.environ.get("PAGE_URL", "")])
    if not args.urls:
        sys.exit("ERROR: at least one URL is required (--url or PAGE_URL env var)")
    if not args.folder_name:
        sys.exit("ERROR: --folder-name (or MEGA_FOLDER_NAME env var) is required")
    if not os.path.exists(args.rclone_config):
        sys.exit(f"ERROR: rclone config file not found at {args.rclone_config}")
    if args.wm_method not in WM_METHODS:
        sys.exit(f"ERROR: --wm-method must be one of {', '.join(WM_METHODS)}")
    if args.wm_blur <= 0:
        sys.exit("ERROR: --wm-blur must be greater than 0")
    if args.watermark not in WM_MODES:
        sys.exit(f"ERROR: --watermark must be one of {', '.join(WM_MODES)}")
    if not (0 < args.wm_width_percent <= 100 and 0 < args.wm_height_percent <= 100):
        sys.exit("ERROR: --wm-width-percent / --wm-height-percent must be between 0 and 100")
    return args


def is_jpg(url: str) -> bool:
    return urlparse(url).path.lower().endswith((".jpg", ".jpeg"))


def safe_name(name: str) -> str:
    """Make a title usable as a folder name."""
    cleaned = re.sub(r'[\\/:*?"<>|\x00-\x1f\[\]]+', " ", name)
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" .")
    return cleaned[:100].strip(" .") or "Untitled"


def to_hashtags(tags: list[str]) -> str:
    """['Pasta Primavera', 'Italian'] -> '#PastaPrimavera #Italian'"""
    result = []
    for tag in tags:
        words = re.findall(r"\w+", tag)
        if not words:
            continue
        joined = words[0] if len(words) == 1 else "".join(w[:1].upper() + w[1:] for w in words)
        if f"#{joined}" not in result:
            result.append(f"#{joined}")
    return " ".join(result)


# ---------------------------------------------------------------------------
# Scraping
# ---------------------------------------------------------------------------

def open_page(page, url: str):
    page.goto(url, wait_until="domcontentloaded", timeout=60000)
    page.wait_for_timeout(1500)


def scroll_collect(page, selector: str, js: str, key, max_idle: int) -> list:
    """Scroll until no new items appear for `max_idle` rounds."""
    found = {}
    idle = 0
    while idle < max_idle:
        before = len(found)
        for item in page.eval_on_selector_all(selector, js):
            k = key(item)
            if k:
                found.setdefault(k, item)
        idle = idle + 1 if len(found) == before else 0

        page.evaluate("window.scrollTo(0, document.body.scrollHeight)")
        try:
            page.wait_for_load_state("networkidle", timeout=5000)
        except Exception:
            pass
        page.wait_for_timeout(1000)
    return list(found.values())


def find_galleries(page, url: str, max_idle: int) -> list[tuple[str, str]]:
    """Return [(gallery_url, title)] for one input URL."""
    open_page(page, url)
    if page.query_selector(GALLERY_SELECTOR):
        log("  This is already a gallery page.")
        return [(url, "")]

    items = scroll_collect(page, ITEM_SELECTOR, LISTING_JS, lambda i: i.get("href"), max_idle)
    galleries = []
    for item in items:
        href = (item.get("href") or "").strip()
        if not href or href.startswith(("#", "javascript:")):
            continue
        galleries.append((urljoin(page.url, href), item.get("title") or ""))
    return galleries


def scrape_gallery(page, url: str, listing_title: str) -> dict:
    """Return {title, images: [urls], hashtags} for one gallery."""
    open_page(page, url)
    try:
        page.wait_for_selector(GALLERY_SELECTOR, timeout=15000, state="attached")
    except Exception:
        return {"title": listing_title, "images": [], "hashtags": ""}

    items = scroll_collect(
        page, GALLERY_SELECTOR, GALLERY_JS,
        lambda i: i.get("full") or i.get("thumb"), GALLERY_IDLE_SCROLLS,
    )

    images = []
    for item in items:
        src = item.get("full")
        if not src and item.get("thumb"):
            # .../tn_00_400.jpg -> .../00.jpg
            src = re.sub(r"/tn_(\w+?)_\d+(\.jpe?g)", r"/\1\2", item["thumb"])
        if not src:
            continue
        src = urljoin(page.url, src.strip())
        if is_jpg(src) and src not in images:
            images.append(src)

    title = listing_title
    if not title:
        h1 = page.query_selector("h1")
        title = h1.inner_text().strip() if h1 else ""
    if not title:
        title = os.path.basename(urlparse(url).path.rstrip("/")).replace("-", " ")

    tags = page.eval_on_selector_all(TAG_SELECTOR, TAGS_JS)
    if not tags and items and items[0].get("href"):
        # Some sites only show tags on the single-photo page
        try:
            open_page(page, urljoin(url, items[0]["href"]))
            tags = page.eval_on_selector_all(TAG_SELECTOR, TAGS_JS)
        except Exception as e:
            log(f"  Could not open photo page for tags: {e}")

    return {"title": title, "images": images, "hashtags": to_hashtags(tags)}


# ---------------------------------------------------------------------------
# Downloading
# ---------------------------------------------------------------------------

def file_name_for(src: str) -> str:
    """.../5619/00.jpg -> 5619_00.jpg, so albums never overwrite each other."""
    parts = [p for p in urlparse(src).path.split("/") if p]
    return safe_name("_".join(parts[-2:]))


def download_one(src: str, folder: Path, referer: str, max_retries: int = 3) -> Path:
    dest = folder / file_name_for(src)
    part = dest.with_name(dest.name + ".part")
    headers = {"User-Agent": USER_AGENT, "Referer": referer}
    for attempt in range(1, max_retries + 1):
        try:
            with requests.get(src, headers=headers, timeout=30, stream=True) as resp:
                resp.raise_for_status()
                with open(part, "wb") as f:
                    for chunk in resp.iter_content(8192):
                        f.write(chunk)
            part.replace(dest)
            return dest
        except Exception:
            part.unlink(missing_ok=True)
            if attempt == max_retries:
                raise
            time.sleep(1.5 * attempt)


def download_images(urls: list[str], folder: Path, referer: str, concurrency: int) -> list:
    """Return [(path, source_url)] for successful downloads, in gallery order."""
    folder.mkdir(parents=True, exist_ok=True)
    saved = {}
    with ThreadPoolExecutor(max_workers=concurrency) as ex:
        futures = {ex.submit(download_one, u, folder, referer): u for u in urls}
        for future in as_completed(futures):
            src = futures[future]
            try:
                saved[src] = future.result()
            except Exception as e:
                log(f"  FAILED to download {src}: {e}")
    return [(saved[u], u) for u in urls if u in saved]


# ---------------------------------------------------------------------------
# Cropping
# ---------------------------------------------------------------------------

def detect_background(arr):
    h, w, _ = arr.shape
    s = max(2, min(h, w) // 50)
    patches = [
        arr[h - s:h, 0:s].reshape(-1, 3),
        arr[h - s:h, w - s:w].reshape(-1, 3),
    ]
    return np.median(np.vstack(patches), axis=0)


def find_crop_box(img):
    arr = np.asarray(img.convert("RGB")).astype(np.int16)
    h, w, _ = arr.shape
    bg = detect_background(arr)
    diff = np.abs(arr - bg).max(axis=2)

    content = diff > TOLERANCE
    content_bottom = diff > BOTTOM_TOLERANCE

    rows = np.where(content.sum(axis=1) >= NOISE_PIXELS)[0]
    cols = np.where(content.sum(axis=0) >= NOISE_PIXELS)[0]
    rows_b = np.where(content_bottom.sum(axis=1) >= BOTTOM_NOISE_PIXELS)[0]

    if rows.size == 0 or cols.size == 0:
        return (0, 0, w, h)

    left = max(cols[0] - PADDING, 0) if CROP_LEFT else 0
    right = min(cols[-1] + 1 + PADDING, w) if CROP_RIGHT else w
    top = max(rows[0] - PADDING, 0) if CROP_TOP else 0

    if CROP_BOTTOM:
        last = rows_b[-1] if rows_b.size else rows[-1]
        bottom = min(last + 1 + BOTTOM_PADDING, h)
        extra = int(h * EXTRA_BOTTOM_PERCENT / 100) + EXTRA_BOTTOM_PX
        bottom -= extra
    else:
        bottom = h

    if (right - left) < MIN_SIZE or (bottom - top) < MIN_SIZE:
        return (0, 0, w, h)

    return (int(left), int(top), int(right), int(bottom))


# ---------------------------------------------------------------------------
# Optional watermark removal (top-left / top-right corners)
# ---------------------------------------------------------------------------
#
# auto  : learns the logo from the images themselves. The same logo sits at the
#         same spot in every image, so its outline shows up again and again at the
#         same pixels, while real picture content does not. From that the script
#         builds a padded box around the whole logo and, for every image, checks
#         each top corner (with a small position tolerance) to see if the logo is
#         there. If a corner is found in enough images of a gallery, it is
#         blurred in ALL images of that gallery.
# left / right / both : fills a fixed box in those corners (no detection).

CORNERS = ("left", "right")
_K3 = np.ones((3, 3), np.uint8)


def _ellipse(size: int):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))


def _corner_box(w: int, h: int, corner: str):
    """(x0, rw, rh) of the corner search area in real pixels, or None if too small."""
    s = WM_NORM_WIDTH / w
    if h * s < WM_PATCH_H:
        return None
    rw = min(w, max(1, round(WM_PATCH_W / s)))
    rh = min(h, max(1, round(WM_PATCH_H / s)))
    return (0 if corner == "left" else w - rw), rw, rh


def _corner_edges(gray, corner: str):
    """Edge map (bool) of one corner, at the normalised scale. None if unusable."""
    h, w = gray.shape
    box = _corner_box(w, h, corner)
    if box is None:
        return None
    x0, rw, rh = box
    patch = gray[0:rh, x0:x0 + rw]
    interp = cv2.INTER_AREA if rw > WM_PATCH_W else cv2.INTER_LINEAR
    patch = cv2.resize(patch, (WM_PATCH_W, WM_PATCH_H), interpolation=interp)
    edges = cv2.Canny(cv2.GaussianBlur(patch, (3, 3), 0), 50, 150)
    edges = cv2.dilate(edges, _K3) > 0
    edges[:4, :] = False
    edges[-4:, :] = False
    edges[:, :4] = False
    edges[:, -4:] = False
    return edges


def inpaint_with_mask(rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Fill the masked pixels from their surroundings (works on a small window only)."""
    h, w = mask.shape
    ys, xs = np.nonzero(mask)
    if ys.size == 0:
        return rgb
    pad = max(24, int(0.04 * w))
    y0, y1 = max(0, ys.min() - pad), min(h, ys.max() + 1 + pad)
    x0, x1 = max(0, xs.min() - pad), min(w, xs.max() + 1 + pad)
    roi = np.ascontiguousarray(rgb[y0:y1, x0:x1])
    m = ((mask[y0:y1, x0:x1] > 0).astype(np.uint8)) * 255
    m = cv2.dilate(m, _K3)  # also catch anti-aliased edges

    filled = None
    if hasattr(cv2, "xphoto") and cv2.countNonZero(m) <= WM_FSR_MAX_PIXELS:
        try:  # texture-aware fill (continues leaves, hair, bricks...) - no smears
            dst = np.zeros_like(roi)
            cv2.xphoto.inpaint(roi, cv2.bitwise_not(m), dst, cv2.xphoto.INPAINT_FSR_FAST)
            if dst[m > 0].any():
                filled = np.where(m[..., None] > 0, dst, roi)
        except Exception:
            filled = None
    if filled is None:  # fallback: plain OpenCV fill
        filled = cv2.inpaint(roi, m, 3, cv2.INPAINT_TELEA)

    # soft edge so the repaired area melts into the photo
    soft = cv2.GaussianBlur(cv2.dilate(m, _K3).astype(np.float32) / 255.0, (0, 0), 1.5)
    soft = np.clip(soft * 1.3, 0, 1)[..., None]
    blended = filled.astype(np.float32) * soft + roi.astype(np.float32) * (1 - soft)

    out = rgb.copy()
    out[y0:y1, x0:x1] = np.clip(blended + 0.5, 0, 255).astype(np.uint8)
    return out


def blur_with_mask(rgb: np.ndarray, mask: np.ndarray, radius: float) -> np.ndarray:
    """Gaussian-blur ONLY the masked area (nothing is filled or repainted)."""
    h, w = mask.shape
    ys, xs = np.nonzero(mask)
    if ys.size == 0:
        return rgb
    pad = int(radius * 3) + 8  # context so the blur is smooth right up to the mask edge
    y0, y1 = max(0, ys.min() - pad), min(h, ys.max() + 1 + pad)
    x0, x1 = max(0, xs.min() - pad), min(w, xs.max() + 1 + pad)
    roi = np.ascontiguousarray(rgb[y0:y1, x0:x1])
    blurred = np.array(Image.fromarray(roi).filter(ImageFilter.GaussianBlur(radius)))

    m = ((mask[y0:y1, x0:x1] > 0).astype(np.uint8)) * 255
    m = cv2.dilate(m, _K3)
    soft = cv2.GaussianBlur(m.astype(np.float32) / 255.0, (0, 0), 2.0)  # soft edge
    soft = np.clip(soft * 1.2, 0, 1)[..., None]
    mixed = blurred.astype(np.float32) * soft + roi.astype(np.float32) * (1 - soft)

    out = rgb.copy()
    out[y0:y1, x0:x1] = np.clip(mixed + 0.5, 0, 255).astype(np.uint8)
    return out


class WatermarkTool:
    """Builds a removal mask for each image (auto-detected or fixed box) and applies it."""

    def __init__(self, mode: str, w_pct: float, h_pct: float,
                 method: str = WM_DEFAULT_METHOD, blur: float = WM_DEFAULT_BLUR):
        self.mode = mode
        self.method = method
        self.blur = blur
        self.w_pct = w_pct
        self.h_pct = h_pct
        self.enabled = mode != "off"
        self.edge_sum = {c: np.zeros((WM_PATCH_H, WM_PATCH_W), np.float32) for c in CORNERS}
        self.n = 0
        self.models = {}
        self.samples_saved = 0

    # ---- auto mode: learning ------------------------------------------------
    def _learn(self, paths):
        for path in paths:
            gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
            if gray is None:
                continue
            maps = {c: _corner_edges(gray, c) for c in CORNERS}
            if any(m is None for m in maps.values()):
                continue
            for c in CORNERS:
                self.edge_sum[c] += maps[c]
            self.n += 1
        self._build_models()

    def _build_models(self):
        self.models = {}
        if self.n < WM_MIN_IMAGES:
            return
        for c in CORNERS:
            avg = self.edge_sum[c] / self.n
            base = float(avg.mean())
            thr = base + max(WM_CORE_MIN_DELTA, 3.5 * math.sqrt(base * (1 - base) / self.n))
            # a real logo repeats in (almost) every image; photo content does not
            core = (avg > thr) & (avg >= WM_MIN_RECUR)

            # drop long straight lines (picture border / frame) - never part of a logo
            colf = (core.mean(axis=0) > 0.6).astype(np.uint8).reshape(1, -1)
            rowf = (core.mean(axis=1) > 0.6).astype(np.uint8).reshape(-1, 1)
            colf = cv2.dilate(colf, np.ones((1, 5), np.uint8)).ravel() > 0
            rowf = cv2.dilate(rowf, np.ones((5, 1), np.uint8)).ravel() > 0
            core[:, colf] = False
            core[rowf, :] = False

            # join letters into word blobs, drop specks and thin lines
            closed = cv2.morphologyEx(core.astype(np.uint8), cv2.MORPH_CLOSE, _ellipse(11))
            count, labels, stats, _ = cv2.connectedComponentsWithStats(closed)
            comps = [i for i in range(1, count)
                     if stats[i, cv2.CC_STAT_AREA] >= 100
                     and stats[i, cv2.CC_STAT_WIDTH] >= 12
                     and stats[i, cv2.CC_STAT_HEIGHT] <= 3 * stats[i, cv2.CC_STAT_WIDTH]]
            if not comps:
                continue

            # keep only parts close (vertically) to the main logo text
            main = max(comps, key=lambda i: stats[i, cv2.CC_STAT_AREA])
            my0 = int(stats[main, cv2.CC_STAT_TOP])
            my1 = my0 + int(stats[main, cv2.CC_STAT_HEIGHT])
            keep_ids = []
            for i in comps:
                cy0 = int(stats[i, cv2.CC_STAT_TOP])
                cy1 = cy0 + int(stats[i, cv2.CC_STAT_HEIGHT])
                if cy1 >= my0 - WM_MAX_GAP and cy0 <= my1 + WM_MAX_GAP:
                    keep_ids.append(i)
            core &= np.isin(labels, keep_ids)
            if int(core.sum()) < 100:
                continue

            # mask = filled outline of each logo part + a small pad (no big rectangle)
            shape = np.zeros((WM_PATCH_H, WM_PATCH_W), np.uint8)
            for i in keep_ids:
                pts = cv2.findNonZero((labels == i).astype(np.uint8))
                cv2.fillConvexPoly(shape, cv2.convexHull(pts), 255)
            shape = cv2.morphologyEx(shape, cv2.MORPH_CLOSE, _ellipse(25))
            mask = cv2.dilate(shape, _ellipse(2 * WM_MASK_PAD + 1))

            # drop any small leftover islands (these would show up as blur "dots")
            n2, lab2, st2, _ = cv2.connectedComponentsWithStats((mask > 0).astype(np.uint8))
            if n2 > 2:
                areas = st2[1:, cv2.CC_STAT_AREA]
                good = [1 + k for k, ar in enumerate(areas) if ar >= 0.25 * areas.max()]
                mask = np.isin(lab2, good).astype(np.uint8) * 255

            ys, xs = np.nonzero(core)
            self.models[c] = {"core": core, "mask": mask, "ys": ys, "xs": xs}
            self._save_model_debug(c, avg, mask)

    def _save_model_debug(self, corner, avg, mask):
        try:
            WM_DEBUG_DIR.mkdir(exist_ok=True)
            heat = np.clip(avg * 255, 0, 255).astype(np.uint8)
            both = np.hstack([heat, mask])
            cv2.imwrite(str(WM_DEBUG_DIR / f"learned_{corner}.png"), both)
        except Exception:
            pass

    # ---- auto mode: detection (tolerant to small position shifts) -----------
    def _detect(self, gray):
        """Return [(corner, score)] for corners where the learned logo is present."""
        found = []
        for corner, model in self.models.items():
            edges = _corner_edges(gray, corner)
            if edges is None:
                continue
            ys, xs = model["ys"], model["xs"]
            total = float(len(ys))
            best = 0.0
            for dy in range(-WM_SHIFT, WM_SHIFT + 1, WM_SHIFT_STEP):
                yy = ys + dy
                ok_y = (yy >= 0) & (yy < WM_PATCH_H)
                for dx in range(-WM_SHIFT, WM_SHIFT + 1, WM_SHIFT_STEP):
                    xx = xs + dx
                    ok = ok_y & (xx >= 0) & (xx < WM_PATCH_W)
                    hits = float(edges[yy[ok], xx[ok]].sum()) / total
                    if hits > best:
                        best = hits
            density = float(edges.mean())
            if best >= max(WM_MIN_HITS, density + 0.20):
                found.append((corner, best))
        return found

    def _auto_masks(self, paths):
        self._learn(paths)
        if not self.models:
            log(f"  Watermark auto: no logo learned yet ({self.n} image(s) seen, "
                f"need {WM_MIN_IMAGES}+ with a repeating logo). Left untouched.")
            return {}

        # pass 1: look for the logo in the TOP strip of every image
        info = {}
        counts = {c: 0 for c in CORNERS}
        for path in paths:
            gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
            if gray is None:
                continue
            h, w = gray.shape
            hit = {c for c, _ in self._detect(gray)}
            for c in hit:
                counts[c] += 1
            info[path] = (w, h, hit)

        # pass 2: a corner is only blurred if the logo is really there in this gallery.
        # A corner with only a few random hits is ignored (that is what made dots).
        big = len(info) >= WM_FORCE_MIN_IMAGES
        confirmed = {c for c in self.models
                     if big and counts[c] / len(info) >= WM_FORCE_SHARE}

        masks = {}
        applied = {c: 0 for c in CORNERS}
        for path, (w, h, hit) in info.items():
            mask = np.zeros((h, w), np.uint8)
            corners = confirmed if big else hit
            for corner in corners:
                if corner not in self.models:
                    continue
                box = _corner_box(w, h, corner)
                if box is None:
                    continue
                x0, rw, rh = box
                part = cv2.resize(self.models[corner]["mask"], (rw, rh),
                                  interpolation=cv2.INTER_LINEAR)
                mask[0:rh, x0:x0 + rw] |= (part > 127).astype(np.uint8) * 255
                applied[corner] += 1
            if mask.any():
                masks[path] = mask

        log(f"  Watermark auto: top strip checked in {len(info)} image(s); "
            f"logo seen L {counts['left']} / R {counts['right']}; "
            f"blurred L {applied['left']} / R {applied['right']}"
            f"{' (confirmed: ' + ', '.join(sorted(confirmed)) + ')' if confirmed else ' (no corner confirmed)'}; "
            f"learned from {self.n} image(s).")
        return masks

    # ---- manual modes -------------------------------------------------------
    def _box_masks(self, paths):
        masks = {}
        for path in paths:
            try:
                with Image.open(path) as img:
                    w, h = img.size
            except Exception:
                continue
            bw = max(1, int(w * self.w_pct / 100))
            bh = max(1, int(h * self.h_pct / 100))
            mask = np.zeros((h, w), np.uint8)
            if self.mode in ("left", "both"):
                mask[0:bh, 0:bw] = 255
            if self.mode in ("right", "both"):
                mask[0:bh, w - bw:w] = 255
            masks[path] = mask
        return masks

    # ---- public -------------------------------------------------------------
    def masks_for(self, saved: list) -> dict:
        """{file path: mask} for the images that need cleaning."""
        if not self.enabled:
            return {}
        paths = [p for p, _ in saved]
        try:
            return self._auto_masks(paths) if self.mode == "auto" else self._box_masks(paths)
        except Exception as e:
            log(f"  Watermark detection failed, images left untouched: {e}")
            return {}

    def clean(self, name: str, img, mask):
        before = np.array(img.convert("RGB"))
        if self.method == "blur":
            after = blur_with_mask(before, mask, self.blur)
        else:
            after = inpaint_with_mask(before, mask)
        self._save_sample(name, before, after, mask)
        return Image.fromarray(after)

    def _save_sample(self, name, before, after, mask):
        if self.samples_saved >= WM_DEBUG_SAMPLES:
            return
        try:
            ys, xs = np.nonzero(mask)
            pad = 30
            y0, y1 = max(0, ys.min() - pad), min(mask.shape[0], ys.max() + pad)
            x0, x1 = max(0, xs.min() - pad), min(mask.shape[1], xs.max() + pad)
            pair = np.hstack([before[y0:y1, x0:x1], after[y0:y1, x0:x1]])
            WM_DEBUG_DIR.mkdir(exist_ok=True)
            Image.fromarray(pair).save(WM_DEBUG_DIR / f"before_after_{Path(name).stem}.jpg",
                                       quality=90)
            self.samples_saved += 1
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Cropping + watermark removal, one save per image
# ---------------------------------------------------------------------------

def crop_images(saved: list, wm: "WatermarkTool | None" = None) -> list:
    """Remove watermarks (optional), crop and save each file in place.

    Files that fail are deleted, never uploaded.
    """
    masks = wm.masks_for(saved) if wm and wm.enabled else {}
    cropped_ok = []
    for path, src in saved:
        try:
            with Image.open(path) as img:
                img.load()
                work = img.convert("RGB")
                before = img.size
            mask = masks.get(path)
            cleaned = mask is not None and mask.any()
            if cleaned:
                work = wm.clean(path.name, work, mask)
            cropped = work.crop(find_crop_box(work)).convert("RGB")
            cropped.save(path, format="JPEG", quality=95, subsampling=0)
            tag = ""
            if cleaned:
                tag = " + watermark " + ("blurred" if wm.method == "blur" else "filled")
            log(f"  cropped{tag} {path.name}: {before} -> {cropped.size}")
            cropped_ok.append((path, src))
        except Exception as e:
            log(f"  FAILED to crop {path.name}: {e}")
            path.unlink(missing_ok=True)
    return cropped_ok


# ---------------------------------------------------------------------------
# Mega.nz (via rclone)
# ---------------------------------------------------------------------------

def rclone(config: str, *args: str):
    return subprocess.run(["rclone", "--config", config, *args], capture_output=True, text=True)


def pull_dedup_file(root: str, config: str):
    """Abort on errors, so a network blip can never wipe the history on Mega."""
    listing = rclone(config, "lsf", root, "--files-only", "--max-depth", "1")
    if listing.returncode != 0:
        sys.exit(f"ERROR: cannot list Mega root: {listing.stderr.strip()[-500:]}")
    if DEDUP_FILENAME not in listing.stdout.splitlines():
        log("No urls_already_downloaded.txt on Mega yet - starting fresh.")
        DEDUP_LOCAL_PATH.write_text("")
        return
    result = rclone(config, "copyto", f"{root}{DEDUP_FILENAME}", str(DEDUP_LOCAL_PATH))
    if result.returncode != 0:
        sys.exit(f"ERROR: cannot pull {DEDUP_FILENAME}: {result.stderr.strip()[-500:]}")


def record_urls(urls: list[str], root: str, config: str) -> bool:
    text = DEDUP_LOCAL_PATH.read_text()
    if text and not text.endswith("\n"):
        text += "\n"
    DEDUP_LOCAL_PATH.write_text(text + "".join(u + "\n" for u in urls))
    result = rclone(config, "copyto", str(DEDUP_LOCAL_PATH), f"{root}{DEDUP_FILENAME}")
    if result.returncode != 0:
        log(f"  Failed to update {DEDUP_FILENAME}: {result.stderr.strip()[-500:]}")
    return result.returncode == 0


def upload_folder(local: Path, target: str, config: str, transfers: int) -> bool:
    result = rclone(
        config, "copy", str(local), target,
        "--transfers", str(transfers), "--retries", "5", "--low-level-retries", "10",
        "--contimeout", "30s", "--timeout", "300s",
    )
    if result.returncode != 0:
        log(f"  rclone copy failed: {result.stderr.strip()[-800:]}")
    return result.returncode == 0


# ---------------------------------------------------------------------------
# Google Sheets
# ---------------------------------------------------------------------------

class Sheet:
    def __init__(self, spreadsheet_id: str, tab: str):
        creds_path = os.environ.get("GOOGLE_APPLICATION_CREDENTIALS", "google_creds.json")
        if not os.path.exists(creds_path):
            sys.exit(f"ERROR: Google credentials file not found at {creds_path}")
        creds = Credentials.from_service_account_file(creds_path, scopes=SHEETS_SCOPES)
        self.api = build("sheets", "v4", credentials=creds).spreadsheets()
        self.id = spreadsheet_id
        self.tab = re.sub(r"[\[\]*?/\\:]", "_", tab).strip()[:100] or "Sheet"
        self.ref = "'" + self.tab.replace("'", "''") + "'"
        self._prepare()

    def _prepare(self):
        meta = self.api.get(spreadsheetId=self.id).execute()
        if self.tab not in [s["properties"]["title"] for s in meta.get("sheets", [])]:
            self.api.batchUpdate(
                spreadsheetId=self.id,
                body={"requests": [{"addSheet": {"properties": {"title": self.tab}}}]},
            ).execute()
        header = self.api.values().get(
            spreadsheetId=self.id, range=f"{self.ref}!A1:D1"
        ).execute().get("values", [[]])[0]
        # Write a new header, or extend the old two-column one
        if header in ([], SHEET_HEADER[:2]):
            self.api.values().update(
                spreadsheetId=self.id, range=f"{self.ref}!A1:D1",
                valueInputOption="RAW", body={"values": [SHEET_HEADER]},
            ).execute()

    def append(self, rows: list) -> bool:
        try:
            self.api.values().append(
                spreadsheetId=self.id, range=f"{self.ref}!A:D",
                valueInputOption="RAW", insertDataOption="INSERT_ROWS",
                body={"values": rows},
            ).execute(num_retries=5)
            return True
        except Exception as e:
            log(f"  Failed to write to Google Sheet: {e}")
            return False


# ---------------------------------------------------------------------------

def main():
    args = parse_args()
    root = f"{args.rclone_remote}:"
    parent = args.folder_name.strip("/")

    wm = WatermarkTool(args.watermark, args.wm_width_percent, args.wm_height_percent,
                       args.wm_method, args.wm_blur)
    log(f"Watermark: {args.watermark.upper()}"
        + (f" ({args.wm_method}, blur {args.wm_blur:g})" if args.watermark != "off"
           and args.wm_method == "blur" else ""))

    # Set up the sheet first, so bad credentials fail before any scraping
    sheet = None
    if args.spreadsheet_id:
        sheet = Sheet(args.spreadsheet_id, args.sheet_tab or parent)

    pull_dedup_file(root, args.rclone_config)
    done = {l.strip() for l in DEDUP_LOCAL_PATH.read_text().splitlines() if l.strip()}
    log(f"{len(done)} URL(s) already recorded as downloaded.")

    albums_done = 0
    seen_galleries = set()
    folders = {}  # folder name (lowercase) -> gallery URL
    failures = 0
    total = 0

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page(user_agent=USER_AGENT)

        galleries = []
        for url in args.urls:
            log(f"=== Listing: {url}")
            try:
                found = find_galleries(page, url, args.max_idle_scrolls)
            except Exception as e:
                log(f"  FAILED to read listing: {e}")
                failures += 1
                continue
            log(f"  {len(found)} gallery link(s) found.")
            for gallery_url, title in found:
                if gallery_url not in seen_galleries:
                    seen_galleries.add(gallery_url)
                    galleries.append((gallery_url, title))

        for i, (gallery_url, listing_title) in enumerate(galleries, 1):
            if args.max_albums and albums_done >= args.max_albums:
                log(f"Album limit of {args.max_albums} reached. Stopping.")
                break

            log(f"=== Gallery {i}/{len(galleries)}: {gallery_url}")
            try:
                data = scrape_gallery(page, gallery_url, listing_title)
            except Exception as e:
                log(f"  FAILED to scrape: {e}")
                failures += 1
                continue

            if not data["images"]:
                log("  No images in #eb-gallery, skipping.")
                continue

            new = [u for u in data["images"] if u not in done]
            log(f"  '{data['title']}': {len(data['images'])} images, {len(new)} new. "
                f"Tags: {data['hashtags'] or '(none found)'}")
            if not new:
                continue

            folder = safe_name(data["title"])
            if folders.setdefault(folder.lower(), gallery_url) != gallery_url:
                slug = os.path.basename(urlparse(gallery_url).path.rstrip("/"))
                folder = safe_name(f"{folder[:60]} ({slug[:35]})")

            local = DOWNLOAD_DIR / folder
            shutil.rmtree(local, ignore_errors=True)
            saved = download_images(new, local, gallery_url, args.download_concurrency)
            saved = crop_images(saved, wm)
            if len(saved) < len(new):
                failures += 1
            if not saved:
                continue

            mega_path = f"{parent}/{folder}" if parent else folder
            if not upload_folder(local, root + mega_path, args.rclone_config,
                                 args.upload_transfers):
                failures += 1
                continue

            rows = [[path.name, data["title"], mega_path, data["hashtags"]]
                    for path, _ in saved]
            if sheet and not sheet.append(rows):
                failures += 1
                continue

            urls = [src for _, src in saved]
            done.update(urls)
            if not record_urls(urls, root, args.rclone_config):
                failures += 1
            shutil.rmtree(local, ignore_errors=True)

            total += len(saved)
            albums_done += 1
            log(f"  Done: {len(saved)} image(s) -> {mega_path}")

        browser.close()

    log(f"=== Finished: {albums_done} album(s), {total} new image(s), {failures} problem(s) ===")
    if failures:
        sys.exit(1)


if __name__ == "__main__":
    main()
