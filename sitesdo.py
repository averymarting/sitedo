#!/usr/bin/env python3
"""
sitesdo.py

1. Opens each listing page, auto-scrolls, and collects the gallery LINK and
   title from every ".item-post" element.
2. Opens each gallery and collects the full-size .jpg URLs (data-full-src) from
   "#eb-gallery", plus the tags from ".block-tags".
3. For each gallery: downloads ALL new images, optionally crops them, optionally
   detects & blurs matching logos (from logo.png), uploads them to
   <mega_folder>/<gallery title>/ (via rclone), logs
   File Name | Caption | Folder | Hashtags to a Google Sheet, then records the
   image URLs in urls_already_downloaded.txt at the ROOT of the Mega remote.

A URL is recorded only after its upload AND sheet row succeed, so anything
that fails is retried on the next run.

A gallery URL can also be passed directly instead of a listing page.

Usage:
    python sitesdo.py --url "https://example.com/page" --folder-name "MyFolder"
    python sitesdo.py --url "https://example.com/page" --folder-name "MyFolder" --no-crop --blur-logo

Env vars (GitHub Actions): PAGE_URL, MEGA_FOLDER_NAME, MAX_IDLE_SCROLLS,
MAX_ALBUMS, SPREADSHEET_ID, SHEET_TAB, DOWNLOAD_CONCURRENCY, UPLOAD_TRANSFERS,
CROP_IMAGES, BLUR_LOGO, LOGO_PATH, RCLONE_CONFIG_PATH, RCLONE_REMOTE_NAME,
GOOGLE_APPLICATION_CREDENTIALS
"""

import argparse
import datetime
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.parse import urljoin, urlparse, urlsplit, urlunsplit, parse_qs, urlencode

import cv2
import numpy as np
import requests
from PIL import Image
from playwright.sync_api import sync_playwright
from google.oauth2.service_account import Credentials
from googleapiclient.discovery import build

import detect_logo4

SHEETS_SCOPES = ["https://www.googleapis.com/auth/spreadsheets"]
ITEM_SELECTOR = ".item-post"
GALLERY_SELECTOR = "#eb-gallery a.thumb-card, #eb-gallery a[data-full-src]"
TAG_SELECTOR = ".block-tags .tags a"
DOWNLOAD_DIR = Path("downloaded_images")
DEDUP_FILENAME = "urls_already_downloaded.txt"
DEDUP_LOCAL_PATH = Path(DEDUP_FILENAME)
GALLERY_HISTORY_FILENAME = "galleries_already_processed.txt"
GALLERY_HISTORY_LOCAL_PATH = Path(GALLERY_HISTORY_FILENAME)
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


def parse_bool(val: str | None, default: bool) -> bool:
    if val is None or val.strip() == "":
        return default
    return val.strip().lower() in ("1", "true", "yes", "y", "on")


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
    p.add_argument("--crop", action=argparse.BooleanOptionalAction,
                   default=parse_bool(os.environ.get("CROP_IMAGES"), True),
                   help="Enable or disable auto-cropping (default: enabled)")
    p.add_argument("--blur-logo", action=argparse.BooleanOptionalAction,
                   default=parse_bool(os.environ.get("BLUR_LOGO"), True),
                   help="Enable or disable logo detection and blurring (default: enabled)")
    p.add_argument("--logo-path",
                   default=os.environ.get("LOGO_PATH") or "logo.png",
                   help="Path to reference logo image or folder of logos (default: logo.png)")
    p.add_argument("--rclone-config",
                   default=os.environ.get("RCLONE_CONFIG_PATH", "rclone.conf"))
    p.add_argument("--rclone-remote",
                   default=os.environ.get("RCLONE_REMOTE_NAME", "mega"))

    args = p.parse_args()
    args.urls = parse_urls((args.url or []) + [os.environ.get("PAGE_URL", "")])
    if not args.urls:
        sys.exit("ERROR: at least one URL is required (--url or PAGE_URL env var)")
    if not args.folder_name:
        sys.exit("ERROR: --folder-name (or MEGA_FOLDER_NAME env var) is required")
    if not os.path.exists(args.rclone_config):
        sys.exit(f"ERROR: rclone config file not found at {args.rclone_config}")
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


def _listing_url_at_offset(url: str, offset: int) -> str:
    """Build a listing URL for the site's offset-based pagination."""
    parts = urlsplit(url)
    query = parse_qs(parts.query, keep_blank_values=True)
    query["from"] = [str(offset)]
    return urlunsplit((parts.scheme, parts.netloc, parts.path, urlencode(query, doseq=True), parts.fragment))


def _listing_items_on_current_page(page) -> list[dict]:
    """Read all currently rendered gallery cards without relying on scroll timing."""
    try:
        return page.eval_on_selector_all(ITEM_SELECTOR, LISTING_JS)
    except Exception:
        return []


def find_galleries(page, url: str, max_idle: int, start_offset: int = 0,
                   prior_galleries: list | None = None, checkpoint=None) -> list[tuple[str, str]]:
    """Resume listing pagination from the last saved offset, checkpointing each page."""
    open_page(page, url)
    if start_offset == 0 and page.query_selector(GALLERY_SELECTOR):
        log("  This is already a gallery page.")
        return [(url, "")]

    galleries = list(prior_galleries or [])
    seen = {item[0] for item in galleries}
    page_size = 24
    max_pages = 500
    empty_pages = 0
    first_page_index = start_offset // page_size

    for page_index in range(first_page_index, max_pages):
        offset = page_index * page_size
        listing_url = url if offset == 0 else _listing_url_at_offset(url, offset)
        if offset or start_offset:
            log(f"  Resuming/loading listing offset from={offset}")
            page.goto(listing_url, wait_until="domcontentloaded", timeout=60000)
            try:
                page.wait_for_selector(ITEM_SELECTOR, timeout=10000, state="attached")
            except Exception:
                pass
            page.wait_for_timeout(900)

        items = _listing_items_on_current_page(page)
        if not items:
            page.evaluate("window.scrollTo(0, document.body.scrollHeight)")
            page.wait_for_timeout(1200)
            items = _listing_items_on_current_page(page)

        added = 0
        for item in items:
            href = (item.get("href") or "").strip()
            if not href or href.startswith(("#", "javascript:")):
                continue
            gallery_url = urljoin(page.url, href)
            if gallery_url in seen:
                continue
            seen.add(gallery_url)
            galleries.append((gallery_url, item.get("title") or ""))
            added += 1

        log(f"  Offset {offset}: {len(items)} card(s), {added} new gallery link(s).")
        if checkpoint:
            checkpoint(galleries, offset + page_size, False)

        if not items or added == 0:
            empty_pages += 1
        else:
            empty_pages = 0
        if empty_pages >= 2:
            break

    log(f"  Listing pagination complete: {len(galleries)} gallery link(s) discovered.")
    if checkpoint:
        checkpoint(galleries, 0, True)
    return galleries


def scrape_gallery(page, url: str, listing_title: str) -> dict:
    """Return {title, images: [urls], hashtags} for one gallery."""
    open_page(page, url)
    try:
        page.wait_for_selector(GALLERY_SELECTOR, timeout=15000, state="attached")
    except Exception:
        return {"title": listing_title, "images": [], "hashtags": ""}

    # Tags are optional metadata only; they never determine whether a gallery is scraped.
    tags = page.eval_on_selector_all(TAG_SELECTOR, TAGS_JS)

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
# Cropping (Optional)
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


def crop_images(saved: list) -> list:
    """Crop each file in place. Files that fail are deleted, never uploaded."""
    cropped_ok = []
    for path, src in saved:
        try:
            with Image.open(path) as img:
                img.load()
                cropped = img.crop(find_crop_box(img)).convert("RGB")
                before = img.size
            cropped.save(path, format="JPEG", quality=95, subsampling=0)
            log(f"  cropped {path.name}: {before} -> {cropped.size}")
            cropped_ok.append((path, src))
        except Exception as e:
            log(f"  FAILED to crop {path.name}: {e}")
            path.unlink(missing_ok=True)
    return cropped_ok


# ---------------------------------------------------------------------------
# Logo Detection & Blurring (via detect_logo4)
# ---------------------------------------------------------------------------

_DETECT_LOCK = threading.Lock()


def init_logos(logo_arg: str) -> list:
    """Load reference logo(s) from a file (e.g. repo root logo.png) or folder."""
    target = Path(logo_arg)
    if not target.is_absolute():
        repo_candidate = Path(__file__).resolve().parent / target
        if repo_candidate.exists():
            target = repo_candidate

    logo_paths = []
    if target.is_file():
        logo_paths = [target]
    elif target.is_dir():
        logo_paths = sorted(p for p in target.iterdir() if p.suffix.lower() in detect_logo4.EXTS)

    if not logo_paths:
        sys.exit(f"ERROR: Logo file/folder not found at '{logo_arg}' (resolved: {target})")

    logos = [detect_logo4.load_logo(p, debug=False) for p in logo_paths]
    log(f"Loaded {len(logos)} logo template(s) for blurring: {', '.join(l['name'] for l in logos)}")
    return logos


def blur_logos(saved: list, logos: list) -> list:
    """Run detect_logo4 on each image in place and blur matched logo boxes."""
    if not saved or not logos:
        return saved

    def process_one(item):
        path, src = item
        img = detect_logo4.read_image(path, cv2.IMREAD_COLOR)
        if img is None:
            raise RuntimeError("unreadable image")
        with _DETECT_LOCK:
            ok, score, box, how = detect_logo4.detect(img, logos)
        if ok and box is not None:
            detect_logo4.blur_box(img, box)
            detect_logo4.save_image(path, img)
        return path, src, ok, score, how

    processed_ok = []
    workers = min(detect_logo4.WORKERS, len(saved))
    with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        futures = {ex.submit(process_one, item): item for item in saved}
        for future in as_completed(futures):
            orig_path, orig_src = futures[future]
            try:
                path, src, ok, score, how = future.result()
                if ok:
                    log(f"  blurred logo in {path.name}: score {score:.2f} [{how}]")
                else:
                    log(f"  no logo match in {path.name} (best score {score:.2f})")
                processed_ok.append((path, src))
            except Exception as e:
                log(f"  FAILED logo detection on {orig_path.name}: {e}")
                orig_path.unlink(missing_ok=True)

    # Preserve original gallery ordering
    order = {src: idx for idx, (_, src) in enumerate(saved)}
    processed_ok.sort(key=lambda item: order[item[1]])
    return processed_ok


# ---------------------------------------------------------------------------
# Mega.nz (via rclone)
# ---------------------------------------------------------------------------

def rclone(config: str, *args: str):
    return subprocess.run(["rclone", "--config", config, *args], capture_output=True, text=True)


RESUME_FILENAME = "scrape_resume_state.json"
RESUME_LOCAL_PATH = Path(RESUME_FILENAME)


def pull_resume_state(root: str, config: str, input_urls: list[str]) -> dict:
    """Restore listing offset and discovered gallery queue from Mega."""
    listing = rclone(config, "lsf", root, "--files-only", "--max-depth", "1")
    if listing.returncode != 0:
        sys.exit(f"ERROR: cannot list Mega root for resume state: {listing.stderr.strip()[-500:]}")
    if RESUME_FILENAME not in listing.stdout.splitlines():
        return {"input_urls": input_urls, "listing_index": 0, "next_offset": 0, "galleries": []}
    result = rclone(config, "copyto", f"{root}{RESUME_FILENAME}", str(RESUME_LOCAL_PATH))
    if result.returncode != 0:
        sys.exit(f"ERROR: cannot pull resume state: {result.stderr.strip()[-500:]}")
    try:
        state = json.loads(RESUME_LOCAL_PATH.read_text(encoding="utf-8"))
    except Exception as exc:
        sys.exit(f"ERROR: resume state is invalid; refusing to restart from the top: {exc}")
    if state.get("input_urls") != input_urls:
        log("Resume URLs changed; starting a separate scrape sequence for the new input URLs.")
        return {"input_urls": input_urls, "listing_index": 0, "next_offset": 0, "galleries": []}
    return state


def save_resume_state(state: dict, root: str, config: str) -> None:
    """Persist checkpoint after every listing page and listing completion."""
    tmp = RESUME_LOCAL_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(RESUME_LOCAL_PATH)
    result = rclone(config, "copyto", str(RESUME_LOCAL_PATH), f"{root}{RESUME_FILENAME}")
    if result.returncode != 0:
        raise RuntimeError(f"Could not save Mega resume checkpoint: {result.stderr.strip()[-500:]}")


def clear_resume_state(root: str, config: str) -> None:
    """Remove completed checkpoint so a later manual run starts a fresh listing scan."""
    result = rclone(config, "deletefile", f"{root}{RESUME_FILENAME}")
    if result.returncode != 0 and "not found" not in (result.stderr or "").lower():
        log(f"  Could not clear completed resume checkpoint: {result.stderr.strip()[-300:]}")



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
    existing = {line.strip() for line in DEDUP_LOCAL_PATH.read_text().splitlines() if line.strip()}
    existing.update(urls)
    DEDUP_LOCAL_PATH.write_text("".join(u + "\n" for u in sorted(existing)))
    result = rclone(config, "copyto", str(DEDUP_LOCAL_PATH), f"{root}{DEDUP_FILENAME}")
    if result.returncode != 0:
        log(f"  Failed to update {DEDUP_FILENAME}: {result.stderr.strip()[-500:]}")
    return result.returncode == 0


def pull_gallery_history(root: str, config: str) -> set[str]:
    """Load completed gallery URLs from Mega; fail closed if history cannot be read."""
    listing = rclone(config, "lsf", root, "--files-only", "--max-depth", "1")
    if listing.returncode != 0:
        sys.exit(f"ERROR: cannot list Mega root for gallery history: {listing.stderr.strip()[-500:]}")
    if GALLERY_HISTORY_FILENAME not in listing.stdout.splitlines():
        GALLERY_HISTORY_LOCAL_PATH.write_text("")
        log("No gallery history file found yet; legacy Sheet folders will be used for first-run skipping.")
        return set()
    result = rclone(config, "copyto", f"{root}{GALLERY_HISTORY_FILENAME}", str(GALLERY_HISTORY_LOCAL_PATH))
    if result.returncode != 0:
        sys.exit(f"ERROR: cannot pull {GALLERY_HISTORY_FILENAME}: {result.stderr.strip()[-500:]}")
    return {line.strip() for line in GALLERY_HISTORY_LOCAL_PATH.read_text().splitlines() if line.strip()}


def record_gallery_url(gallery_url: str, history: set[str], root: str, config: str) -> bool:
    """Persist a gallery only after all its remaining images and Sheet rows succeeded."""
    history.add(gallery_url)
    GALLERY_HISTORY_LOCAL_PATH.write_text("".join(u + "\n" for u in sorted(history)))
    result = rclone(config, "copyto", str(GALLERY_HISTORY_LOCAL_PATH), f"{root}{GALLERY_HISTORY_FILENAME}")
    if result.returncode != 0:
        log(f"  Failed to update {GALLERY_HISTORY_FILENAME}: {result.stderr.strip()[-500:]}")
        history.discard(gallery_url)
        return False
    return True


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

    def existing_folders(self) -> set[str]:
        """Read folder names already logged by successful earlier uploads."""
        try:
            values = self.api.values().get(
                spreadsheetId=self.id, range=f"{self.ref}!C2:C"
            ).execute().get("values", [])
            return {str(row[0]).strip().replace("\\\\", "/").rstrip("/").split("/")[-1].casefold() for row in values if row and str(row[0]).strip()}
        except Exception as e:
            # Do not silently disable legacy duplicate protection.
            sys.exit(f"ERROR: cannot read existing Sheet folders for duplicate protection: {e}")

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

    log(f"Pipeline options -> crop: {args.crop} | blur_logo: {args.blur_logo}")
    logos = init_logos(args.logo_path) if args.blur_logo else []

    # Set up the sheet first, so bad credentials fail before any scraping
    sheet = None
    if args.spreadsheet_id:
        sheet = Sheet(args.spreadsheet_id, args.sheet_tab or parent)

    pull_dedup_file(root, args.rclone_config)
    done = {l.strip() for l in DEDUP_LOCAL_PATH.read_text().splitlines() if l.strip()}
    log(f"{len(done)} URL(s) already recorded as downloaded.")
    processed_galleries = pull_gallery_history(root, args.rclone_config)
    log(f"{len(processed_galleries)} gallery URL(s) already marked fully processed.")
    # Backward-compatible migration: the Sheet's Folder column is written only
    # after the corresponding Mega upload succeeds. This lets old completed
    # galleries be skipped before opening them or extracting image URLs.
    existing_folders = sheet.existing_folders() if sheet else set()
    if existing_folders:
        log(f"{len(existing_folders)} previously uploaded gallery folder(s) found in Google Sheet.")

    albums_done = 0
    seen_galleries = set()
    folders = {}  # folder name (lowercase) -> gallery URL
    failures = 0
    total = 0

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page(user_agent=USER_AGENT)

        state = pull_resume_state(root, args.rclone_config, args.urls)
        galleries = [tuple(item) for item in state.get("galleries", [])]
        listing_index = int(state.get("listing_index", 0))
        next_offset = int(state.get("next_offset", 0))
        log(f"Resume checkpoint: listing {listing_index + 1}/{len(args.urls)}, offset {next_offset}, {len(galleries)} queued gallery link(s).")

        for url_index in range(listing_index, len(args.urls)):
            url = args.urls[url_index]
            start_offset = next_offset if url_index == listing_index else 0
            prior = galleries
            log(f"=== Listing: {url} (resume offset {start_offset})")

            def checkpoint(found_galleries, following_offset, listing_complete):
                nonlocal_state = {
                    "input_urls": args.urls,
                    "listing_index": url_index + 1 if listing_complete else url_index,
                    "next_offset": 0 if listing_complete else following_offset,
                    "galleries": [list(item) for item in found_galleries],
                }
                save_resume_state(nonlocal_state, root, args.rclone_config)

            try:
                found = find_galleries(
                    page, url, args.max_idle_scrolls,
                    start_offset=start_offset, prior_galleries=prior,
                    checkpoint=checkpoint,
                )
            except Exception as e:
                log(f"  FAILED to read listing; checkpoint retained for next run: {e}")
                failures += 1
                break

            log(f"  {len(found)} gallery link(s) found/resumed.")
            for gallery_url, title in found:
                if gallery_url in processed_galleries:
                    log(f"  SKIP already-processed gallery (history): {gallery_url}")
                    continue
                if title and safe_name(title).casefold() in existing_folders:
                    log(f"  SKIP legacy gallery already present in Sheet/Mega: {title}")
                    processed_galleries.add(gallery_url)
                    if not record_gallery_url(gallery_url, processed_galleries, root, args.rclone_config):
                        failures += 1

            galleries = found
            state = {
                "input_urls": args.urls,
                "listing_index": url_index + 1,
                "next_offset": 0,
                "galleries": [list(item) for item in galleries],
            }
            save_resume_state(state, root, args.rclone_config)

        galleries = [
            (gallery_url, title) for gallery_url, title in galleries
            if gallery_url not in processed_galleries
            and not (title and safe_name(title).casefold() in existing_folders)
        ]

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
                log("  All gallery image URLs were already downloaded; marking gallery complete.")
                if not record_gallery_url(gallery_url, processed_galleries, root, args.rclone_config):
                    failures += 1
                continue

            folder = safe_name(data["title"])
            if folders.setdefault(folder.lower(), gallery_url) != gallery_url:
                slug = os.path.basename(urlparse(gallery_url).path.rstrip("/"))
                folder = safe_name(f"{folder[:60]} ({slug[:35]})")

            local = DOWNLOAD_DIR / folder
            shutil.rmtree(local, ignore_errors=True)
            saved = download_images(new, local, gallery_url, args.download_concurrency)

            if args.crop:
                saved = crop_images(saved)

            if args.blur_logo:
                saved = blur_logos(saved, logos)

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
                continue
            if len(saved) == len(new):
                if not record_gallery_url(gallery_url, processed_galleries, root, args.rclone_config):
                    failures += 1
                    continue
            else:
                log("  Gallery not marked complete because one or more images failed.")
            shutil.rmtree(local, ignore_errors=True)

            total += len(saved)
            albums_done += 1
            log(f"  Done: {len(saved)} image(s) -> {mega_path}")

        # Keep the checkpoint if any gallery failed or an album cap stopped this run.
        # Otherwise the next intentional run starts a fresh listing scan.
        hit_album_limit = bool(args.max_albums and albums_done >= args.max_albums)
        if failures == 0 and not hit_album_limit:
            clear_resume_state(root, args.rclone_config)

        browser.close()

    log(f"=== Finished: {albums_done} album(s), {total} new image(s), {failures} problem(s) ===")
    if failures:
        sys.exit(1)


if __name__ == "__main__":
    main()
