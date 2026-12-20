#!/usr/bin/env python3
"""
sitesdo.py

1. Opens each listing page, auto-scrolls, and collects the gallery LINK and
   title from every ".item-post" element. Follows "next page" links so ALL
   pages of a listing are scraped, not just the first.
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
import os
import re
import random
import shutil
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.parse import urljoin, urlparse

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
GALLERY_IDLE_SCROLLS = 3

# ---------------- LISTING PAGINATION ----------------
NEXT_SELECTORS = [
    'a[rel="next"]',
    'link[rel="next"]',
    '.pagination a.next',
    '.pagination .next a',
    '.pagination li.next a',
    'li.next a',
    'a.next',
    'a.next-page',
    'a:has-text("Next")',
    'a:has-text("»")',
    'a:has-text("›")',
]
MAX_LISTING_PAGES = 500
# ----------------------------------------------------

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

def open_page(page, url: str, settle_ms: int = 1500):
    """Navigate and allow a short, caller-controlled settling period."""
    page.goto(url, wait_until="domcontentloaded", timeout=60000)
    if settle_ms:
        page.wait_for_timeout(settle_ms)


LOAD_MORE_SELECTORS = [
    'button:has-text("Load more")',
    'a:has-text("Load more")',
    'button:has-text("Show more")',
    'a:has-text("Show more")',
    '.load-more',
    '#load-more',
]


def dom_count(page, selector: str) -> int:
    try:
        return page.eval_on_selector_all(selector, "els => els.length")
    except Exception:
        return 0


def click_load_more(page) -> bool:
    for sel in LOAD_MORE_SELECTORS:
        try:
            el = page.query_selector(sel)
            if el and el.is_visible():
                el.scroll_into_view_if_needed(timeout=2000)
                page.wait_for_timeout(random.randint(300, 700))
                el.click(timeout=3000)
                return True
        except Exception:
            continue
    return False


def human_scroll(page):
    """Scroll down in small, uneven wheel steps with pauses, like a person."""
    for _ in range(random.randint(5, 9)):
        page.mouse.wheel(0, random.randint(250, 550))
        page.wait_for_timeout(random.randint(150, 400))
    if random.random() < 0.25:  # occasionally scroll back up a little
        page.mouse.wheel(0, -random.randint(120, 320))
        page.wait_for_timeout(random.randint(250, 600))


def scroll_collect(page, selector: str, js: str, key, max_idle: int,
                   max_wait_ms: int = 8000, verbose: bool = False) -> list:
    """Scroll slowly like a human until no new items appear for `max_idle` rounds.

    After each scroll we wait up to `max_wait_ms` for the page to load a new
    batch (the number of matching elements in the DOM must grow).
    """
    found = {}
    idle = 0
    rounds = 0
    try:
        page.mouse.move(random.randint(400, 800), random.randint(250, 500))
    except Exception:
        pass

    while idle < max_idle:
        rounds += 1
        before = len(found)
        for item in page.eval_on_selector_all(selector, js):
            k = key(item)
            if k:
                found.setdefault(k, item)

        if len(found) > before:
            idle = 0
            if verbose:
                log(f"    scroll round {rounds}: {len(found)} item(s) so far")
        else:
            idle += 1

        count_before = dom_count(page, selector)
        clicked = click_load_more(page)
        human_scroll(page)
        # Near the bottom? Jiggle up and down so lazy-load triggers fire.
        if idle >= 2:
            page.mouse.wheel(0, -random.randint(500, 900))
            page.wait_for_timeout(random.randint(400, 800))
            page.mouse.wheel(0, random.randint(1200, 2500))

        # Wait (in small slices) for a new batch to appear in the DOM.
        waited = 0
        while waited < max_wait_ms:
            page.wait_for_timeout(500)
            waited += 500
            if dom_count(page, selector) > count_before:
                page.wait_for_timeout(random.randint(600, 1200))  # let it settle
                break
        if clicked:
            page.wait_for_timeout(1000)

    if verbose:
        log(f"    scrolling finished after {rounds} round(s): {len(found)} item(s)")
    return list(found.values())


def find_next_url(page) -> str | None:
    """Return the absolute URL of the 'next page' link, or None."""
    for sel in NEXT_SELECTORS:
        try:
            el = page.query_selector(sel)
        except Exception:
            continue
        if not el:
            continue
        href = (el.get_attribute("href") or "").strip()
        if href and not href.startswith(("#", "javascript:")):
            return urljoin(page.url, href)
    return None


DEBUG_JS = """
() => {
  const out = {};
  out.docHeight = document.documentElement.scrollHeight;
  out.winHeight = window.innerHeight;
  out.scrollY = Math.round(window.scrollY);
  out.items = document.querySelectorAll('.item-post').length;
  out.links = [...document.querySelectorAll('a[href]')]
    .filter(a => /page|paged|[?&]p=|offset|more|next|older/i.test(
        (a.getAttribute('href') || '') + ' ' + a.textContent))
    .slice(0, 15)
    .map(a => (a.textContent || '').trim().slice(0, 40) + ' -> ' + a.getAttribute('href'));
  out.buttons = [...document.querySelectorAll('button, [role=button], .btn')]
    .slice(0, 15)
    .map(b => (b.textContent || '').trim().slice(0, 40) + ' | class=' + b.className);
  out.scrollers = [...document.querySelectorAll('*')]
    .filter(e => {
      const s = getComputedStyle(e);
      return /(auto|scroll)/.test(s.overflowY) && e.scrollHeight > e.clientHeight + 50;
    })
    .slice(0, 5)
    .map(e => e.tagName + '.' + e.className + ' ' + e.scrollHeight + '/' + e.clientHeight);
  const all = document.querySelectorAll('.item-post');
  const last = all.length ? all[all.length - 1] : null;
  let tail = '';
  let n = last ? last.nextElementSibling : null;
  while (n && tail.length < 1500) { tail += n.outerHTML.slice(0, 500) + '\\n'; n = n.nextElementSibling; }
  if (!tail && last && last.parentElement) {
    let p = last.parentElement.nextElementSibling;
    while (p && tail.length < 1500) { tail += p.outerHTML.slice(0, 500) + '\\n'; p = p.nextElementSibling; }
  }
  out.tail = tail;
  return out;
}
"""


def dump_listing_debug(page, ajax_urls: list):
    """Print what the page offers for loading more posts (helps diagnose stalls)."""
    try:
        d = page.evaluate(DEBUG_JS)
    except Exception as e:
        log(f"  [debug] could not inspect page: {e}")
        return
    log(f"  [debug] doc height {d['docHeight']} | window {d['winHeight']} | "
        f"scrollY {d['scrollY']} | .item-post count {d['items']}")
    log(f"  [debug] pagination-like links: {d['links'] or 'none'}")
    log(f"  [debug] buttons: {d['buttons'] or 'none'}")
    log(f"  [debug] inner scroll containers: {d['scrollers'] or 'none'}")
    log(f"  [debug] AJAX/fetch requests seen: {ajax_urls[:15] or 'none'}")
    log(f"  [debug] HTML right after last .item-post:\n{d['tail'] or '(nothing)'}")


AJAX_FETCH_JS = (
    "async ([u, sel]) => {"
    "  const r = await fetch(u, {credentials: 'include', "
    "headers: {'X-Requested-With': 'XMLHttpRequest'}});"
    "  const text = await r.text();"
    "  const doc = new DOMParser().parseFromString(text, 'text/html');"
    "  const els = [...doc.querySelectorAll(sel)];"
    "  const map = " + LISTING_JS.strip() + ";"
    "  return {status: r.status, items: map(els)};"
    "}"
)


def ajax_pagination(page, template_url: str, seen_links: set, galleries: list) -> int:
    """Walk the site's own 'load more' endpoint, e.g. ...?more=1&from=24, from=48 ..."""
    m = re.search(r"from=(\d+)", template_url)
    if not m:
        return 0
    step = int(m.group(1)) or 24
    total_added = 0
    offset = step
    for _ in range(MAX_LISTING_PAGES):
        u = re.sub(r"from=\d+", f"from={offset}", template_url)
        try:
            res = page.evaluate(AJAX_FETCH_JS, [u, ITEM_SELECTOR])
        except Exception as e:
            log(f"  ajax {u} failed: {e}")
            break
        added = 0
        for item in res.get("items", []):
            href = (item.get("href") or "").strip()
            if not href or href.startswith(("#", "javascript:")):
                continue
            full = urljoin(page.url, href)
            if full not in seen_links:
                seen_links.add(full)
                galleries.append((full, item.get("title") or ""))
                added += 1
        log(f"  ajax from={offset} (HTTP {res.get('status')}): {added} new gallery "
            f"link(s) ({len(galleries)} total)")
        if added == 0:
            break
        total_added += added
        offset += step
        # The endpoint is a lightweight, sequential offset API. A short
        # pause is sufficient and avoids adding ~30-40 seconds per 500 albums.
        time.sleep(random.uniform(0.15, 0.35))
    return total_added


def probe_pagination(page, base_url: str, seen_links: set, galleries: list):
    """Fallback: try /page/N/, ?page=N and ?paged=N when no next link exists."""
    base = base_url.split("#")[0].split("?")[0].rstrip("/")
    patterns = [base + "/page/{n}/", base + "/?page={n}", base + "/?paged={n}"]
    for pattern in patterns:
        total_added = 0
        for n in range(2, MAX_LISTING_PAGES + 1):
            u = pattern.format(n=n)
            try:
                open_page(page, u)
                items = scroll_collect(page, ITEM_SELECTOR, LISTING_JS,
                                       lambda i: i.get("href"), 1, max_wait_ms=1500)
            except Exception as e:
                log(f"  probe {u} failed: {e}")
                break
            added = 0
            for item in items:
                href = (item.get("href") or "").strip()
                if not href or href.startswith(("#", "javascript:")):
                    continue
                full = urljoin(page.url, href)
                if full not in seen_links:
                    seen_links.add(full)
                    galleries.append((full, item.get("title") or ""))
                    added += 1
            log(f"  probe {u}: {added} new gallery link(s) ({len(galleries)} total)")
            if added == 0:
                break
            total_added += added
        if total_added:
            log(f"  URL pattern '{pattern}' works - stopped after last page.")
            return


def find_galleries(page, url: str, max_idle: int) -> list[tuple[str, str]]:
    """Return [(gallery_url, title)] for one input URL, following pagination."""
    galleries = []
    seen_pages = set()
    seen_links = set()
    current = url
    followed_next = False
    ajax_urls = []
    ajax_more = []  # site's own "load more" endpoints seen while scrolling

    def on_response(resp):
        try:
            if resp.request.resource_type in ("xhr", "fetch"):
                ajax_urls.append(f"{resp.status} {resp.url}")
                if "more=1" in resp.url and re.search(r"from=\d+", resp.url):
                    ajax_more.append(resp.url)
        except Exception:
            pass

    page.on("response", on_response)
    try:
        for page_no in range(1, MAX_LISTING_PAGES + 1):
            if current in seen_pages:
                break
            seen_pages.add(current)

            open_page(page, current)
            if page_no == 1 and page.query_selector(GALLERY_SELECTOR):
                log("  This is already a gallery page.")
                return [(url, "")]

            # Listing pagination is handled by the detected AJAX offset
            # endpoint below. Only scroll briefly to trigger its first request;
            # do not spend up to 8 seconds on every idle scroll round.
            items = scroll_collect(page, ITEM_SELECTOR, LISTING_JS,
                                   lambda i: i.get("href"), min(max_idle, 3),
                                   max_wait_ms=1200, verbose=True)
            added = 0
            for item in items:
                href = (item.get("href") or "").strip()
                if not href or href.startswith(("#", "javascript:")):
                    continue
                full = urljoin(page.url, href)
                if full not in seen_links:
                    seen_links.add(full)
                    galleries.append((full, item.get("title") or ""))
                    added += 1

            log(f"  Listing page {page_no}: {added} new gallery link(s) "
                f"({len(galleries)} total)")
            if added == 0:
                break

            nxt = find_next_url(page)
            if not nxt:
                log("  No 'next page' link found - end of scrolling.")
                if page_no == 1:
                    dump_listing_debug(page, ajax_urls)
                break
            followed_next = True
            current = nxt
    finally:
        page.remove_listener("response", on_response)

    # IMPORTANT: Some listings expose both ordinary "next page" links and
    # an AJAX "load more" endpoint. The previous code only tried AJAX when
    # no next link was followed, which left the scraper stuck at the first
    # 24-card batch on mixed-pagination pages.
    got = 0
    if galleries and ajax_more:
        # Use the earliest observed endpoint as the pagination template so
        # offsets are not accidentally started from a later lazy-load request.
        def ajax_offset(u):
            m = re.search(r"[?&]from=(\d+)", u)
            return int(m.group(1)) if m else 10**12
        ajax_template = min(ajax_more, key=ajax_offset)
        log(f"  Site AJAX pagination detected ({len(ajax_more)} request(s)); "
            f"using template: {ajax_template}")
        try:
            open_page(page, url)
            got = ajax_pagination(page, ajax_template, seen_links, galleries)
        except Exception as e:
            log(f"  ajax pagination failed: {e}")

    # Only probe generic URL patterns if the site did not provide a working
    # next-page or AJAX pagination mechanism.
    if galleries and not got and not followed_next:
        log("  Trying URL patterns (/page/N/, ?page=N, ?paged=N) as a fallback...")
        probe_pagination(page, url, seen_links, galleries)

    return galleries


def scrape_gallery(page, url: str, listing_title: str) -> dict:
    """Return {title, images: [urls], hashtags} for one gallery.

    Gallery pages use a fast, bounded lazy-load scroll. The listing scraper
    keeps its slower interaction logic, but repeating human-style wheel events
    on every one of hundreds of galleries added many unnecessary seconds.
    """
    open_page(page, url, settle_ms=250)
    try:
        page.wait_for_selector(GALLERY_SELECTOR, timeout=8000, state="attached")
    except Exception:
        return {"title": listing_title, "images": [], "hashtags": ""}

    found = {}
    idle_rounds = 0
    max_rounds = 18
    for round_no in range(1, max_rounds + 1):
        try:
            current_items = page.eval_on_selector_all(GALLERY_SELECTOR, GALLERY_JS)
        except Exception:
            current_items = []
        before = len(found)
        for item in current_items:
            key = item.get("full") or item.get("thumb") or item.get("href")
            if key:
                found.setdefault(key, item)
        if len(found) > before:
            idle_rounds = 0
        else:
            idle_rounds += 1

        if idle_rounds >= 3:
            break
        # Trigger lazy-loaded thumbnails without random pauses or long waits.
        page.evaluate("window.scrollBy(0, Math.max(500, window.innerHeight * 0.85))")
        page.wait_for_timeout(250)

    items = list(found.values())
    log(f"  Gallery image scan: {len(items)} item(s), {round_no} scroll round(s)")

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

    try:
        tags = page.eval_on_selector_all(TAG_SELECTOR, TAGS_JS)
    except Exception:
        tags = []
    if not tags and items and items[0].get("href"):
        # Avoid an extra navigation on every album; only use the photo-page
        # fallback when tags are genuinely absent.
        try:
            open_page(page, urljoin(url, items[0]["href"]), settle_ms=150)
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

    log(f"Pipeline options -> crop: {args.crop} | blur_logo: {args.blur_logo}")
    logos = init_logos(args.logo_path) if args.blur_logo else []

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
            log(f"  {len(found)} gallery link(s) found in total.")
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
