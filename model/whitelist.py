"""
Shared domain whitelist.

Imported by both app.py (to short-circuit /predict) and model/evaluate.py
(so evaluation exercises the same decision path the API does). Previously
this list lived only in app.py, which meant evaluation scored URLs the
deployed system would never have passed to the model at all.
"""

import tldextract

WHITELIST = [
    'google.com', 'youtube.com', 'facebook.com', 'twitter.com',
    'instagram.com', 'linkedin.com', 'microsoft.com', 'apple.com',
    'amazon.com', 'wikipedia.org', 'github.com', 'stackoverflow.com',
    'reddit.com', 'netflix.com', 'spotify.com', 'dropbox.com',
    'yahoo.com', 'bing.com', 'office.com', 'live.com',
    'outlook.com', 'gmail.com', 'whatsapp.com', 'tiktok.com',
    # ── Regional / SEA sites ──
    'shopee.com.my', 'shopee.sg', 'lazada.com.my', 'lazada.sg',
    'maybank2u.com.my', 'cimbclicks.com.my', 'publicbank.com.my',
    'apu.edu.my', 'grab.com', 'foodpanda.com.my',
    'astro.com.my', 'tnb.com.my', 'pos.com.my'
]


def is_whitelisted(url):
    """True if the URL's registrable domain is on the whitelist."""
    ext = tldextract.extract(url)
    full_domain = f"{ext.domain}.{ext.suffix}"
    return full_domain in WHITELIST
