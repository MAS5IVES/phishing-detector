"""
Shared domain whitelist.

Imported by both app.py (to short-circuit /predict) and model/evaluate.py
(so evaluation exercises the same decision path the API does). Previously
this list lived only in app.py, which meant evaluation scored URLs the
deployed system would never have passed to the model at all.

Why the match is strict
-----------------------
The original rule matched on the registrable domain alone, so any URL whose
domain resolved to a whitelisted entry was cleared as Safe with score 0.0 and
no analysis. That included:

    https://docs.google.com/document/d/<phishing-kit>
    https://sites.google.com/view/<phishing-kit>
    https://www.dropbox.com/s/<phishing-kit>

Phishing hosted on legitimate infrastructure is one of the most common
patterns in the wild, precisely because it inherits the host's reputation.
Measured against 500 PhishTank URLs (`evaluate.py --n 500`), the loose rule
cleared 48 of them outright — 48 of the system's 49 total false negatives.
Over the same run it short-circuited zero legitimate URLs, so it contributed
no false-positive protection at all while costing nearly all the recall.

The rule now clears only a genuinely bare URL on a whitelisted domain: no
subdomain other than `www`, no path, no query, no fragment. That is the shape
the whitelist exists to protect — a user visiting the site's front door —
and everything else goes to the model, which is where it belonged.
"""

from urllib.parse import urlparse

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

# A whitelisted domain is only trusted on these subdomains.
SAFE_SUBDOMAINS = {'', 'www'}


def is_whitelisted(url):
    """True only for a bare URL on a whitelisted domain.

    Requires all of: registrable domain on the list, subdomain empty or
    'www', and no path, query, parameters or fragment. Anything deeper is
    sent to the model — see the module docstring for why.
    """
    ext = tldextract.extract(url)
    if f"{ext.domain}.{ext.suffix}" not in WHITELIST:
        return False

    if ext.subdomain.lower() not in SAFE_SUBDOMAINS:
        return False

    parsed = urlparse(url if '://' in url else f'https://{url}')
    if parsed.query or parsed.fragment or parsed.params:
        return False
    if parsed.path.strip('/'):
        return False

    return True
