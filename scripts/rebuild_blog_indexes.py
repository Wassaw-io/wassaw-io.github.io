"""Unified static HTML index and RSS 2.0 builder for wassaw.io/Blog."""

from __future__ import annotations

import email.utils
import html
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from xml.etree import ElementTree as ET

SITE_ROOT = Path(__file__).resolve().parents[1]
BLOG_DIR = SITE_ROOT / "Blog"

SUBSECTIONS: list[dict[str, str]] = [
    {
        "slug": "media-claims",
        "pill": "Media Claims",
        "title": "Evaluation of Claims in Media",
        "description": "First-principles mathematical, physical, and empirical audits of claims in news, technology coverage, and technical literature.",
    },
    {
        "slug": "traitors",
        "pill": "The Traitors",
        "title": "The Traitors",
        "description": "Game-theoretic, econometric, social-psychological, psychodynamic, communication-science, categorical, and simulation analyses of The Traitors.",
    },
    {
        "slug": "south-park",
        "pill": "South Park",
        "title": "South Park",
        "description": (
            "Mathematical, computer-science, and formal-logic evaluations of how accurately South Park episodes capture reality, "
            "paired with quantitative metrics of effect on popular opinion, legislation, corporate behavior, religious blowback, "
            "international relations, and whether episodes teach durable lessons."
        ),
    },
    {
        "slug": "public-speaking",
        "pill": "Speaking Score Card",
        "title": "Public Speaking Score Card",
        "description": "Structured quantitative and rhetorical audits of public speaking events, scoring logical fallacies, misinformation, disinformation, and overall communication quality.",
    },
]

LEGACY_MEDIA_POST: dict[str, Any] = {
    "slug": "2026-11-09-smart-dust-tracking-evaluation",
    "href": "../2026-11-09-smart-dust-tracking-evaluation/",
    "root_href": "2026-11-09-smart-dust-tracking-evaluation/",
    "date_iso": "2026-11-09",
    "date_label": "November 9, 2026",
    "lenses_label": "Physical Systems & Electrodynamics",
    "subsection": "media-claims",
    "subsection_title": "Evaluation of Claims in Media",
    "title": "Physical Limits on Microscopic Radio Frequency Tracking",
    "summary": (
        'Evaluating the claim that autonomous microscopic sensors ("smart dust") actively transmit '
        "location-tracking telemetry across ambient environments.  Applying the Chu-Harrington "
        "fundamental limit, Friis path loss, matching network losses, and the Shannon-Hartley "
        "channel capacity bound."
    ),
}

SHARED_STYLE = """<style>
  .subnav {
    display: flex;
    flex-wrap: wrap;
    gap: 10px;
    margin: 0 0 28px;
  }
  .subnav a {
    font-family: var(--mono);
    font-size: 13px;
    padding: 6px 12px;
    border: 1px solid var(--border);
    border-radius: 4px;
    color: var(--muted);
    text-decoration: none;
    background: var(--surface);
  }
  .subnav a:hover,
  .subnav a.active-pill {
    color: var(--accent);
    border-color: var(--accent);
  }
  .section-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(300px, 1fr));
    gap: 18px;
    margin: 24px 0 38px;
  }
  .section-card {
    border: 1px solid var(--border);
    background: var(--surface);
    padding: 20px;
    border-radius: 4px;
  }
  .section-card h3 {
    margin: 0 0 8px;
    font-size: 20px;
  }
  .section-card h3 a {
    color: var(--text);
    text-decoration: none;
  }
  .section-card h3 a:hover {
    color: var(--accent);
  }
  .section-card p {
    margin: 0;
    font-size: 14px;
    color: var(--muted);
    line-height: 1.55;
  }
  .post-card {
    border: 1px solid var(--border);
    background: var(--surface);
    padding: 24px;
    margin-bottom: 24px;
    border-radius: 4px;
  }
  .post-date {
    font-family: var(--mono);
    font-size: 13px;
    color: var(--muted);
    margin-bottom: 8px;
  }
  .post-title {
    font-family: var(--serif);
    font-size: 22px;
    margin: 0 0 12px;
    line-height: 1.3;
  }
  .post-title a {
    color: var(--text);
    text-decoration: none;
    border-bottom: 1px solid transparent;
  }
  .post-title a:hover {
    border-bottom-color: var(--accent);
  }
  .post-summary {
    color: var(--muted);
    font-size: 15px;
    line-height: 1.6;
    margin: 0;
  }
  .badge {
    display: inline-block;
    font-family: var(--mono);
    font-size: 12px;
    padding: 3px 8px;
    border: 1px solid var(--border);
    border-radius: 4px;
    background: var(--surface);
    color: var(--accent);
  }
  .ledger-note {
    color: var(--muted);
    font-size: 14px;
    line-height: 1.6;
    margin: 10px 0 18px;
  }
  .table-wrap {
    overflow-x: auto;
    margin: 18px 0 30px;
  }
  table {
    width: 100%;
    border-collapse: collapse;
    font-size: 14px;
  }
  th, td {
    border: 1px solid var(--border);
    padding: 8px 10px;
    text-align: left;
    vertical-align: top;
  }
  th {
    background: var(--surface);
    font-family: var(--mono);
    font-size: 12.5px;
    color: var(--text);
  }
</style>"""

FAVICON_LINK = (
    '<link rel="icon" href="data:image/svg+xml,%3Csvg xmlns=\'http://www.w3.org/2000/svg\' '
    'viewBox=\'0 0 32 32\'%3E%3Crect width=\'32\' height=\'32\' fill=\'%230c0e10\'/%3E'
    '%3Ctext x=\'16\' y=\'23\' font-size=\'20\' fill=\'%238ec7c1\' text-anchor=\'middle\' '
    'font-family=\'serif\'%3E%E2%88%AB%3C/text%3E%3C/svg%3E">'
)

HEADER_HTML = """<header>
  <div class="wrap">
    <a class="brand" href="/">WASSAW.IO</a>
    <nav>
      <a href="/">Joseph Park</a>
      <a href="/tutoring/">Tutoring</a>
      <a href="/work/">Work</a>
      <a href="/research/">Research</a>
      <a class="here" href="/Blog/">Blog</a>
    </nav>
  </div>
</header>"""

FOOTER_HTML = """<footer>
  <div class="wrap">
    <a href="mailto:joseph.park@wassaw.io">joseph.park@wassaw.io</a> &nbsp;&middot;&nbsp; Tampa, Florida
  </div>
</footer>"""


def collect_posts() -> dict[str, list[dict[str, Any]]]:
    by_sub: dict[str, list[dict[str, Any]]] = {s["slug"]: [] for s in SUBSECTIONS}
    title_by_sub = {s["slug"]: s["title"] for s in SUBSECTIONS}

    if (BLOG_DIR / LEGACY_MEDIA_POST["slug"] / "index.html").exists():
        by_sub["media-claims"].append(dict(LEGACY_MEDIA_POST))

    for sub in SUBSECTIONS:
        sub_slug = sub["slug"]
        sub_dir = BLOG_DIR / sub_slug
        if not sub_dir.is_dir():
            continue
        for post_dir in sorted(sub_dir.iterdir()):
            meta_file = post_dir / "metadata.json"
            if not post_dir.is_dir() or not meta_file.exists():
                continue
            meta = json.loads(meta_file.read_text(encoding="utf-8"))
            slug = str(meta.get("slug") or post_dir.name)
            entry = dict(meta)
            entry["slug"] = slug
            entry["subsection"] = sub_slug
            entry["subsection_title"] = title_by_sub[sub_slug]
            entry["href"] = f"{slug}/"
            entry["root_href"] = f"{sub_slug}/{slug}/"
            by_sub[sub_slug].append(entry)

    for slug_list in by_sub.values():
        slug_list.sort(key=lambda p: (p.get("date_iso", ""), p["slug"]), reverse=True)
    return by_sub


def render_public_speaking_ledger_html() -> str:
    ledger_path = BLOG_DIR / "public-speaking" / "entity_ledger.json"
    if not ledger_path.exists():
        return ""
    ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
    cutoff = str(ledger.get("as_of_cutoff", "2026-11-30"))

    individuals = [
        r
        for r in ledger.get("speaking_participants", [])
        if r.get("total_candidates", 0) > 0
        or r.get("empirical_claims_audited", 0) > 0
        or int(r.get("word_count", 0)) >= 600
    ]
    individuals.sort(key=lambda r: (r["composite_score"], r["word_count"]), reverse=True)
    orgs = sorted(
        ledger.get("represented_organizations", []),
        key=lambda r: (r["composite_score"], r["word_count"]),
        reverse=True,
    )

    ind_rows = []
    for r in individuals:
        ind_rows.append(
            "        <tr>"
            f"<td>{html.escape(r['canonical_name'])}</td>"
            f"<td>{int(r['word_count']):,}</td>"
            f"<td>{r['convictions']} / {r['borderline']} / {r['acquittals']}</td>"
            f"<td>{r['fallacies_per_1k_words']:.3f} ({r['ci90_upper_per_1k_words']:.3f})</td>"
            f"<td>{r['composite_score']:.1f}</td>"
            "</tr>"
        )

    org_rows = []
    for r in orgs:
        org_rows.append(
            "        <tr>"
            f"<td>{html.escape(r['canonical_name'])}</td>"
            f"<td>{int(r['word_count']):,}</td>"
            f"<td>{r['convictions']} / {r['borderline']} / {r['acquittals']}</td>"
            f"<td>{r['fallacies_per_1k_words']:.3f}</td>"
            f"<td>{r['composite_score']:.1f}</td>"
            "</tr>"
        )

    return f"""
  <h2>Cumulative Tracked Entities</h2>
  <p><span class="badge">as_of_cutoff = {html.escape(cutoff)}</span></p>
  <p class="ledger-note">Individual natural speakers and official-capacity represented organizations are maintained in separate ledgers so one spoken statement never double-counts incidents across tables.</p>

  <h3>Individual Speaking Participants</h3>
  <div class="table-wrap">
    <table>
      <thead>
        <tr><th>Speaker</th><th>Words</th><th>Conv / Bord / Acq</th><th>Rate / 1k (90% UB)</th><th>Composite</th></tr>
      </thead>
      <tbody>
{chr(10).join(ind_rows)}
      </tbody>
    </table>
  </div>

  <h3>Represented Companies &amp; Institutions (Separate Scope)</h3>
  <div class="table-wrap">
    <table>
      <thead>
        <tr><th>Organization / Institution</th><th>Words</th><th>Conv / Bord / Acq</th><th>Rate / 1k</th><th>Composite</th></tr>
      </thead>
      <tbody>
{chr(10).join(org_rows)}
      </tbody>
    </table>
  </div>"""


def build_subnav(*, active: str, prefix: str) -> str:
    links = [f'    <a {"class=\"active-pill\" " if active == "all" else ""}href="{prefix}">All Subsections</a>']
    for sub in SUBSECTIONS:
        cls = 'class="active-pill" ' if active == sub["slug"] else ""
        links.append(f'    <a {cls}href="{prefix}{sub["slug"]}/">{html.escape(sub["pill"])}</a>')
    return "  <nav class=\"subnav\" aria-label=\"Blog subsections\">\n" + "\n".join(links) + "\n  </nav>"


def render_blog_root(by_sub: dict[str, list[dict[str, Any]]]) -> None:
    all_posts = sorted(
        [p for plist in by_sub.values() for p in plist],
        key=lambda p: (p.get("date_iso", ""), p["slug"]),
        reverse=True,
    )

    sec_cards = []
    for sub in SUBSECTIONS:
        cnt = len(by_sub[sub["slug"]])
        cnt_label = f"{cnt} post" if cnt == 1 else f"{cnt} posts"
        sec_cards.append(
            f"""    <div class="section-card">
      <div class="post-date">{cnt_label}</div>
      <h3><a href="{sub['slug']}/">{html.escape(sub['title'])}</a></h3>
      <p>{html.escape(sub['description'])}</p>
    </div>"""
        )

    post_cards = []
    for p in all_posts:
        post_cards.append(
            f"""  <div class="post-card">
    <div class="post-date">{html.escape(p.get('date_label', ''))} &middot; {html.escape(p['subsection_title'])} &middot; {html.escape(p.get('lenses_label', ''))}</div>
    <h3 class="post-title"><a href="{html.escape(p['root_href'], quote=True)}">{html.escape(p.get('title', p['slug']))}</a></h3>
    <p class="post-summary">{html.escape(p.get('summary', ''))}</p>
  </div>"""
        )

    doc = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Blog &amp; Technical Evaluations — Joseph Park</title>
<meta name="description" content="Formal evaluations across media claims, The Traitors, South Park, and public speaking score cards. Joseph Park.">
<link rel="alternate" type="application/rss+xml" title="Joseph Park — Blog RSS" href="feed.xml">
{FAVICON_LINK}
<link rel="stylesheet" href="../style.css">
{SHARED_STYLE}
</head>
<body>

{HEADER_HTML}

<main class="wrap">

{build_subnav(active="all", prefix="./")}

  <p class="label">Evaluations</p>
  <h1>Claims, strategy, and discourse tested against first principles.</h1>

  <p class="lede">Quantitative and behavioral evaluations organized into four subsections: empirical media claims, <em>The Traitors</em>, <em>South Park</em> societal-impact analyses, and public speaking score cards. <a href="feed.xml">RSS feed</a>.</p>

  <h2>Subsections</h2>

  <div class="section-grid">
{chr(10).join(sec_cards)}
  </div>

  <h2>Recent Posts Across All Subsections</h2>

{chr(10).join(post_cards)}

</main>

{FOOTER_HTML}

</body>
</html>
"""
    (BLOG_DIR / "index.html").write_text(doc, encoding="utf-8")


def render_subsection_indexes(by_sub: dict[str, list[dict[str, Any]]]) -> None:
    for sub in SUBSECTIONS:
        sub_slug = sub["slug"]
        sub_dir = BLOG_DIR / sub_slug
        sub_dir.mkdir(parents=True, exist_ok=True)
        sub_posts = by_sub[sub_slug]

        if sub_posts:
            cards = []
            for p in sub_posts:
                cards.append(
                    f"""  <div class="post-card">
    <div class="post-date">{html.escape(p.get('date_label', ''))} &middot; {html.escape(p.get('lenses_label', ''))}</div>
    <h3 class="post-title"><a href="{html.escape(p['href'], quote=True)}">{html.escape(p.get('title', p['slug']))}</a></h3>
    <p class="post-summary">{html.escape(p.get('summary', ''))}</p>
  </div>"""
                )
            cards_html = "\n\n".join(cards)
        else:
            cards_html = (
                '  <div class="post-card"><p class="post-summary">First evaluations in this subsection are upcoming.  '
                "Methodology and scoring metrics are configured in the MAS pipeline.</p></div>"
            )

        extra_ledger = render_public_speaking_ledger_html() if sub_slug == "public-speaking" else ""

        doc = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(sub['title'])} — Blog — Joseph Park</title>
<meta name="description" content="{html.escape(sub['description'], quote=True)}">
{FAVICON_LINK}
<link rel="stylesheet" href="../../style.css">
{SHARED_STYLE}
</head>
<body>

{HEADER_HTML}

<main class="wrap">

{build_subnav(active=sub_slug, prefix="../")}

  <p class="label">Blog Subsection</p>
  <h1>{html.escape(sub['title'])}</h1>

  <p class="lede">{html.escape(sub['description'])}</p>

  <h2>Evaluations</h2>

{cards_html}
{extra_ledger}

</main>

{FOOTER_HTML}

</body>
</html>
"""
        (sub_dir / "index.html").write_text(doc, encoding="utf-8")


def render_rss_feed(by_sub: dict[str, list[dict[str, Any]]]) -> None:
    all_posts = sorted(
        [p for plist in by_sub.values() for p in plist],
        key=lambda p: (p.get("date_iso", ""), p["slug"]),
        reverse=True,
    )
    rss = ET.Element("rss", {"version": "2.0"})
    channel = ET.SubElement(rss, "channel")
    ET.SubElement(channel, "title").text = "Joseph Park — Technical & Discourse Evaluations"
    ET.SubElement(channel, "link").text = "https://wassaw.io/Blog/"
    ET.SubElement(channel, "description").text = "Formal evaluations across media claims, The Traitors, South Park, and public speaking score cards."
    ET.SubElement(channel, "language").text = "en-us"
    latest_iso = str(all_posts[0].get("date_iso", "2026-12-07"))[:10] if all_posts else "2026-12-07"
    latest_dt = datetime.strptime(latest_iso, "%Y-%m-%d").replace(hour=12, tzinfo=timezone.utc)
    ET.SubElement(channel, "lastBuildDate").text = email.utils.format_datetime(latest_dt, usegmt=True)

    for p in all_posts:
        item = ET.SubElement(channel, "item")
        link = f"https://wassaw.io/Blog/{p['root_href']}"
        ET.SubElement(item, "title").text = str(p.get("title", p["slug"]))
        ET.SubElement(item, "link").text = link
        ET.SubElement(item, "guid").text = link
        dt = datetime.strptime(str(p.get("date_iso", "2026-11-30"))[:10], "%Y-%m-%d").replace(hour=12, tzinfo=timezone.utc)
        ET.SubElement(item, "pubDate").text = email.utils.format_datetime(dt, usegmt=True)
        ET.SubElement(item, "category").text = str(p.get("subsection_title", ""))
        ET.SubElement(item, "description").text = str(p.get("summary", ""))

    ET.indent(rss, space="  ")
    xml_bytes = ET.tostring(rss, encoding="utf-8", xml_declaration=True)
    (BLOG_DIR / "feed.xml").write_bytes(xml_bytes + b"\n")


def main() -> int:
    by_sub = collect_posts()
    render_blog_root(by_sub)
    render_subsection_indexes(by_sub)
    render_rss_feed(by_sub)
    total = sum(len(v) for v in by_sub.values())
    print(f"Rebuilt Blog/index.html, {len(SUBSECTIONS)} subsection indexes, and Blog/feed.xml ({total} posts).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
