"""Ingest UK primary legislation from legislation.gov.uk into the corpus format.

Why this source: legislation.gov.uk is an official UK government service that
publishes the statute book as machine-readable CLML XML under the Open
Government Licence v3.0 — so, unlike the FCA Handbook (a JS app over a private
API, and copyright-encumbered for redistribution), it can be fetched *and*
committed to a public repo with attribution.

It also preserves this project's superseded-source trap design: every provision
has a current ("revised") version and an "as-enacted" version, and repealed
provisions are explicitly marked — a real, dated supersession (e.g. the Financial
Services Authority in s.1 as enacted, replaced by the Financial Conduct
Authority in s.1A from 1 April 2013).

Politeness: a generic (non-personal) User-Agent, an on-disk response cache so
re-runs don't re-hit the server, a minimum interval between live requests, and
retry-with-backoff. No personal data is ever sent in request headers.

Output: one metadata-fenced `.md` per section, matching the format in
`data/*/README.md`, so `regrag.corpus` parses it with no changes.
"""

from __future__ import annotations

import time
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from hashlib import sha1
from pathlib import Path

NS = {"l": "http://www.legislation.gov.uk/namespaces/legislation"}
USER_AGENT = "regrag-ingest/0.1 (+https://github.com/; portfolio RAG project)"
OGL_ATTRIBUTION = (
    "Contains public sector information licensed under the Open Government "
    "Licence v3.0 (https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/). "
    "Source: legislation.gov.uk."
)


@dataclass(frozen=True)
class SectionSpec:
    """One section to ingest. `mode` is 'current' (revised, in force) or
    'enacted' (the original text, used deliberately as a superseded source)."""

    number: str                 # e.g. "19", "1A", "1"
    mode: str = "current"       # "current" | "enacted"
    superseded_by: str = ""     # for enacted/superseded entries, the replacing id


class LegislationClient:
    """Thin, cached, polite HTTP client for legislation.gov.uk CLML."""

    def __init__(self, cache_dir: Path, min_interval: float = 0.5, max_retries: int = 3):
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.min_interval = min_interval
        self.max_retries = max_retries
        self._last_request = 0.0

    def get_xml(self, url: str) -> str:
        cache_file = self.cache_dir / (sha1(url.encode()).hexdigest() + ".xml")
        if cache_file.exists():
            return cache_file.read_text(encoding="utf-8")
        body = self._fetch_live(url)
        cache_file.write_text(body, encoding="utf-8")
        return body

    def _fetch_live(self, url: str) -> str:
        delay = self.min_interval
        for attempt in range(self.max_retries):
            wait = self.min_interval - (time.monotonic() - self._last_request)
            if wait > 0:
                time.sleep(wait)
            try:
                req = urllib.request.Request(
                    url, headers={"User-Agent": USER_AGENT, "Accept": "application/xml"}
                )
                with urllib.request.urlopen(req, timeout=30) as resp:
                    self._last_request = time.monotonic()
                    return resp.read().decode("utf-8")
            except urllib.error.HTTPError as exc:
                self._last_request = time.monotonic()
                if exc.code in (429, 500, 502, 503, 504) and attempt < self.max_retries - 1:
                    time.sleep(delay)
                    delay *= 2
                    continue
                raise
        raise RuntimeError(f"failed to fetch {url}")


# --- CLML parsing -------------------------------------------------------

def _parent_map(root: ET.Element) -> dict[ET.Element, ET.Element]:
    return {child: parent for parent in root.iter() for child in parent}


def _section_element(root: ET.Element, number: str) -> ET.Element | None:
    """The <P1> for this section (scoping to it excludes the separate
    <Commentaries> block, so amendment notes don't leak into the body)."""
    return root.find(f".//l:P1[@id='section-{number}']", NS)


def _text_of(elem: ET.Element) -> str:
    """Join all <Text> descendants of elem into paragraph-separated plain text."""
    paras = []
    for t in elem.findall(".//l:Text", NS):
        s = "".join(t.itertext()).strip()
        if s:
            paras.append(s)
    return "\n\n".join(paras)


def _is_repealed(body: str) -> bool:
    """Revised text of a repealed provision renders as a run of dots."""
    stripped = body.replace(".", "").replace(" ", "").strip()
    return len(stripped) < 10  # effectively empty once dots/spaces are removed


def _section_title(root: ET.Element, number: str) -> str:
    # Prefer the section group's heading; fall back to the P1's own Title.
    group = root.find(".//l:P1group/l:Title", NS)
    if group is not None and "".join(group.itertext()).strip():
        return "".join(group.itertext()).strip()
    p1 = _section_element(root, number)
    if p1 is not None:
        title = p1.find("l:Title", NS)
        if title is not None and "".join(title.itertext()).strip():
            return "".join(title.itertext()).strip()
    return f"Section {number}"


def _effective_date(root: ET.Element, number: str) -> str:
    """The section's in-force-from date: the nearest RestrictStartDate walking up
    from the <P1> (often carried on the enclosing <P1group>), not the document
    snapshot date on <Body>."""
    p1 = _section_element(root, number)
    if p1 is None:
        return ""
    parents = _parent_map(root)
    node: ET.Element | None = p1
    while node is not None:
        if node.get("RestrictStartDate"):
            return node.get("RestrictStartDate", "")
        if node.tag.endswith("}Body") or node.tag.endswith("}Legislation"):
            break
        node = parents.get(node)
    return ""


@dataclass(frozen=True)
class IngestResult:
    section_id: str
    status: str
    path: Path


class FsmaIngester:
    """Ingest a scoped slice of an Act (default: FSMA 2000) into `out_dir`."""

    def __init__(
        self,
        out_dir: Path,
        cache_dir: Path,
        act_path: str = "ukpga/2000/8",
        act_label: str = "FSMA 2000",
        base: str = "https://www.legislation.gov.uk",
    ):
        self.out_dir = out_dir
        self.act_path = act_path
        self.act_label = act_label
        self.base = base
        self.client = LegislationClient(cache_dir)

    def _section_url(self, number: str, mode: str) -> str:
        suffix = "/enacted" if mode == "enacted" else ""
        return f"{self.base}/{self.act_path}/section/{number}{suffix}/data.xml"

    def ingest(self, specs: list[SectionSpec], *, keep_repealed: bool = False) -> list[IngestResult]:
        self.out_dir.mkdir(parents=True, exist_ok=True)
        results: list[IngestResult] = []
        for spec in specs:
            url = self._section_url(spec.number, spec.mode)
            try:
                xml = self.client.get_xml(url)
            except Exception as exc:  # network hiccup (e.g. 504) — skip, don't abort
                results.append(
                    IngestResult(f"{self.act_label} s.{spec.number}",
                                 f"error: {type(exc).__name__}", self.out_dir)
                )
                continue
            root = ET.fromstring(xml)
            section_el = _section_element(root, spec.number) or root.find(".//l:Body", NS)
            body = _text_of(section_el) if section_el is not None else ""
            title = _section_title(root, spec.number)
            eff = _effective_date(root, spec.number)

            if spec.mode == "enacted":
                status, superseded_by = "superseded", spec.superseded_by
                section_id = f"{self.act_label} s.{spec.number} (as enacted)"
                filename = f"fsma2000-s{spec.number}-enacted.md"
            else:
                repealed = _is_repealed(body)
                if repealed and not keep_repealed:
                    results.append(IngestResult(f"{self.act_label} s.{spec.number}",
                                                "skipped-repealed", self.out_dir))
                    continue
                status = "superseded" if repealed else "in_force"
                superseded_by = ""
                section_id = f"{self.act_label} s.{spec.number}"
                filename = f"fsma2000-s{spec.number}.md"

            web_url = f"{self.base}/{self.act_path}/section/{spec.number}"
            if spec.mode == "enacted":
                web_url += "/enacted"

            path = self.out_dir / filename
            path.write_text(
                self._render(section_id, title, status, superseded_by, eff, web_url, body),
                encoding="utf-8",
            )
            results.append(IngestResult(section_id, status, path))
        return results

    @staticmethod
    def _render(section_id, title, status, superseded_by, eff, url, body) -> str:
        lines = [
            "---",
            f"section_id: {section_id}",
            f"title: {title}",
            f"status: {status}",
        ]
        if superseded_by:
            lines.append(f"superseded_by: {superseded_by}")
        if eff:
            lines.append(f"effective_date: {eff}")
        lines += [f"source_url: {url}", "---", "", body.strip(), "",
                  f"> {OGL_ATTRIBUTION}", ""]
        return "\n".join(lines)
