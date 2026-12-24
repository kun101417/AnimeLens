"""Conservative work-aware Danbooru character tag disambiguation.

Pure functions only: no database or network I/O.
"""

import re

_QUALIFIER_RE = re.compile(r"_\(([^()]+)\)$")


def select_danbooru_wiki(names, expected_work_names, lookup_fn, normalize_fn):
    """Disambiguate a Danbooru character wiki entry.

    Returns ``(wiki_dict_or_None, strategy_or_None)`` where strategy is one of
    ``'exact_alias_index'``, ``'variant_base_tag'``,
    ``'work_qualifier_disambiguated'``, ``'work_body_disambiguated'`` or ``None``.
    """
    seen = set()
    ordered_names = []
    for name in names:
        if not name:
            continue
        norm = normalize_fn(name)
        if not norm or norm in seen:
            continue
        seen.add(norm)
        ordered_names.append(name)

    expected = {normalize_fn(w) for w in expected_work_names if w}

    pool = {}
    for name in ordered_names:
        cands = lookup_fn(normalize_fn(name))
        if not isinstance(cands, list):
            continue
        by_title = {}
        for wiki in cands:
            title = wiki.get("title") if isinstance(wiki, dict) else None
            if title:
                by_title[title] = wiki

        if not by_title:
            continue
        # Only accept an unverified single alias hit if no earlier alias was already ambiguous.
        if not pool and len(by_title) == 1:
            wiki = next(iter(by_title.values()))
            return (wiki, "exact_alias_index")

        # Variant-family collapse: unique base tag with no qualifier such that
        # every other title is base + '_(...)'.
        if not pool:
            bases = [t for t in by_title if "_(" not in t]
            if len(bases) == 1:
                base = bases[0]
                prefix = base + "_("
                if all(t == base or t.startswith(prefix) for t in by_title):
                    return (by_title[base], "variant_base_tag")

        pool.update(by_title)

    if pool and expected:
        qualifier_hits = []
        for title, wiki in pool.items():
            m = _QUALIFIER_RE.search(title)
            if m and normalize_fn(m.group(1)) in expected:
                qualifier_hits.append(wiki)
        if len(qualifier_hits) == 1:
            return (qualifier_hits[0], "work_qualifier_disambiguated")

        if not qualifier_hits:
            body_hits = []
            for wiki in pool.values():
                body = wiki.get("body") or ""
                body_norm = normalize_fn(body[:800])
                if any(len(w) >= 4 and w in body_norm for w in expected):
                    body_hits.append(wiki)
            if len(body_hits) == 1:
                return (body_hits[0], "work_body_disambiguated")

    return (None, None)
