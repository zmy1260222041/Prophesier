"""Concept layer: concept registry, node-to-concept mapping (Q-matrix), alias retrieval, concept prerequisites.

A *concept* is a reusable idea ("softmax turns scores into probabilities that sum to 1") shared across
topics. A *node* is one checkable step in one topic's dependency graph. The Q-matrix (`node_concepts`)
says which concepts a node exercises, so evidence about a node becomes evidence about concepts, and
what the user showed in one topic informs the explanation depth in another.

Retrieval is deliberately lexical: aliases are matched against the normalised user message. Aliases
should therefore be the words this user actually types, in their own language, not textbook names.
"""

import json
import re
import unicodedata
from graphlib import CycleError, TopologicalSorter

from .schema import has_extension

CONCEPT_ID = re.compile(r"[a-z0-9][a-z0-9-]*")
WORDISH = re.compile(r"[a-z0-9]")
SEPARATORS = re.compile(r"[\s\-_]+")
CJK = re.compile(r"[㐀-鿿]")
LATIN_GAP = re.compile(r"(?<=[a-z0-9]) (?=[a-z0-9])")


def canonical(text):
    """Canonical form used for matching.

    NFKC, lower case, the possessive particle 的 removed; hyphens, underscores and whitespace collapse to
    one space, kept only between two Latin words. So "Softmax 的梯度" and "softmax梯度" both become
    "softmax梯度", and "KV-cache" becomes "kv cache".
    """
    text = unicodedata.normalize("NFKC", text).lower().replace("的", "")
    text = SEPARATORS.sub(" ", text).strip()
    kept = LATIN_GAP.sub("\x00", text)  # park the spaces that sit between two Latin words
    return kept.replace(" ", "").replace("\x00", " ")


# Words that, used alone as an alias, would match a large share of unrelated questions.
TOO_GENERIC = {
    "权重", "概率", "向量", "损失", "模型", "梯度", "矩阵", "训练", "参数", "数据", "函数", "输入", "输出",
    "loss", "model", "weight", "weights", "vector", "matrix", "gradient", "training", "probability", "input", "output",
}
GENERIC_FORMS = {canonical(word) for word in TOO_GENERIC}


def alias_problem(alias):
    """Why an alias is unfit for retrieval, or None. Not too generic; Latin aliases need ≥ 3 letters, CJK ≥ 2 characters.

    Everything is judged on the canonical form (after dropping 的, hyphens and the spaces between
    scripts), so "模-型" is as generic as "模型".
    """
    if not isinstance(alias, str) or not alias.strip():
        return "empty alias"
    text = alias.strip()
    form = canonical(text)
    if not form:
        return f"alias '{text}' is empty after normalization"
    if form in GENERIC_FORMS:
        return f"alias '{text}' is too generic"
    cjk = len(CJK.findall(form))
    latin = len(re.findall(r"[a-z]", form))
    if cjk == 0 and latin < 3:
        return f"alias '{text}' is too short (Latin aliases need at least 3 letters)"
    if cjk == 1 and latin == 0:
        return f"alias '{text}' is too short (CJK aliases need at least 2 characters)"
    return None


def alias_ok(alias):
    return alias_problem(alias) is None


def find_alias(message, alias):
    """Position of `alias` in an already-normalised message, or -1. Aliases that start or end with a letter or digit need a word boundary."""
    start = message.find(alias)
    while start != -1:
        end = start + len(alias)
        before_ok = not WORDISH.match(alias[0]) or start == 0 or not WORDISH.match(message[start - 1])
        after_ok = not WORDISH.match(alias[-1]) or end == len(message) or not WORDISH.match(message[end])
        if before_ok and after_ok:
            return start
        start = message.find(alias, start + 1)
    return -1


def check_id(value, field="concept id"):
    if not isinstance(value, str) or not CONCEPT_ID.fullmatch(value):
        raise ValueError(f"{field} must use lowercase letters, digits and hyphens: {value!r}")
    return value


def read_concept(item):
    """Validate one concept object and return it in canonical shape {id, label, definition, aliases, requires}."""
    if not isinstance(item, dict):
        raise ValueError("a concept must be a JSON object")
    cid = check_id(item.get("id"))
    fields = {}
    for name in ("label", "definition"):
        value = item.get(name)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"concept {cid} is missing {name}")
        fields[name] = value.strip()
    aliases = item.get("aliases")
    if not isinstance(aliases, list) or not aliases or not all(isinstance(a, str) and a.strip() for a in aliases):
        raise ValueError(f"concept {cid} needs a non-empty aliases array")
    problems = [problem for problem in map(alias_problem, aliases) if problem]
    if problems:
        raise ValueError(f"aliases of concept {cid} would match too eagerly: {'; '.join(problems)}")
    deduped = list(dict.fromkeys(a.strip() for a in aliases))
    requires = item.get("requires", [])
    if not isinstance(requires, list):
        raise ValueError(f"requires of concept {cid} must be an array of IDs")
    requires = sorted(set(check_id(r, f"prerequisite of {cid}") for r in requires))
    if cid in requires:
        raise ValueError(f"concept {cid} cannot require itself")
    return {"id": cid, **fields, "aliases": deduped, "requires": requires}


def load_concepts(db):
    """{id: concept} for every registered concept; empty when the extension tables do not exist."""
    if not has_extension(db):
        return {}
    prereqs = concept_prereqs(db)
    return {
        row[0]: {"id": row[0], "label": row[1], "definition": row[2], "aliases": json.loads(row[3]),
                 "requires": sorted(prereqs.get(row[0], ()))}
        for row in db.execute("SELECT id, label, definition, aliases FROM concepts ORDER BY id")
    }


def check_acyclic(edges):
    try:
        list(TopologicalSorter(edges).static_order())
    except CycleError as error:
        raise ValueError(f"concept prerequisites form a cycle: {' → '.join(error.args[1])}") from error


def upsert_concepts(db, items, now, update=False):
    """Register concepts. An existing concept with different content is an error unless update=True.

    Returns (added IDs, updated IDs). Identical re-registration is a no-op, so retries are safe.
    """
    existing = load_concepts(db)
    items = [read_concept(item) for item in items]
    known = existing.keys() | {item["id"] for item in items}
    for item in items:
        missing = [r for r in item["requires"] if r not in known]
        if missing:
            raise ValueError(f"prerequisites of concept {item['id']} are not registered: {', '.join(missing)}")
    edges = {cid: set(c["requires"]) for cid, c in existing.items()}
    edges.update({item["id"]: set(item["requires"]) for item in items})
    check_acyclic(edges)
    added, updated = [], []
    for item in items:
        old = existing.get(item["id"])
        if old == item:
            continue
        if old and not update:
            raise ValueError(
                f"concept {item['id']} already exists with different content; overwrite it with "
                "`concepts add --update` (the `graph` command cannot update a concept), "
                "or use `concepts merge` to merge duplicates")
        db.execute(
            """INSERT INTO concepts (id, label, definition, aliases, created_at, updated_at)
               VALUES (?, ?, ?, ?, ?, ?)
               ON CONFLICT(id) DO UPDATE SET label = excluded.label, definition = excluded.definition,
                   aliases = excluded.aliases, updated_at = excluded.updated_at""",
            (item["id"], item["label"], item["definition"], json.dumps(item["aliases"], ensure_ascii=False), now, now),
        )
        (updated if old else added).append(item["id"])
        existing[item["id"]] = item
    # Write prerequisite edges only after every concept row exists, so a concept defined later in the
    # same batch can be referenced by an earlier one.
    for cid in added + updated:
        db.execute("DELETE FROM concept_prereqs WHERE concept = ?", (cid,))
        db.executemany("INSERT INTO concept_prereqs (concept, requires) VALUES (?, ?)",
                       [(cid, r) for r in existing[cid]["requires"]])
    return added, updated


def read_mapping(items, node):
    """One node's concepts: ["id", ...] (equal weights) or [{"id", "weight"}, ...] (weights sum to 1)."""
    if not isinstance(items, list) or not 1 <= len(items) <= 4:
        raise ValueError(f"node {node} needs 1-4 concepts")
    if all(isinstance(i, str) for i in items):
        items = [{"id": i, "weight": 1 / len(items)} for i in items]
    pairs = []
    for item in items:
        if not isinstance(item, dict):
            raise ValueError(f"concepts of node {node} must be IDs or {{id, weight}} objects")
        weight = item.get("weight")
        if not isinstance(weight, (int, float)) or not 0 < weight <= 1:
            raise ValueError(f"weights of node {node} must be in (0, 1]")
        pairs.append((check_id(item.get("id")), float(weight)))
    if len({c for c, _ in pairs}) != len(pairs):
        raise ValueError(f"node {node} lists the same concept twice")
    total = sum(w for _, w in pairs)
    if abs(total - 1) > 0.011:
        raise ValueError(f"weights of node {node} sum to {total:.2f}, expected 1")
    return [(c, w / total) for c, w in pairs]


def set_node_concepts(db, topic, mappings):
    """mappings: {node: [...]}. Replaces the mapping of exactly these nodes."""
    known_nodes = {row[0] for row in db.execute("SELECT id FROM nodes WHERE topic = ?", (topic,))}
    concepts = load_concepts(db)
    rows = []
    for node, items in mappings.items():
        if node not in known_nodes:
            raise ValueError(f"topic {topic} has no node {node}")
        pairs = read_mapping(items, node)
        missing = [c for c, _ in pairs if c not in concepts]
        if missing:
            raise ValueError(f"node {node} references unregistered concepts: {', '.join(missing)}")
        rows.extend((topic, node, c, w) for c, w in pairs)
    changed = mapping_differs(db, topic, mappings)
    db.executemany("DELETE FROM node_concepts WHERE topic = ? AND node = ?", [(topic, n) for n in mappings])
    db.executemany("INSERT INTO node_concepts (topic, node, concept, weight) VALUES (?, ?, ?, ?)", rows)
    if changed:
        bump_mapping_revision(db, topic)
    return len(mappings)


def mapping_revision(db, topic):
    """A topic's mapping version: +1 for every actual change to its node mappings.

    It is separate from the graph revision (`topics.revision`) on purpose: pending check questions are
    attached to the graph revision, and a mapping change must not invalidate them.
    """
    if not has_extension(db):
        return 0
    row = db.execute("SELECT value FROM meta WHERE key = ?", (f"mapping_rev:{topic}",)).fetchone()
    return int(row[0]) if row else 0


def bump_mapping_revision(db, topic):
    db.execute(
        """INSERT INTO meta (key, value) VALUES (?, '1')
           ON CONFLICT(key) DO UPDATE SET value = CAST(CAST(value AS INTEGER) + 1 AS TEXT)""",
        (f"mapping_rev:{topic}",),
    )


def import_proposal(db, proposal, now, update=False):
    """Import {concepts, mappings} (the shape `concepts export` produces) and return counts. All or nothing."""
    if not isinstance(proposal, dict):
        raise ValueError("a proposal must be a JSON object with concepts and mappings")
    concepts, mappings = proposal.get("concepts", []), proposal.get("mappings", [])
    if not isinstance(concepts, list) or not isinstance(mappings, list):
        raise ValueError("concepts and mappings must both be arrays")
    by_topic = {}
    for index, mapping in enumerate(mappings):
        if not isinstance(mapping, dict) or not all(isinstance(mapping.get(k), str) for k in ("topic", "node")) \
                or "concepts" not in mapping:
            raise ValueError(f"mappings[{index}] needs topic, node and concepts")
        nodes = by_topic.setdefault(mapping["topic"], {})
        if mapping["node"] in nodes:
            raise ValueError(f"mappings[{index}]: node {mapping['topic']}/{mapping['node']} appears twice")
        nodes[mapping["node"]] = mapping["concepts"]
    added, updated = upsert_concepts(db, concepts, now, update)
    mapped = sum(set_node_concepts(db, topic, nodes) for topic, nodes in by_topic.items())
    return {"concepts_added": added, "concepts_updated": updated, "nodes_mapped": mapped}


def node_concepts(db, topic=None, retired=False):
    """{(topic, node): [(concept, weight), ...]}, heaviest first (the first one is the node's primary concept).

    By default only nodes in the current graph; with retired=True only nodes that left the current
    graph but still carry historical evidence.
    """
    if not has_extension(db):
        return {}
    query = """SELECT nc.topic, nc.node, nc.concept, nc.weight FROM node_concepts nc
               JOIN nodes n ON n.topic = nc.topic AND n.id = nc.node
               WHERE n.position IS """ + ("NULL" if retired else "NOT NULL")
    params = ()
    if topic is not None:
        query += " AND nc.topic = ?"
        params = (topic,)
    result = {}
    for t, n, c, w in db.execute(query + " ORDER BY nc.topic, nc.node, nc.weight DESC, nc.concept", params):
        result.setdefault((t, n), []).append((c, w))
    return result


def mapping_differs(db, topic, mappings):
    """Whether a payload's node mappings differ from what the database holds (weights compared to 1e-9)."""
    stored = node_concepts(db, topic)
    for node, items in mappings.items():
        new = sorted(read_mapping(items, node))
        old = sorted(stored.get((topic, node), []))
        if [c for c, _ in new] != [c for c, _ in old] or any(abs(a - b) > 1e-9 for (_, a), (_, b) in zip(new, old)):
            return True
    return False


def mapping_overwrites(db, topic, mappings):
    """Whether a payload would change an existing node mapping (mapping a still-unmapped node is not an overwrite)."""
    stored = node_concepts(db, topic)
    return any((topic, node) in stored and mapping_differs(db, topic, {node: items})
               for node, items in mappings.items())


def mapping_required(db):
    """Strict mode: after a `graph` write the current graph may not contain unmapped nodes."""
    if not has_extension(db):
        return False
    row = db.execute("SELECT value FROM meta WHERE key = 'require_node_concepts'").fetchone()
    return row is not None and row[0] == "1"


def set_mapping_required(db, required):
    db.execute(
        """INSERT INTO meta (key, value) VALUES ('require_node_concepts', ?)
           ON CONFLICT(key) DO UPDATE SET value = excluded.value""",
        ("1" if required else "0",),
    )


def unmapped_nodes(db, topic=None):
    query = "SELECT topic, id FROM nodes WHERE position IS NOT NULL"
    params = ()
    if topic is not None:
        query += " AND topic = ?"
        params = (topic,)
    mapped = node_concepts(db, topic)
    return [(t, n) for t, n in db.execute(query + " ORDER BY topic, position", params) if (t, n) not in mapped]


def concept_prereqs(db):
    """Registered direct prerequisites: {concept: {requires, ...}}."""
    if not has_extension(db):
        return {}
    prereqs = {}
    for concept, requires in db.execute("SELECT concept, requires FROM concept_prereqs"):
        prereqs.setdefault(concept, set()).add(requires)
    return prereqs


def derived_concept_prereqs(db):
    """Candidate prerequisites derived from the node graphs. A diagnostic aid only, never used for tiering.

    Looks at each node's primary concept (largest weight) and drops concepts the node maps itself.
    Even so, composite nodes pull in unrelated prerequisites (a node about "logarithms turn division
    into subtraction" would inherit "linear classifier scores"), so real prerequisites must be
    registered explicitly on the concept.
    """
    mapping = node_concepts(db)
    primary = {key: pairs[0][0] for key, pairs in mapping.items()}
    prereqs = {}
    for topic, node, requires in db.execute(
        "SELECT topic, id, prerequisites FROM nodes WHERE position IS NOT NULL"
    ):
        if (topic, node) not in primary:
            continue
        mine = {c for c, _ in mapping[(topic, node)]}
        upstream = {primary[(topic, r)] for r in json.loads(requires) if (topic, r) in primary}
        prereqs.setdefault(primary[(topic, node)], set()).update(upstream - mine)
    return prereqs


def match_message(concepts, message):
    """{concept: [matched aliases]}; aliases are compared in canonical form."""
    text = canonical(message)
    hits = {}
    for cid, concept in concepts.items():
        for alias in concept["aliases"]:
            form = canonical(alias)
            if alias_ok(alias) and find_alias(text, form) != -1:
                hits.setdefault(cid, []).append(alias)
    return hits


def search(db, text, limit=10):
    """Find concepts by alias, ID and label.

    Ranking: ID or alias equal to the query > an alias contained in the query (longer = more specific)
    > the query contained in an alias (closer = better) > appears only in the ID or label. A query that
    normalises to nothing returns nothing.
    """
    query = canonical(text)
    if not query:
        return []
    scored = []
    concepts = load_concepts(db)
    for cid, concept in concepts.items():
        forms = [(alias, canonical(alias)) for alias in concept["aliases"]]
        matched = [alias for alias, form in forms if form and (form in query or query in form)]
        if query == canonical(cid) or any(form == query for _, form in forms):
            score = 4000
        elif any(form and form in query for _, form in forms):
            score = 3000 + max(len(form) for _, form in forms if form and form in query)
        elif matched:
            score = 2000 - min(len(form) - len(query) for _, form in forms if form and query in form)
        elif query in canonical(cid) or query in canonical(concept["label"]):
            score = 1000
        else:
            continue
        scored.append((score, cid, matched))
    scored.sort(key=lambda s: (-s[0], s[1]))
    return [dict(concepts[cid], matched=matched) for _, cid, matched in scored[:limit]]


def merge_concepts(db, source, target, now):
    """Merge `source` into `target`: mappings, indirect evidence, prerequisite edges and aliases move over; `source` is deleted."""
    concepts = load_concepts(db)
    for cid in (source, target):
        if cid not in concepts:
            raise ValueError(f"concept {cid} not found")
    if source == target:
        raise ValueError("cannot merge a concept into itself")
    affected = sorted({row[0] for row in db.execute("SELECT topic FROM node_concepts WHERE concept = ?", (source,))})
    for topic in affected:
        bump_mapping_revision(db, topic)
    for topic, node, weight in db.execute(
        "SELECT topic, node, weight FROM node_concepts WHERE concept = ?", (source,)
    ).fetchall():
        db.execute(
            """INSERT INTO node_concepts (topic, node, concept, weight) VALUES (?, ?, ?, ?)
               ON CONFLICT(topic, node, concept) DO UPDATE SET weight = min(1.0, weight + excluded.weight)""",
            (topic, node, target, weight),
        )
    db.execute("DELETE FROM node_concepts WHERE concept = ?", (source,))
    db.execute("UPDATE concept_evidence SET concept = ? WHERE concept = ?", (target, source))
    edges = concept_prereqs(db)
    moved = (edges.pop(source, set()) | edges.get(target, set())) - {target, source}
    edges[target] = moved
    for concept, requires in edges.items():
        if source in requires:
            requires.discard(source)
            if concept != target:
                requires.add(target)
    check_acyclic(edges)
    db.execute("DELETE FROM concept_prereqs")
    db.executemany("INSERT INTO concept_prereqs (concept, requires) VALUES (?, ?)",
                   [(c, r) for c, rs in edges.items() for r in sorted(rs)])
    aliases = list(dict.fromkeys(concepts[target]["aliases"] + concepts[source]["aliases"]))
    db.execute("UPDATE concepts SET aliases = ?, updated_at = ? WHERE id = ?",
               (json.dumps(aliases, ensure_ascii=False), now, target))
    db.execute("DELETE FROM concepts WHERE id = ?", (source,))
    return dict(load_concepts(db)[target])


def export(db, include_retired=False):
    """Export the concept table and the current graph's node mappings; weights keep full precision, so the result can be re-imported as is.

    With include_retired=True, `retired_mappings` is added: mappings of nodes that left the current
    graph, with the node's label and prerequisites, as a reference when rebuilding a graph. `import`
    ignores that key.
    """
    result = {
        "concepts": list(load_concepts(db).values()),
        "mappings": [
            {"topic": t, "node": n, "concepts": [{"id": c, "weight": w} for c, w in pairs]}
            for (t, n), pairs in sorted(node_concepts(db).items())
        ],
    }
    if include_retired:
        retired = node_concepts(db, retired=True)
        rows = []
        for (t, n), pairs in sorted(retired.items()):
            label, requires = db.execute(
                "SELECT label, prerequisites FROM nodes WHERE topic = ? AND id = ?", (t, n)).fetchone()
            rows.append({"topic": t, "node": n, "label": label, "requires": json.loads(requires),
                         "concepts": [{"id": c, "weight": w} for c, w in pairs]})
        result["retired_mappings"] = rows
    return result
