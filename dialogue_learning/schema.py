"""Extension tables: concept layer, indirect evidence, brief log.

`PRAGMA user_version` is deliberately left at 2. A reader that only knows versions 1 and 2 refuses to
open a database with any other number, which would make rolling back to an older script impossible.
The extension version lives in the `meta` table instead.

Tables are created only by write commands (`ensure_extension`). Read commands that meet a database
without the extension tables treat it as empty and never create anything.
"""

EXT_VERSION = 1

STATEMENTS = (
    "CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)",
    """CREATE TABLE IF NOT EXISTS concepts (
        id TEXT PRIMARY KEY,
        label TEXT NOT NULL,
        definition TEXT NOT NULL,
        aliases TEXT NOT NULL,
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL
    )""",
    # Q-matrix: which concepts a node exercises, and how much (weights of one node sum to 1).
    """CREATE TABLE IF NOT EXISTS node_concepts (
        topic TEXT NOT NULL,
        node TEXT NOT NULL,
        concept TEXT NOT NULL REFERENCES concepts(id),
        weight REAL NOT NULL CHECK (weight > 0 AND weight <= 1),
        PRIMARY KEY (topic, node, concept),
        FOREIGN KEY (topic, node) REFERENCES nodes(topic, id)
    )""",
    "CREATE INDEX IF NOT EXISTS node_concepts_by_concept ON node_concepts(concept)",
    """CREATE TABLE IF NOT EXISTS concept_prereqs (
        concept TEXT NOT NULL REFERENCES concepts(id),
        requires TEXT NOT NULL REFERENCES concepts(id),
        PRIMARY KEY (concept, requires),
        CHECK (concept != requires)
    )""",
    # Indirect evidence about a concept. Today only kind = 'feedback' is written (the one-letter
    # correction); 'implied' and 'inferred' are reserved for propagation and question-based inference.
    """CREATE TABLE IF NOT EXISTS concept_evidence (
        seq INTEGER PRIMARY KEY,
        concept TEXT NOT NULL REFERENCES concepts(id),
        kind TEXT NOT NULL CHECK (kind IN ('implied', 'inferred', 'feedback')),
        ln_lr REAL,
        outcome TEXT,
        topic TEXT,
        node TEXT,
        event TEXT,
        detail TEXT NOT NULL,
        created_at TEXT NOT NULL
    )""",
    "CREATE INDEX IF NOT EXISTS concept_evidence_by_concept ON concept_evidence(concept, created_at)",
    # One row per injected brief. Stores matched aliases and tier decisions, never the user's message.
    """CREATE TABLE IF NOT EXISTS briefs (
        id TEXT PRIMARY KEY,
        created_at TEXT NOT NULL,
        topic TEXT,
        matched TEXT NOT NULL,
        items TEXT NOT NULL,
        params_version TEXT NOT NULL
    )""",
)


def has_extension(db):
    return db.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'concepts'"
    ).fetchone() is not None


def ensure_extension(db):
    """Create the extension tables and add the `rounds.assumed` column; safe to call repeatedly.

    Must run inside a write transaction.
    """
    for statement in STATEMENTS:
        db.execute(statement)
    columns = {row[1] for row in db.execute("PRAGMA table_info(rounds)")}
    if "assumed" not in columns:
        db.execute("ALTER TABLE rounds ADD COLUMN assumed TEXT")
    db.execute(
        """INSERT INTO meta (key, value) VALUES ('ext_version', ?)
           ON CONFLICT(key) DO UPDATE SET value = excluded.value""",
        (str(EXT_VERSION),),
    )
