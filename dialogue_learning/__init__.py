"""Concept layer, evidence tiering and the pre-answer brief for dialogue-driven learning state.

See ARCHITECTURE.md for how the modules fit together:

    schema    extension tables (concepts, Q-matrix, concept evidence, brief log) on top of the core schema
    state     shared read queries and the default database path
    concepts  concept registry, alias retrieval, node-to-concept mapping (Q-matrix), concept prerequisites
    belief    evidence attribution and the three explanation tiers (当已知 / 一句带过 / 展开)
    brief     retrieval + tiering + rendering of the short status block injected before the model writes
    backtest  first-independent-attempt extraction used by `measure` and by future calibration
    doctor    environment checks for every entry point, and the installers' `doctor` subcommands
"""
