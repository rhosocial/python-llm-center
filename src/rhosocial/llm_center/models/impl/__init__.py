# src/rhosocial/llm_center/models/impl/__init__.py

"""One package per database the ``llm`` schema supports.

The convention this family follows: ``models`` is dialect-neutral (the record
declarations and the table registry), and ``models/impl/<vendor>`` owns
everything a database dialect decides -- the named-query DDL declarations and
the order a deployment applies them in. A second database is a sibling here and
reuses the neutral pieces; it never edits this package.

PostgreSQL (:mod:`~rhosocial.llm_center.models.impl.postgres`) is the one vendor
this release ships. SQLite is the local test backend: it renders the same
declarations, it is not a separate implementation package.
"""
