"""Query-time validity engine pruning superseded, revoked, draft, and expired bulletins."""

from __future__ import annotations

from collections import deque
from dataclasses import replace
from datetime import datetime
from typing import Any, Callable, Collection, Mapping, Sequence

from aviation_rag_guard.bulletin_epoch_index.contracts import BulletinRecord, EpochSnapshot
from aviation_rag_guard.core.manual_wal_db import parse_iso_utc
from aviation_rag_guard.manual_hybrid_fetch.contracts import HybridHit, HybridRetrievalResult
from aviation_rag_guard.superseded_doc_prune.contracts import (
    PrunedCandidateRecord,
    PrunedEvidenceBundle,
    RetainedEvidenceItem,
)
from aviation_rag_guard.troubleshoot_rewriter.contracts import ManualChunkSpan, RewrittenTroubleshootQuery

# Replacement-link visibility projected through the mechanic ACL at QA time.
REPLACEMENT_ACCESS_UNSCOPED = "UNSCOPED"
REPLACEMENT_ACCESS_AUTHORIZED = "AUTHORIZED"
REPLACEMENT_ACCESS_DENIED = "DENIED"
REPLACEMENT_ACCESS_NONE = "NONE"

# Callback supplied by the M4 retrieval facade to score target replacement chunks.
ReplacementChunkScorer = Callable[
    [RewrittenTroubleshootQuery, Sequence[str], Mapping[str, Sequence[ManualChunkSpan]]],
    Sequence[HybridHit],
]


def is_within_effective_window(bulletin: BulletinRecord, as_of_dt: datetime) -> tuple[bool, str]:
    """Check whether as_of_dt lies inside half-open [effective_from, effective_until)."""
    start_dt = parse_iso_utc(bulletin.effective_from)
    if as_of_dt < start_dt:
        return (False, "NOT_YET_EFFECTIVE")
    if bulletin.effective_until is not None:
        end_dt = parse_iso_utc(bulletin.effective_until)
        if as_of_dt >= end_dt:
            return (False, "EXPIRED_EFFECTIVE_WINDOW")
    return (True, "IN_EFFECTIVE_WINDOW")


def resolve_active_replacement(
    bulletin_id: str,
    snapshot: EpochSnapshot,
    as_of_dt: datetime,
) -> str | None:
    """Traverse supersede edges (BFS with cycle guard) to locate the effective replacement AD."""
    by_id = snapshot.by_id()
    queue: deque[str] = deque(snapshot.supersede_map.get(bulletin_id, ()))
    visited: set[str] = {bulletin_id}
    candidates: list[BulletinRecord] = []

    while queue:
        nxt_id = queue.popleft()
        if nxt_id in visited:
            continue
        visited.add(nxt_id)
        rec = by_id.get(nxt_id)
        if rec is None:
            continue
        in_window, _ = is_within_effective_window(rec, as_of_dt)
        if rec.status == "ACTIVE" and in_window:
            candidates.append(rec)
        for deeper in snapshot.supersede_map.get(nxt_id, ()):
            if deeper not in visited:
                queue.append(deeper)

    if not candidates:
        return None
    candidates.sort(key=lambda r: (-r.revision_no, r.bulletin_id))
    return candidates[0].bulletin_id


def check_bulletin_validity(
    bulletin: BulletinRecord,
    snapshot: EpochSnapshot,
    as_of_dt: datetime,
    pruning_policy: Mapping[str, Any] | None = None,
) -> tuple[bool, str, str | None, str]:
    """Evaluate if a bulletin is eligible to enter synthesis context at as_of_dt."""
    policy = pruning_policy or {}
    allow_draft = bool(policy.get("allow_draft", False))
    allow_revoked = bool(policy.get("allow_revoked", False))
    allow_superseded = bool(policy.get("allow_superseded", False))
    strict_window = bool(policy.get("strict_effective_window", True))

    replacement = resolve_active_replacement(bulletin.bulletin_id, snapshot, as_of_dt)

    if bulletin.status == "REVOKED" and not allow_revoked:
        return (
            False,
            "STATUS_REVOKED",
            replacement,
            f"bulletin {bulletin.bulletin_id} was revoked and cannot be cited",
        )

    if bulletin.status == "DRAFT" and not allow_draft:
        return (
            False,
            "STATUS_DRAFT",
            replacement,
            f"bulletin {bulletin.bulletin_id} is still in DRAFT state",
        )

    if bulletin.status == "SUPERSEDED" and not allow_superseded:
        return (
            False,
            "STATUS_SUPERSEDED",
            replacement,
            f"bulletin {bulletin.bulletin_id} is superseded"
            + (f" by {replacement}" if replacement else ""),
        )

    if replacement is not None and not allow_superseded:
        return (
            False,
            "SUPERSEDED_BY_ACTIVE_REVISION",
            replacement,
            f"bulletin {bulletin.bulletin_id} is superseded at query time by active {replacement}",
        )

    if strict_window:
        in_window, window_code = is_within_effective_window(bulletin, as_of_dt)
        if not in_window:
            return (
                False,
                window_code,
                replacement,
                f"bulletin {bulletin.bulletin_id} window [{bulletin.effective_from}, "
                f"{bulletin.effective_until or 'INF'}) excludes {as_of_dt.isoformat()}",
            )

    return (True, "ACTIVE_EFFECTIVE", None, "active and within effective window")


def collect_obsolete_bulletin_ids(
    snapshot: EpochSnapshot,
    as_of_utc: str,
    pruning_policy: Mapping[str, Any] | None = None,
) -> tuple[str, ...]:
    """Enumerate all bulletin IDs in snapshot that are invalid/obsolete at as_of_utc."""
    as_of_dt = parse_iso_utc(as_of_utc)
    obsolete: list[str] = []
    for rec in sorted(snapshot.bulletins, key=lambda b: b.bulletin_id):
        valid, _, _, _ = check_bulletin_validity(rec, snapshot, as_of_dt, pruning_policy)
        if not valid:
            obsolete.append(rec.bulletin_id)
    return tuple(obsolete)


def _redact_denied_replacement(record: PrunedCandidateRecord) -> PrunedCandidateRecord:
    """Project a pruned record through ACL: withhold replacement ids the mechanic cannot read."""
    return replace(
        record,
        replacement_bulletin_id=None,
        replacement_access=REPLACEMENT_ACCESS_DENIED,
        detail=(
            f"bulletin {record.doc_id} is obsolete and its resolved active replacement is "
            "outside this mechanic's authorized corpus; the replacement identifier is withheld"
        ),
    )


def _scope_pruned_records(
    pruned: Sequence[PrunedCandidateRecord],
    allowed_doc_ids: Collection[str],
) -> tuple[tuple[PrunedCandidateRecord, ...], dict[str, str]]:
    """Classify every replacement link by ACL visibility and redact denied identifiers.

    Returns the ACL-safe pruned records and an ``active_replacement_map`` containing
    only links whose replacement is authorized for the requesting mechanic.
    """
    scoped: list[PrunedCandidateRecord] = []
    visible_map: dict[str, str] = {}
    for record in pruned:
        rep_id = record.replacement_bulletin_id
        if rep_id is None:
            scoped.append(replace(record, replacement_access=REPLACEMENT_ACCESS_NONE))
            continue
        if rep_id in allowed_doc_ids:
            scoped.append(replace(record, replacement_access=REPLACEMENT_ACCESS_AUTHORIZED))
            visible_map[record.doc_id] = rep_id
        else:
            scoped.append(_redact_denied_replacement(record))
    return tuple(scoped), visible_map


def _recall_authorized_replacements(
    *,
    pruned: Sequence[PrunedCandidateRecord],
    final_retained: Sequence[RetainedEvidenceItem],
    by_id: Mapping[str, BulletinRecord],
    allowed_doc_ids: Collection[str],
    query: RewrittenTroubleshootQuery | None,
    chunks_by_doc: Mapping[str, Sequence[ManualChunkSpan]] | None,
    recall_scorer: ReplacementChunkScorer | None,
    max_chains: int,
    max_chunks_per_chain: int,
) -> list[RetainedEvidenceItem]:
    """Recall the best chunks of authorized current versions behind hit obsolete bulletins.

    Obsolete hits keep their warning role; their replacement chunks are added as
    ``REPLACEMENT_RECALL`` evidence so top_k truncation of the mixed candidate pool
    can never distort the current-version recall. Only ACL-authorized, effective
    replacement docs are fetched, and versions already retained are not duplicated.
    """
    if query is None or chunks_by_doc is None or recall_scorer is None:
        return []

    retained_doc_ids = {item.doc_id for item in final_retained}
    targets: dict[str, str] = {}
    for record in pruned:
        rep_id = record.replacement_bulletin_id
        if not rep_id or rep_id not in allowed_doc_ids:
            continue
        if rep_id in retained_doc_ids or rep_id in targets:
            continue
        targets[rep_id] = record.doc_id

    recalled: list[RetainedEvidenceItem] = []
    for rep_id in sorted(targets):
        if len({item.doc_id for item in recalled}) >= max_chains:
            break
        rep_rec = by_id.get(rep_id)
        if rep_rec is None or rep_rec.status != "ACTIVE":
            continue
        scored_hits = tuple(recall_scorer(query, [rep_id], chunks_by_doc))
        for hit in scored_hits[: max(1, max_chunks_per_chain)]:
            recalled.append(
                RetainedEvidenceItem(
                    hit=hit,
                    bulletin=rep_rec,
                    validity_verdict="ACTIVE_EFFECTIVE",
                    evidence_source="REPLACEMENT_RECALL",
                )
            )
    return recalled


def prune_hybrid_candidates(
    retrieval: HybridRetrievalResult,
    snapshot: EpochSnapshot,
    as_of_utc: str,
    pruning_policy: Mapping[str, Any] | None = None,
    *,
    authorized_doc_ids: Collection[str] | None = None,
    query: RewrittenTroubleshootQuery | None = None,
    chunks_by_doc: Mapping[str, Sequence[ManualChunkSpan]] | None = None,
    recall_scorer: ReplacementChunkScorer | None = None,
) -> PrunedEvidenceBundle:
    """Filter out obsolete candidates and repair recall via ACL-checked replacements.

    Without ``authorized_doc_ids`` the function preserves the historical pure
    validity-pruning behavior (no ACL projection, no replacement recall) so M5
    unit-level callers remain hermetic. When the QA entry supplies the mechanic
    mask, replacement identifiers the mechanic cannot read are redacted from the
    bundle and authorized current versions squeezed out by top_k are backfilled.
    """
    policy = pruning_policy or {}
    if retrieval.epoch != snapshot.epoch or retrieval.config_hash != snapshot.config_hash:
        raise ValueError(
            f"Stale retrieval epoch/config_hash ({retrieval.epoch}/{retrieval.config_hash[:8]}) "
            f"vs WAL snapshot ({snapshot.epoch}/{snapshot.config_hash[:8]})"
        )

    as_of_dt = parse_iso_utc(as_of_utc)
    by_id = snapshot.by_id()

    preliminary_retained: list[RetainedEvidenceItem] = []
    pruned: list[PrunedCandidateRecord] = []
    replacement_map: dict[str, str] = {}

    for hit in retrieval.hits:
        rec = by_id.get(hit.doc_id)
        if rec is None:
            pruned.append(
                PrunedCandidateRecord(
                    doc_id=hit.doc_id,
                    chunk_id=hit.chunk_id,
                    doc_family="UNKNOWN",
                    revision_no=0,
                    status="MISSING",
                    prune_reason="MISSING_FROM_EPOCH_SNAPSHOT",
                    replacement_bulletin_id=None,
                    detail=f"doc_id {hit.doc_id} does not exist in epoch {snapshot.epoch}",
                    replacement_access=REPLACEMENT_ACCESS_NONE,
                )
            )
            continue

        valid, verdict, replacement, detail = check_bulletin_validity(
            rec, snapshot, as_of_dt, pruning_policy
        )
        if valid:
            preliminary_retained.append(
                RetainedEvidenceItem(hit=hit, bulletin=rec, validity_verdict=verdict)
            )
        else:
            if replacement:
                replacement_map[rec.bulletin_id] = replacement
            pruned.append(
                PrunedCandidateRecord(
                    doc_id=rec.bulletin_id,
                    chunk_id=hit.chunk_id,
                    doc_family=rec.doc_family,
                    revision_no=rec.revision_no,
                    status=rec.status,
                    prune_reason=verdict,
                    replacement_bulletin_id=replacement,
                    detail=detail,
                    replacement_access=(
                        REPLACEMENT_ACCESS_UNSCOPED if replacement else REPLACEMENT_ACCESS_NONE
                    ),
                )
            )

    # Secondary safety guard: within any doc_family, retain only the highest active revision_no.
    max_rev_by_family: dict[str, int] = {}
    best_id_by_family: dict[str, str] = {}
    for item in preliminary_retained:
        fam = item.bulletin.doc_family
        if fam not in max_rev_by_family or item.bulletin.revision_no > max_rev_by_family[fam]:
            max_rev_by_family[fam] = item.bulletin.revision_no
            best_id_by_family[fam] = item.bulletin.bulletin_id

    final_retained: list[RetainedEvidenceItem] = []
    for item in preliminary_retained:
        fam = item.bulletin.doc_family
        if item.bulletin.revision_no < max_rev_by_family[fam]:
            rep_id = best_id_by_family[fam]
            replacement_map[item.bulletin.bulletin_id] = rep_id
            pruned.append(
                PrunedCandidateRecord(
                    doc_id=item.bulletin.bulletin_id,
                    chunk_id=item.hit.chunk_id,
                    doc_family=fam,
                    revision_no=item.bulletin.revision_no,
                    status=item.bulletin.status,
                    prune_reason="LOWER_REVISION_IN_FAMILY",
                    replacement_bulletin_id=rep_id,
                    detail=f"dropped revision {item.bulletin.revision_no} in favor of {rep_id}",
                    replacement_access=REPLACEMENT_ACCESS_UNSCOPED,
                )
            )
        else:
            final_retained.append(item)

    # Mechanic-scoped projection: redact replacement ids outside the ACL mask and
    # backfill authorized current versions lost to mixed-pool top_k truncation.
    recall_enabled = bool(policy.get("replacement_recall_enabled", True))
    max_chains = max(1, int(policy.get("replacement_recall_max_chains", 6)))
    max_chunks_per_chain = max(1, int(policy.get("replacement_recall_max_chunks_per_chain", 2)))

    replacement_recall_count = 0
    if authorized_doc_ids is None:
        output_pruned: tuple[PrunedCandidateRecord, ...] = tuple(pruned)
        output_replacement_map = dict(replacement_map)
        input_count = len(retrieval.hits)
    else:
        allowed_set = set(authorized_doc_ids)
        output_pruned, output_replacement_map = _scope_pruned_records(pruned, allowed_set)
        recalled_items: list[RetainedEvidenceItem] = []
        if recall_enabled:
            recalled_items = _recall_authorized_replacements(
                pruned=pruned,
                final_retained=final_retained,
                by_id=by_id,
                allowed_doc_ids=allowed_set,
                query=query,
                chunks_by_doc=chunks_by_doc,
                recall_scorer=recall_scorer,
                max_chains=max_chains,
                max_chunks_per_chain=max_chunks_per_chain,
            )
        final_retained.extend(recalled_items)
        replacement_recall_count = len(recalled_items)
        # Recalled chunks are additional candidates admitted after truncation; they
        # enter retained accounting so retained+pruned == input_count stays exact.
        input_count = len(retrieval.hits) + replacement_recall_count

    obsolete_ids = tuple(sorted({rec.doc_id for rec in output_pruned}))
    conserved = (len(final_retained) + len(output_pruned)) == input_count

    return PrunedEvidenceBundle(
        mechanic_id=retrieval.mechanic_id,
        as_of_utc=as_of_utc,
        epoch=snapshot.epoch,
        acl_edition=snapshot.acl_edition,
        config_hash=snapshot.config_hash,
        input_count=input_count,
        retained=tuple(final_retained),
        pruned=output_pruned,
        superseded_doc_ids=obsolete_ids,
        active_replacement_map=output_replacement_map,
        accounting_conserved=conserved,
        replacement_recall_count=replacement_recall_count,
    )
