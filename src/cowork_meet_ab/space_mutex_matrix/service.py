from __future__ import annotations

from datetime import datetime, timezone
from typing import Iterable

from .contracts import (
    PRIORITY_TIER_RANK,
    ArbitrationDecision,
    ExperimentLayerRule,
    FreezeScopeReport,
    LayerConflictRecord,
    PriorityTier,
    WindowOverlapIssue,
)


def parse_utc_epoch(timestamp_str: str) -> float:
    """Parses ISO-8601 timestamps (including 'Z' and explicit offsets) to UTC epoch seconds."""
    text = timestamp_str.strip()
    if text.endswith("Z") or text.endswith("z"):
        text = text[:-1] + "+00:00"
    dt = datetime.fromisoformat(text)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc).timestamp()


def _rule_sort_key(rule: ExperimentLayerRule) -> tuple[int, int, str, str]:
    return (
        PRIORITY_TIER_RANK[rule.tier],
        -rule.priority_weight,
        rule.layer_id,
        rule.rule_id,
    )


def _is_scoped_freeze(rule: ExperimentLayerRule) -> bool:
    return rule.tier == PriorityTier.EMERGENCY_FREEZE and rule.freeze_target_experiment_id is not None


def _scoped_freeze_matches(freeze: ExperimentLayerRule, rule: ExperimentLayerRule) -> bool:
    """A scoped freeze only reaches the rule it names, inside the same mutex domain and layer."""
    return (
        rule.tier != PriorityTier.EMERGENCY_FREEZE
        and rule.layer_id == freeze.layer_id
        and rule.mutex_domain == freeze.mutex_domain
        and rule.experiment_id == freeze.freeze_target_experiment_id
    )


def _compose_matching(
    matching: list[ExperimentLayerRule],
) -> tuple[
    str,
    list[ExperimentLayerRule],
    list[ExperimentLayerRule],
    list[LayerConflictRecord],
    FreezeScopeReport,
]:
    """Removes rules hit by matched freezes and returns the survivors plus the actual freeze scope.

    Returns (kind, survivors, frozen, conflicts, freeze_scope) where kind is "UNSCOPED_FREEZE"
    when a global kill-switch matched (nothing survives), "SCOPED_FREEZE" when only named
    experiments were frozen, or "" when no freeze matched. ``continued_rule_ids`` in the
    returned scope is filled in by ``arbitrate`` after the remaining rule composition runs.
    """
    freezes = sorted((r for r in matching if r.tier == PriorityTier.EMERGENCY_FREEZE), key=_rule_sort_key)
    if not freezes:
        return "", list(matching), [], [], FreezeScopeReport()

    unscoped = [f for f in freezes if not _is_scoped_freeze(f)]

    frozen: list[ExperimentLayerRule] = []
    conflicts: list[LayerConflictRecord] = []

    if unscoped:
        dominant = unscoped[0]
        survivors: list[ExperimentLayerRule] = []
        for rule in matching:
            if rule.rule_id == dominant.rule_id:
                continue
            conflicts.append(
                LayerConflictRecord(
                    winning_rule_id=dominant.rule_id,
                    suppressed_rule_id=rule.rule_id,
                    winning_tier=dominant.tier.value,
                    suppressed_tier=rule.tier.value,
                    reason_code="SUPPRESSED_BY_EMERGENCY_FREEZE",
                )
            )
        scope = FreezeScopeReport(
            scope="GLOBAL_EMERGENCY",
            freeze_rule_ids=(dominant.rule_id,),
            frozen_rule_ids=tuple(r.rule_id for r in matching if r.rule_id != dominant.rule_id),
            frozen_experiment_ids=tuple(
                sorted({r.experiment_id for r in matching if r.rule_id != dominant.rule_id})
            ),
            suppressed_rule_ids=tuple(c.suppressed_rule_id for c in conflicts),
            effective_until_utc=dominant.end_utc,
        )
        return "UNSCOPED_FREEZE", survivors, frozen, conflicts, scope

    # Only scoped freezes matched: freeze exactly the named experiments.
    survivors = [r for r in matching if r.tier != PriorityTier.EMERGENCY_FREEZE]
    for freeze in freezes:
        for rule in list(survivors):
            if _scoped_freeze_matches(freeze, rule):
                survivors.remove(rule)
                frozen.append(rule)
                conflicts.append(
                    LayerConflictRecord(
                        winning_rule_id=freeze.rule_id,
                        suppressed_rule_id=rule.rule_id,
                        winning_tier=freeze.tier.value,
                        suppressed_tier=rule.tier.value,
                        reason_code="SCOPED_EMERGENCY_FREEZE",
                    )
                )
    scope = FreezeScopeReport(
        scope="SCOPED_EXPERIMENT",
        freeze_rule_ids=tuple(f.rule_id for f in freezes),
        freeze_target_experiment_ids=tuple(sorted({f.freeze_target_experiment_id for f in freezes if f.freeze_target_experiment_id})),
        frozen_rule_ids=tuple(r.rule_id for r in frozen),
        frozen_experiment_ids=tuple(sorted({r.experiment_id for r in frozen})),
        suppressed_rule_ids=tuple(r.rule_id for r in frozen),
        effective_until_utc=freezes[0].end_utc,
    )
    return "SCOPED_FREEZE", survivors, frozen, conflicts, scope


class SpaceMutexMatrixService:
    """Arbitrates experiment layer conflicts with deterministic priority tiers and half-open UTC windows."""

    def __init__(self) -> None:
        self._compiled_cache: dict[str, list[tuple[ExperimentLayerRule, float, float]]] = {}
        self._active_config_hash: str = ""
        self._invalidation_count: int = 0
        self._cache_hits: int = 0
        self._cache_misses: int = 0

    @property
    def active_config_hash(self) -> str:
        return self._active_config_hash

    @property
    def invalidation_count(self) -> int:
        return self._invalidation_count

    def cache_stats(self) -> dict[str, int | str]:
        return {
            "active_config_hash": self._active_config_hash,
            "cached_entries": len(self._compiled_cache),
            "invalidation_count": self._invalidation_count,
            "cache_hits": self._cache_hits,
            "cache_misses": self._cache_misses,
        }

    def invalidate_for_config_hash(self, new_config_hash: str) -> int:
        removed = len(self._compiled_cache)
        self._compiled_cache.clear()
        self._active_config_hash = new_config_hash
        self._invalidation_count += 1
        return removed

    def _compile_rules(
        self,
        rules: Iterable[ExperimentLayerRule],
        config_hash: str,
    ) -> tuple[list[tuple[ExperimentLayerRule, float, float]], bool]:
        if config_hash and config_hash == self._active_config_hash and config_hash in self._compiled_cache:
            self._cache_hits += 1
            return self._compiled_cache[config_hash], True

        self._cache_misses += 1
        compiled: list[tuple[ExperimentLayerRule, float, float]] = []
        for rule in sorted(rules, key=_rule_sort_key):
            start_epoch = parse_utc_epoch(rule.start_utc)
            end_epoch = parse_utc_epoch(rule.end_utc)
            if end_epoch <= start_epoch:
                raise ValueError(f"invalid half-open window for rule {rule.rule_id}: {rule.start_utc} >= {rule.end_utc}")
            if rule.bucket_end <= rule.bucket_start:
                raise ValueError(f"invalid half-open bucket span for rule {rule.rule_id}")
            compiled.append((rule, start_epoch, end_epoch))

        if config_hash:
            self._active_config_hash = config_hash
            self._compiled_cache[config_hash] = compiled
        return compiled, False

    def detect_window_overlaps(self, rules: Iterable[ExperimentLayerRule]) -> list[WindowOverlapIssue]:
        compiled = []
        for rule in rules:
            if not rule.enabled:
                continue
            start_ep = parse_utc_epoch(rule.start_utc)
            end_ep = parse_utc_epoch(rule.end_utc)
            compiled.append((rule, start_ep, end_ep))

        compiled.sort(key=lambda item: (item[0].layer_id, item[0].mutex_domain, item[1], item[0].rule_id))
        issues: list[WindowOverlapIssue] = []
        n = len(compiled)
        for i in range(n):
            r1, s1, e1 = compiled[i]
            if r1.tier == PriorityTier.EMERGENCY_FREEZE:
                continue
            for j in range(i + 1, n):
                r2, s2, e2 = compiled[j]
                if r2.tier == PriorityTier.EMERGENCY_FREEZE:
                    continue
                if r1.layer_id != r2.layer_id or r1.mutex_domain != r2.mutex_domain:
                    continue
                time_start = max(s1, s2)
                time_end = min(e1, e2)
                if time_start >= time_end:
                    continue
                b_start = max(r1.bucket_start, r2.bucket_start)
                b_end = min(r1.bucket_end, r2.bucket_end)
                if b_start < b_end:
                    ordered_ids = sorted((r1.rule_id, r2.rule_id))
                    issues.append(
                        WindowOverlapIssue(
                            layer_id=r1.layer_id,
                            mutex_domain=r1.mutex_domain,
                            rule_a=ordered_ids[0],
                            rule_b=ordered_ids[1],
                            overlap_start_epoch=time_start,
                            overlap_end_epoch=time_end,
                            bucket_overlap_start=b_start,
                            bucket_overlap_end=b_end,
                        )
                    )
        return issues

    def arbitrate(
        self,
        rules: Iterable[ExperimentLayerRule],
        buckets_by_layer: dict[str, int],
        query_time_utc: str,
        config_hash: str = "default",
    ) -> ArbitrationDecision:
        query_epoch = parse_utc_epoch(query_time_utc)
        compiled, cache_hit = self._compile_rules(rules, config_hash)
        overlap_issues = tuple(self.detect_window_overlaps(r for r, _, _ in compiled))

        matching: list[ExperimentLayerRule] = []
        for rule, start_ep, end_ep in compiled:
            if not rule.enabled:
                continue
            # Strictly half-open [start, end) time check
            if not (start_ep <= query_epoch < end_ep):
                continue
            bucket = buckets_by_layer.get(rule.layer_id)
            if rule.tier == PriorityTier.EMERGENCY_FREEZE:
                if bucket is None or (rule.bucket_start <= bucket < rule.bucket_end):
                    matching.append(rule)
                continue
            if bucket is None:
                continue
            if rule.bucket_start <= bucket < rule.bucket_end:
                matching.append(rule)

        diagnostics: list[str] = []
        if overlap_issues:
            diagnostics.append("TIME_WINDOW_OVERLAP_DETECTED")

        freeze_kind, candidates, frozen, freeze_conflicts, freeze_scope = _compose_matching(matching)
        suppressed: list[ExperimentLayerRule] = list(frozen)
        conflicts: list[LayerConflictRecord] = list(freeze_conflicts)
        primary_freeze = next(
            (r for r in sorted(matching, key=_rule_sort_key) if r.rule_id in freeze_scope.freeze_rule_ids),
            None,
        )

        if freeze_kind == "UNSCOPED_FREEZE":
            diagnostics.append("EMERGENCY_FREEZE_ACTIVE")
            assert primary_freeze is not None
            primary = primary_freeze
            suppressed = [r for r in matching if r.rule_id != primary.rule_id]
            if conflicts:
                diagnostics.append("RULE_CONFLICT_RESOLVED")
            return ArbitrationDecision(
                config_hash=config_hash,
                query_epoch_utc=query_epoch,
                primary_rule=primary,
                active_orthogonal_rules=(),
                suppressed_rules=tuple(suppressed),
                conflicts=tuple(conflicts),
                overlap_issues=overlap_issues,
                effective_strategy=primary.strategy,
                diagnostic_codes=tuple(diagnostics),
                cache_hit=cache_hit,
                freeze_scope=freeze_scope,
            )

        if freeze_kind == "SCOPED_FREEZE":
            diagnostics.append("EMERGENCY_FREEZE_SCOPED_TO_EXPERIMENT")
            if conflicts:
                diagnostics.append("RULE_CONFLICT_RESOLVED")
            if not candidates:
                diagnostics.append("NO_MATCHING_RULE_DEFAULT_BASELINE")
                return ArbitrationDecision(
                    config_hash=config_hash,
                    query_epoch_utc=query_epoch,
                    primary_rule=None,
                    active_orthogonal_rules=(),
                    suppressed_rules=tuple(suppressed),
                    conflicts=tuple(conflicts),
                    overlap_issues=overlap_issues,
                    effective_strategy="baseline_safe_fallback",
                    diagnostic_codes=tuple(diagnostics),
                    cache_hit=cache_hit,
                    freeze_scope=freeze_scope,
                )
        if not candidates:
            diagnostics.append("NO_MATCHING_RULE_DEFAULT_BASELINE")
            return ArbitrationDecision(
                config_hash=config_hash,
                query_epoch_utc=query_epoch,
                primary_rule=None,
                active_orthogonal_rules=(),
                suppressed_rules=(),
                conflicts=(),
                overlap_issues=overlap_issues,
                effective_strategy="baseline_safe_fallback",
                diagnostic_codes=tuple(diagnostics),
                cache_hit=cache_hit,
            )

        sorted_matches = sorted(candidates, key=_rule_sort_key)
        primary = sorted_matches[0]
        conflicts: list[LayerConflictRecord] = list(freeze_conflicts)
        active_orthogonal: list[ExperimentLayerRule] = []

        seen_mutex_domains: dict[str, ExperimentLayerRule] = {primary.mutex_domain: primary}
        if primary.tier == PriorityTier.ORTHOGONAL_LAYER:
            active_orthogonal.append(primary)
        for candidate in sorted_matches[1:]:
            if candidate.tier == PriorityTier.BASELINE_FALLBACK:
                suppressed.append(candidate)
                conflicts.append(
                    LayerConflictRecord(
                        winning_rule_id=primary.rule_id,
                        suppressed_rule_id=candidate.rule_id,
                        winning_tier=primary.tier.value,
                        suppressed_tier=candidate.tier.value,
                        reason_code="BASELINE_PREEMPTED_BY_ACTIVE_EXPERIMENT",
                    )
                )
                continue

            domain_winner = seen_mutex_domains.get(candidate.mutex_domain)
            if domain_winner is not None:
                suppressed.append(candidate)
                conflicts.append(
                    LayerConflictRecord(
                        winning_rule_id=domain_winner.rule_id,
                        suppressed_rule_id=candidate.rule_id,
                        winning_tier=domain_winner.tier.value,
                        suppressed_tier=candidate.tier.value,
                        reason_code="MUTEX_DOMAIN_CONFLICT",
                    )
                )
                continue

            if candidate.tier == PriorityTier.MUTEX_DOMAIN_EXCLUSIVE:
                if primary.tier == PriorityTier.MUTEX_DOMAIN_EXCLUSIVE:
                    suppressed.append(candidate)
                    conflicts.append(
                        LayerConflictRecord(
                            winning_rule_id=primary.rule_id,
                            suppressed_rule_id=candidate.rule_id,
                            winning_tier=primary.tier.value,
                            suppressed_tier=candidate.tier.value,
                            reason_code="EXCLUSIVE_TIER_PREEMPTED",
                        )
                    )
                    continue
                seen_mutex_domains[candidate.mutex_domain] = candidate
            elif candidate.tier == PriorityTier.ORTHOGONAL_LAYER:
                seen_mutex_domains[candidate.mutex_domain] = candidate
                active_orthogonal.append(candidate)

        if conflicts:
            diagnostics.append("RULE_CONFLICT_RESOLVED")

        strategies = [primary.strategy] + [
            r.strategy for r in active_orthogonal if r.rule_id != primary.rule_id
        ]
        effective_strategy = "+".join(strategies)

        if freeze_kind == "SCOPED_FREEZE":
            running_ids = {primary.rule_id} | {r.rule_id for r in active_orthogonal}
            continued_ids = tuple(sorted(running_ids))
            freeze_scope = FreezeScopeReport(
                scope=freeze_scope.scope,
                freeze_rule_ids=freeze_scope.freeze_rule_ids,
                freeze_target_experiment_ids=freeze_scope.freeze_target_experiment_ids,
                frozen_rule_ids=freeze_scope.frozen_rule_ids,
                frozen_experiment_ids=freeze_scope.frozen_experiment_ids,
                continued_rule_ids=continued_ids,
                suppressed_rule_ids=freeze_scope.suppressed_rule_ids,
                effective_until_utc=freeze_scope.effective_until_utc,
            )

        return ArbitrationDecision(
            config_hash=config_hash,
            query_epoch_utc=query_epoch,
            primary_rule=primary,
            active_orthogonal_rules=tuple(active_orthogonal),
            suppressed_rules=tuple(suppressed),
            conflicts=tuple(conflicts),
            overlap_issues=overlap_issues,
            effective_strategy=effective_strategy,
            diagnostic_codes=tuple(diagnostics),
            cache_hit=cache_hit,
            freeze_scope=freeze_scope,
        )
