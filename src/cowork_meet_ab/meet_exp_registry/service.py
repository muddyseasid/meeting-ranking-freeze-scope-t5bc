from __future__ import annotations

import hashlib
import json
from typing import Any

from cowork_meet_ab.cowork_ab_ledger.service import CoworkAbLedgerService
from cowork_meet_ab.noshow_breaker_gate.service import NoshowBreakerGateService
from cowork_meet_ab.space_mutex_matrix.service import SpaceMutexMatrixService
from cowork_meet_ab.wal_vault import WalOptimisticConflictError, WalVault

from .contracts import (
    BROADCAST_SUBSYSTEMS,
    ExperimentRevision,
    InvalidationBroadcast,
    RevisionPublishRequest,
    StaleRevisionError,
)


def compute_config_hash(policy: dict[str, Any], layers: list[dict[str, Any]], salt_marker: str = "") -> str:
    canonical = json.dumps(
        {
            "policy": policy,
            "layers": layers,
            "salt_marker": salt_marker,
        },
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _row_to_revision(row: dict[str, Any]) -> ExperimentRevision:
    return ExperimentRevision(
        version_id=int(row["version_id"]),
        config_hash=str(row["config_hash"]),
        policy=json.loads(str(row["policy_json"])),
        layers=json.loads(str(row["layers_json"])),
        status=str(row["status"]),
        actor=str(row["actor"]),
        reason=str(row["reason"]),
        source_version=int(row["source_version"]) if row.get("source_version") is not None else None,
        created_at_utc=str(row["created_at_utc"]),
    )


class MeetExpRegistryService:
    """Manages versioned experiment policies under SQLite WAL optimistic locking and broadcasts cache invalidations."""

    def __init__(
        self,
        vault: WalVault,
        matrix_service: SpaceMutexMatrixService | None = None,
        breaker_service: NoshowBreakerGateService | None = None,
        ledger_service: CoworkAbLedgerService | None = None,
    ) -> None:
        self.vault = vault
        self.matrix_service = matrix_service or SpaceMutexMatrixService()
        self.breaker_service = breaker_service or NoshowBreakerGateService()
        self.ledger_service = ledger_service or CoworkAbLedgerService()

    def get_active_revision(self) -> ExperimentRevision | None:
        row = self.vault.get_active_revision_row()
        return _row_to_revision(row) if row is not None else None

    def get_revision(self, version_id: int) -> ExperimentRevision | None:
        row = self.vault.get_revision_row(version_id)
        return _row_to_revision(row) if row is not None else None

    def list_revisions(self) -> list[ExperimentRevision]:
        return [_row_to_revision(row) for row in self.vault.list_revision_rows()]

    def _broadcast_invalidation(
        self,
        version_id: int,
        previous_config_hash: str,
        new_config_hash: str,
    ) -> InvalidationBroadcast:
        cleared = {
            "space_mutex_matrix": self.matrix_service.invalidate_for_config_hash(new_config_hash),
            "noshow_breaker_gate": self.breaker_service.invalidate_for_config_hash(new_config_hash),
            "cowork_ab_ledger": self.ledger_service.invalidate_for_config_hash(new_config_hash),
        }
        return InvalidationBroadcast(
            version_id=version_id,
            previous_config_hash=previous_config_hash,
            new_config_hash=new_config_hash,
            invalidated_subsystems=BROADCAST_SUBSYSTEMS,
            cleared_entries_by_subsystem=cleared,
        )

    def publish_revision(
        self,
        req: RevisionPublishRequest,
    ) -> tuple[ExperimentRevision, InvalidationBroadcast]:
        prev = self.get_active_revision()
        prev_hash = prev.config_hash if prev is not None else ""
        config_hash = compute_config_hash(req.policy, req.layers, salt_marker=f"v:{req.expected_version + 1}")
        policy_json = json.dumps(req.policy, sort_keys=True, ensure_ascii=False)
        layers_json = json.dumps(req.layers, sort_keys=True, ensure_ascii=False)

        try:
            row = self.vault.commit_revision_optimistic(
                expected_version=req.expected_version,
                config_hash=config_hash,
                policy_json=policy_json,
                layers_json=layers_json,
                status=req.status,
                actor=req.actor,
                reason=req.reason,
                subsystems=BROADCAST_SUBSYSTEMS,
                source_version=None,
            )
        except WalOptimisticConflictError as exc:
            raise StaleRevisionError(exc.expected_version, exc.actual_version) from exc

        revision = _row_to_revision(row)
        broadcast = self._broadcast_invalidation(revision.version_id, prev_hash, revision.config_hash)
        return revision, broadcast

    def _build_scoped_freeze(
        self, source_rule: dict[str, Any], experiment_id: str, version_id: int
    ) -> dict[str, Any]:
        """Builds an emergency freeze that only covers the failing experiment's own domain and split.

        The freeze window is derived from the experiment's own half-open window, so the freeze
        expires together with the experiment and routing falls back to recomputing on live rules.
        """
        return {
            "rule_id": f"freeze:{experiment_id}:{source_rule['rule_id']}:v{version_id}",
            "layer_id": str(source_rule["layer_id"]),
            "experiment_id": experiment_id,
            "tier": "EMERGENCY_FREEZE",
            "mutex_domain": str(source_rule.get("mutex_domain", source_rule["layer_id"])),
            "salt": str(source_rule.get("salt", "emergency_freeze")),
            "priority_weight": int(source_rule.get("priority_weight", 0)) + 1,
            "bucket_start": int(source_rule.get("bucket_start", 0)),
            "bucket_end": int(source_rule.get("bucket_end", 1000)),
            "start_utc": str(source_rule["start_utc"]),
            "end_utc": str(source_rule["end_utc"]),
            "strategy": "baseline_safe_fallback",
            "expected_split": {"control": 1.0},
            "enabled": True,
            "freeze_target_experiment_id": experiment_id,
            "freeze_source_rule_id": str(source_rule["rule_id"]),
        }

    def _compose_rollback_layers(
        self,
        prev: ExperimentRevision | None,
        target: ExperimentRevision,
        freeze_experiment_id: str | None,
        new_version_id: int,
    ) -> list[dict[str, Any]]:
        """Merges a rollback target against the live revision instead of restoring a stale snapshot.

        - Rules that exist both live and in the target are restored to the target attributes.
        - Rules added after the target stay live, so concurrent unrelated publishes keep running.
        - Target rules that are no longer live are not re-added, so decommissioned experiments
          cannot come back and take orders.
        - Any freeze rule left over from an earlier rollback is dropped; a fresh, scoped freeze
          is injected only for an experiment that is still live.
        """
        live_layers = [dict(layer) for layer in (prev.layers if prev is not None else target.layers)]
        target_by_rule_id = {str(layer["rule_id"]): layer for layer in target.layers}

        merged: list[dict[str, Any]] = []
        for layer in live_layers:
            if str(layer.get("tier")) == "EMERGENCY_FREEZE":
                continue
            target_layer = target_by_rule_id.get(str(layer["rule_id"]))
            merged.append(dict(target_layer) if target_layer is not None else layer)

        if freeze_experiment_id:
            frozen_sources = [
                layer
                for layer in merged
                if str(layer.get("experiment_id")) == freeze_experiment_id
                and str(layer.get("tier")) != "EMERGENCY_FREEZE"
            ]
            for live_rule in frozen_sources:
                merged.append(self._build_scoped_freeze(live_rule, freeze_experiment_id, new_version_id))

        return merged

    def rollback_to_version(
        self,
        expected_version: int,
        target_version: int,
        actor: str = "noshow_breaker",
        reason: str = "automatic_guardrail_rollback",
        freeze_experiment_id: str | None = None,
    ) -> tuple[ExperimentRevision, InvalidationBroadcast]:
        target = self.get_revision(target_version)
        if target is None:
            raise ValueError(f"target_version {target_version} does not exist")
        prev = self.get_active_revision()
        prev_hash = prev.config_hash if prev is not None else ""

        rolled_layers = self._compose_rollback_layers(
            prev,
            target,
            freeze_experiment_id,
            new_version_id=expected_version + 1,
        )

        config_hash = compute_config_hash(
            target.policy,
            rolled_layers,
            salt_marker=f"rollback:{expected_version + 1}:{target_version}",
        )
        policy_json = json.dumps(target.policy, sort_keys=True, ensure_ascii=False)
        layers_json = json.dumps(rolled_layers, sort_keys=True, ensure_ascii=False)

        try:
            row = self.vault.commit_revision_optimistic(
                expected_version=expected_version,
                config_hash=config_hash,
                policy_json=policy_json,
                layers_json=layers_json,
                status="ROLLED_BACK",
                actor=actor,
                reason=reason,
                subsystems=BROADCAST_SUBSYSTEMS,
                source_version=target_version,
            )
        except WalOptimisticConflictError as exc:
            raise StaleRevisionError(exc.expected_version, exc.actual_version) from exc

        revision = _row_to_revision(row)
        broadcast = self._broadcast_invalidation(revision.version_id, prev_hash, revision.config_hash)
        return revision, broadcast
