from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from cowork_meet_ab.cowork_ab_ledger.service import CoworkAbLedgerService
from cowork_meet_ab.meet_exp_registry.contracts import (
    BROADCAST_SUBSYSTEMS,
    RevisionPublishRequest,
    StaleRevisionError,
)
from cowork_meet_ab.meet_exp_registry.service import MeetExpRegistryService
from cowork_meet_ab.noshow_breaker_gate.service import NoshowBreakerGateService
from cowork_meet_ab.space_mutex_matrix.contracts import ExperimentLayerRule, PriorityTier
from cowork_meet_ab.space_mutex_matrix.service import SpaceMutexMatrixService
from cowork_meet_ab.wal_vault import WalVault


class TestMeetExpRegistry(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmp.name) / "registry.sqlite3"
        self.vault = WalVault(self.db_path)
        self.matrix = SpaceMutexMatrixService()
        self.breaker = NoshowBreakerGateService()
        self.ledger = CoworkAbLedgerService()
        self.registry = MeetExpRegistryService(
            vault=self.vault,
            matrix_service=self.matrix,
            breaker_service=self.breaker,
            ledger_service=self.ledger,
        )
        self.base_policy = {"max_noshow_rate": 0.16, "total_buckets": 1000}
        self.base_layers = [
            {
                "rule_id": "rule_v1",
                "layer_id": "layer_room_rank",
                "experiment_id": "exp_v1",
                "tier": "MUTEX_DOMAIN_EXCLUSIVE",
                "mutex_domain": "room_ranking_core",
                "salt": "salt_1",
                "priority_weight": 70,
                "bucket_start": 0,
                "bucket_end": 500,
                "start_utc": "2026-01-01T00:00:00Z",
                "end_utc": "2027-01-01T00:00:00Z",
                "strategy": "rank_v1",
            }
        ]

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_initial_publish_creates_monotone_version_and_epochs(self) -> None:
        rev, broadcast = self.registry.publish_revision(
            RevisionPublishRequest(expected_version=0, policy=self.base_policy, layers=self.base_layers)
        )
        self.assertEqual(rev.version_id, 1)
        self.assertEqual(broadcast.invalidated_subsystems, BROADCAST_SUBSYSTEMS)
        epochs = self.vault.list_cache_epochs()
        for subsystem in BROADCAST_SUBSYSTEMS:
            self.assertEqual(epochs[subsystem]["config_hash"], rev.config_hash)

    def test_optimistic_lock_rejects_stale_version(self) -> None:
        rev1, _ = self.registry.publish_revision(
            RevisionPublishRequest(expected_version=0, policy=self.base_policy, layers=self.base_layers)
        )
        rev2, _ = self.registry.publish_revision(
            RevisionPublishRequest(expected_version=rev1.version_id, policy={"max_noshow_rate": 0.12}, layers=self.base_layers)
        )
        self.assertEqual(rev2.version_id, 2)

        with self.assertRaises(StaleRevisionError) as ctx:
            self.registry.publish_revision(
                RevisionPublishRequest(expected_version=1, policy={"max_noshow_rate": 0.99}, layers=self.base_layers)
            )
        self.assertEqual(ctx.exception.expected_version, 1)
        self.assertEqual(ctx.exception.active_version, 2)
        active = self.registry.get_active_revision()
        assert active is not None
        self.assertEqual(active.version_id, 2)
        self.assertEqual(active.policy["max_noshow_rate"], 0.12)

    def test_publish_broadcasts_cache_invalidation_to_three_subsystems(self) -> None:
        rev1, _ = self.registry.publish_revision(
            RevisionPublishRequest(expected_version=0, policy=self.base_policy, layers=self.base_layers)
        )
        rule = ExperimentLayerRule.from_dict(self.base_layers[0])
        self.matrix.arbitrate([rule], {"layer_room_rank": 100}, "2026-12-06T08:00:00Z", config_hash=rev1.config_hash)
        self.ledger.build_summary_view(rev1.config_hash)

        rev2, broadcast = self.registry.publish_revision(
            RevisionPublishRequest(expected_version=1, policy={"max_noshow_rate": 0.14}, layers=self.base_layers)
        )
        self.assertEqual(broadcast.cleared_entries_by_subsystem["space_mutex_matrix"], 1)
        self.assertEqual(broadcast.cleared_entries_by_subsystem["cowork_ab_ledger"], 1)
        self.assertEqual(self.matrix.active_config_hash, rev2.config_hash)
        self.assertEqual(self.breaker.active_config_hash, rev2.config_hash)
        self.assertEqual(self.ledger.active_config_hash, rev2.config_hash)

    def test_rollback_injects_emergency_freeze_and_increments_version(self) -> None:
        self.registry.publish_revision(
            RevisionPublishRequest(expected_version=0, policy=self.base_policy, layers=self.base_layers)
        )
        self.registry.publish_revision(
            RevisionPublishRequest(expected_version=1, policy={"max_noshow_rate": 0.20}, layers=self.base_layers)
        )
        rolled, broadcast = self.registry.rollback_to_version(
            expected_version=2,
            target_version=1,
            freeze_experiment_id="exp_v1",
        )
        self.assertEqual(rolled.version_id, 3)
        self.assertEqual(rolled.status, "ROLLED_BACK")
        self.assertEqual(rolled.source_version, 1)
        self.assertTrue(any(layer["tier"] == PriorityTier.EMERGENCY_FREEZE.value for layer in rolled.layers))
        self.assertEqual(len(broadcast.invalidated_subsystems), 3)

    def test_rollback_rejects_missing_target_or_stale_expected_version(self) -> None:
        self.registry.publish_revision(
            RevisionPublishRequest(expected_version=0, policy=self.base_policy, layers=self.base_layers)
        )
        with self.assertRaises(ValueError):
            self.registry.rollback_to_version(expected_version=1, target_version=99)
        with self.assertRaises(StaleRevisionError):
            self.registry.rollback_to_version(expected_version=0, target_version=1)

    def test_reloaded_vault_preserves_monotone_revision_history(self) -> None:
        self.registry.publish_revision(
            RevisionPublishRequest(expected_version=0, policy=self.base_policy, layers=self.base_layers)
        )
        self.registry.publish_revision(
            RevisionPublishRequest(expected_version=1, policy={"max_noshow_rate": 0.15}, layers=self.base_layers)
        )
        reloaded = MeetExpRegistryService(vault=WalVault(self.db_path))
        history = reloaded.list_revisions()
        self.assertEqual([r.version_id for r in history], [1, 2])
        active = reloaded.get_active_revision()
        assert active is not None
        self.assertEqual(active.version_id, 2)

    def test_rollback_freeze_is_scoped_to_the_failing_experiment(self) -> None:
        nudge_layer = {
            "rule_id": "rule_nudge",
            "layer_id": "layer_checkin_nudge",
            "experiment_id": "exp_nudge",
            "tier": "ORTHOGONAL_LAYER",
            "mutex_domain": "nudge",
            "salt": "salt_nudge",
            "priority_weight": 50,
            "bucket_start": 0,
            "bucket_end": 1000,
            "start_utc": "2026-01-01T00:00:00Z",
            "end_utc": "2026-12-31T23:59:59Z",
            "strategy": "nudge_10m",
        }
        layers = [self.base_layers[0], nudge_layer]
        self.registry.publish_revision(
            RevisionPublishRequest(expected_version=0, policy=self.base_policy, layers=layers)
        )
        rolled, _ = self.registry.rollback_to_version(
            expected_version=1,
            target_version=1,
            freeze_experiment_id="exp_v1",
        )
        freezes = [layer for layer in rolled.layers if layer["tier"] == PriorityTier.EMERGENCY_FREEZE.value]
        self.assertEqual(len(freezes), 1)
        freeze = freezes[0]
        self.assertEqual(freeze["freeze_target_experiment_id"], "exp_v1")
        self.assertEqual(freeze["layer_id"], "layer_room_rank")
        self.assertEqual(freeze["mutex_domain"], "room_ranking_core")
        self.assertEqual(freeze["bucket_start"], 0)
        self.assertEqual(freeze["bucket_end"], 500)
        self.assertNotEqual(freeze["mutex_domain"], "global_emergency")
        self.assertNotIn("layer_checkin_nudge", {layer["layer_id"] for layer in freezes})
        # Freeze window inherits the experiment's own half-open window rather than a fixed 2028 cap.
        self.assertEqual(freeze["end_utc"], self.base_layers[0]["end_utc"])

        decision = self.matrix.arbitrate(
            [ExperimentLayerRule.from_dict(layer) for layer in rolled.layers],
            {"layer_room_rank": 100, "layer_checkin_nudge": 100},
            "2026-12-06T08:00:00Z",
            config_hash=rolled.config_hash,
        )
        self.assertEqual(decision.freeze_scope.frozen_experiment_ids, ("exp_v1",))
        assert decision.primary_rule is not None
        self.assertEqual(decision.primary_rule.rule_id, "rule_nudge")

    def test_rollback_keeps_concurrent_unrelated_publish_effective(self) -> None:
        unrelated = {
            "rule_id": "rule_new_buffer",
            "layer_id": "layer_new_buffer",
            "experiment_id": "exp_new_buffer",
            "tier": "ORTHOGONAL_LAYER",
            "mutex_domain": "new_buffer",
            "salt": "salt_new_buffer",
            "priority_weight": 30,
            "bucket_start": 0,
            "bucket_end": 1000,
            "start_utc": "2026-01-01T00:00:00Z",
            "end_utc": "2026-12-31T23:59:59Z",
            "strategy": "buffer_15m",
        }
        self.registry.publish_revision(
            RevisionPublishRequest(expected_version=0, policy=self.base_policy, layers=self.base_layers)
        )
        # A concurrent engineer ships an unrelated experiment as version 2.
        self.registry.publish_revision(
            RevisionPublishRequest(expected_version=1, policy=self.base_policy, layers=[*self.base_layers, unrelated])
        )
        rolled, _ = self.registry.rollback_to_version(
            expected_version=2,
            target_version=1,
            freeze_experiment_id="exp_v1",
        )
        self.assertEqual(rolled.version_id, 3)
        rule_ids = {layer["rule_id"] for layer in rolled.layers}
        self.assertIn("rule_new_buffer", rule_ids)
        self.assertIn("freeze:exp_v1:rule_v1:v3", rule_ids)

    def test_rollback_does_not_resurrect_decommissioned_experiment(self) -> None:
        gone = {
            "rule_id": "rule_retired",
            "layer_id": "layer_retired",
            "experiment_id": "exp_retired",
            "tier": "ORTHOGONAL_LAYER",
            "mutex_domain": "retired",
            "salt": "salt_retired",
            "priority_weight": 40,
            "bucket_start": 0,
            "bucket_end": 1000,
            "start_utc": "2026-01-01T00:00:00Z",
            "end_utc": "2026-12-31T23:59:59Z",
            "strategy": "retired_v1",
        }
        self.registry.publish_revision(
            RevisionPublishRequest(expected_version=0, policy=self.base_policy, layers=[*self.base_layers, gone])
        )
        # The retired experiment is removed from the live revision before the rollback fires.
        self.registry.publish_revision(
            RevisionPublishRequest(expected_version=1, policy=self.base_policy, layers=self.base_layers)
        )
        rolled, _ = self.registry.rollback_to_version(
            expected_version=2,
            target_version=1,
            freeze_experiment_id="exp_v1",
        )
        self.assertNotIn("rule_retired", {layer["rule_id"] for layer in rolled.layers})

    def test_previous_rollback_freeze_is_replaced_not_accumulated(self) -> None:
        self.registry.publish_revision(
            RevisionPublishRequest(expected_version=0, policy=self.base_policy, layers=self.base_layers)
        )
        first, _ = self.registry.rollback_to_version(
            expected_version=1, target_version=1, freeze_experiment_id="exp_v1"
        )
        second, _ = self.registry.rollback_to_version(
            expected_version=first.version_id, target_version=1, freeze_experiment_id="exp_v1"
        )
        freezes = [layer for layer in second.layers if layer["tier"] == PriorityTier.EMERGENCY_FREEZE.value]
        self.assertEqual(len(freezes), 1)
        self.assertEqual(freezes[0]["rule_id"], f"freeze:exp_v1:rule_v1:v{second.version_id}")

    def test_freeze_covers_every_live_split_of_the_failing_experiment(self) -> None:
        second_split = {
            **self.base_layers[0],
            "rule_id": "rule_v1_split_b",
            "bucket_start": 500,
            "bucket_end": 1000,
        }
        self.registry.publish_revision(
            RevisionPublishRequest(
                expected_version=0, policy=self.base_policy, layers=[self.base_layers[0], second_split]
            )
        )
        rolled, _ = self.registry.rollback_to_version(
            expected_version=1, target_version=1, freeze_experiment_id="exp_v1"
        )
        freezes = [layer for layer in rolled.layers if layer["tier"] == PriorityTier.EMERGENCY_FREEZE.value]
        self.assertEqual({layer["freeze_source_rule_id"] for layer in freezes}, {"rule_v1", "rule_v1_split_b"})
        self.assertEqual({(layer["bucket_start"], layer["bucket_end"]) for layer in freezes}, {(0, 500), (500, 1000)})


if __name__ == "__main__":
    unittest.main()
