from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from freezegun import freeze_time

from neurons.validator.db.client import DatabaseClient
from neurons.validator.db.dkg_operations import DkgDatabaseOperations
from neurons.validator.tasks.sync_miners_metadata import SyncMinersMetadata, registered_at
from neurons.validator.utils.logger.logger import NuminousLogger


class TestSyncMinersMetadataInit:
    def test_valid_initialization(self):
        logger = MagicMock(spec=NuminousLogger)
        dkg_operations = MagicMock(spec=DkgDatabaseOperations)

        task = SyncMinersMetadata(
            interval_seconds=300.0,
            dkg_operations=dkg_operations,
            netuid=99,
            network="test",
            logger=logger,
        )

        assert task.interval == 300.0
        assert task.dkg_operations == dkg_operations
        assert task.netuid == 99
        assert task.network == "test"
        assert task.logger == logger

    def test_invalid_interval_negative(self):
        logger = MagicMock(spec=NuminousLogger)
        dkg_operations = MagicMock(spec=DkgDatabaseOperations)

        with pytest.raises(ValueError, match="interval_seconds must be a positive"):
            SyncMinersMetadata(
                interval_seconds=-1.0,
                dkg_operations=dkg_operations,
                netuid=99,
                network="test",
                logger=logger,
            )

    def test_invalid_interval_zero(self):
        logger = MagicMock(spec=NuminousLogger)
        dkg_operations = MagicMock(spec=DkgDatabaseOperations)

        with pytest.raises(ValueError, match="interval_seconds must be a positive"):
            SyncMinersMetadata(
                interval_seconds=0.0,
                dkg_operations=dkg_operations,
                netuid=99,
                network="test",
                logger=logger,
            )

    def test_invalid_interval_not_float(self):
        logger = MagicMock(spec=NuminousLogger)
        dkg_operations = MagicMock(spec=DkgDatabaseOperations)

        with pytest.raises(ValueError, match="interval_seconds must be a positive"):
            SyncMinersMetadata(
                interval_seconds=300,
                dkg_operations=dkg_operations,
                netuid=99,
                network="test",
                logger=logger,
            )

    def test_invalid_dkg_operations_type(self):
        logger = MagicMock(spec=NuminousLogger)

        with pytest.raises(TypeError, match="dkg_operations must be"):
            SyncMinersMetadata(
                interval_seconds=300.0,
                dkg_operations="not_db_ops",
                netuid=99,
                network="test",
                logger=logger,
            )

    def test_invalid_netuid(self):
        logger = MagicMock(spec=NuminousLogger)
        dkg_operations = MagicMock(spec=DkgDatabaseOperations)

        with pytest.raises(ValueError, match="netuid must be"):
            SyncMinersMetadata(
                interval_seconds=300.0,
                dkg_operations=dkg_operations,
                netuid=-1,
                network="test",
                logger=logger,
            )

    def test_invalid_network(self):
        logger = MagicMock(spec=NuminousLogger)
        dkg_operations = MagicMock(spec=DkgDatabaseOperations)

        with pytest.raises(ValueError, match="network must be"):
            SyncMinersMetadata(
                interval_seconds=300.0,
                dkg_operations=dkg_operations,
                netuid=99,
                network="",
                logger=logger,
            )

    def test_invalid_logger_type(self):
        dkg_operations = MagicMock(spec=DkgDatabaseOperations)

        with pytest.raises(TypeError, match="logger must be"):
            SyncMinersMetadata(
                interval_seconds=300.0,
                dkg_operations=dkg_operations,
                netuid=99,
                network="test",
                logger="not_logger",
            )


class TestSyncMinersMetadataProperties:
    def test_name_property(self):
        logger = MagicMock(spec=NuminousLogger)
        dkg_operations = MagicMock(spec=DkgDatabaseOperations)

        task = SyncMinersMetadata(
            interval_seconds=300.0,
            dkg_operations=dkg_operations,
            netuid=99,
            network="test",
            logger=logger,
        )

        assert task.name == "sync-miners-metadata"

    def test_interval_seconds_property(self):
        logger = MagicMock(spec=NuminousLogger)
        dkg_operations = MagicMock(spec=DkgDatabaseOperations)

        task = SyncMinersMetadata(
            interval_seconds=300.0,
            dkg_operations=dkg_operations,
            netuid=99,
            network="test",
            logger=logger,
        )

        assert task.interval_seconds == 300.0


class TestSyncMinersMetadataRun:
    def _neuron(self, uid: int, hotkey: str, axon: str | None, block_at_registration: int = 100):
        neuron = MagicMock()
        neuron.uid = uid
        neuron.hotkey = hotkey
        neuron.axon = axon
        neuron.block_at_registration = block_at_registration
        return neuron

    def _patched_subtensor(self, metagraph: MagicMock) -> tuple[MagicMock, AsyncMock]:
        chain_client = AsyncMock()
        chain_client.subnets.metagraph = AsyncMock(return_value=metagraph)

        subtensor = MagicMock()
        subtensor.return_value.__aenter__ = AsyncMock(return_value=chain_client)
        subtensor.return_value.__aexit__ = AsyncMock(return_value=False)

        return subtensor, chain_client

    async def test_run_first_sync(self, db_client: DatabaseClient):
        logger = MagicMock(spec=NuminousLogger)
        dkg_operations = DkgDatabaseOperations(db_client=db_client)

        metagraph = MagicMock()
        metagraph.block = 12345
        metagraph.neurons = [
            self._neuron(0, "hotkey0", "192.168.1.1:8091"),
            self._neuron(1, "hotkey1", "192.168.1.2:8091"),
            self._neuron(2, "hotkey2", "192.168.1.3:8091"),
        ]

        subtensor, chain_client = self._patched_subtensor(metagraph)

        task = SyncMinersMetadata(
            interval_seconds=300.0,
            dkg_operations=dkg_operations,
            netuid=99,
            network="test",
            logger=logger,
        )

        with patch("neurons.validator.tasks.sync_miners_metadata.Subtensor", subtensor):
            await task.run()

        subtensor.assert_called_once_with("test")
        chain_client.subnets.metagraph.assert_awaited_once_with(99)

        miners_count = await dkg_operations.get_miners_count()
        assert miners_count == 3

        stored_ips = dict(
            await db_client.many("SELECT miner_uid, node_ip FROM miners ORDER BY miner_uid")
        )
        assert stored_ips == {"0": "192.168.1.1", "1": "192.168.1.2", "2": "192.168.1.3"}

    def test_a_miner_registered_when_the_chain_was_at_its_registration_block(self):
        moment = datetime(2026, 12, 14, 15, 0, tzinfo=timezone.utc)

        assert registered_at(moment, 12_345, 12_345) == moment
        assert registered_at(moment, 12_345, 12_045) == moment - timedelta(hours=1)
        assert registered_at(moment, 12_345, 12_345 - 7_200) == moment - timedelta(days=1)

    async def test_run_stores_when_each_miner_registered_on_the_chain(
        self, db_client: DatabaseClient
    ):
        dkg_operations = DkgDatabaseOperations(db_client=db_client)
        task = SyncMinersMetadata(
            interval_seconds=300.0,
            dkg_operations=dkg_operations,
            netuid=99,
            network="test",
            logger=MagicMock(spec=NuminousLogger),
        )
        first_seen = datetime(2026, 12, 14, 15, 0, tzinfo=timezone.utc)
        metagraph = MagicMock()
        metagraph.block = 12_345
        metagraph.neurons = [
            self._neuron(0, "hotkey0", None, block_at_registration=12_045),
            self._neuron(1, "hotkey1", None, block_at_registration=12_345 - 7_200),
        ]
        subtensor, _ = self._patched_subtensor(metagraph)
        with patch("neurons.validator.tasks.sync_miners_metadata.Subtensor", subtensor):
            with freeze_time(first_seen):
                await task.run()
            metagraph.block = 12_345 + 300
            with freeze_time(first_seen + timedelta(hours=1)):
                await task.run()

        miners = await dkg_operations.get_current_miners()

        assert {miner.miner_hotkey: miner.registered_date for miner in miners} == {
            "hotkey0": first_seen - timedelta(hours=1),
            "hotkey1": first_seen - timedelta(days=1),
        }

    async def test_run_stores_unserved_axons_with_zero_ip(self, db_client: DatabaseClient):
        logger = MagicMock(spec=NuminousLogger)
        dkg_operations = DkgDatabaseOperations(db_client=db_client)

        metagraph = MagicMock()
        metagraph.block = 12345
        metagraph.neurons = [
            self._neuron(0, "hotkey0", "192.168.1.1:8091"),
            self._neuron(1, "hotkey1", None),
            self._neuron(2, "hotkey2", None),
        ]

        subtensor, chain_client = self._patched_subtensor(metagraph)

        task = SyncMinersMetadata(
            interval_seconds=300.0,
            dkg_operations=dkg_operations,
            netuid=99,
            network="test",
            logger=logger,
        )

        with patch("neurons.validator.tasks.sync_miners_metadata.Subtensor", subtensor):
            await task.run()

        miners_count = await dkg_operations.get_miners_count()
        assert miners_count == 3

        stored_ips = dict(
            await db_client.many("SELECT miner_uid, node_ip FROM miners ORDER BY miner_uid")
        )
        assert stored_ips == {"0": "192.168.1.1", "1": "0.0.0.0", "2": "0.0.0.0"}
