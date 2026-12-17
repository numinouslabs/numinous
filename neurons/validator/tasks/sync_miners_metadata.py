from datetime import datetime, timedelta, timezone

from bittensor import Metagraph, Subtensor

from neurons.validator.db.dkg_operations import DkgDatabaseOperations
from neurons.validator.scheduler.task import AbstractTask
from neurons.validator.utils.logger.logger import NuminousLogger

UNSERVED_AXON_IP = "0.0.0.0"
BLOCK_TIME = timedelta(seconds=12)


def registered_at(moment: datetime, block: int, block_at_registration: int) -> datetime:
    # the chain keeps the block a miner registered at, the same for every validator
    return moment - (block - block_at_registration) * BLOCK_TIME


def axon_ip(served_axon: str | None) -> str:
    if not served_axon:
        return UNSERVED_AXON_IP

    return served_axon.rsplit(":", 1)[0].strip("[]")


class SyncMinersMetadata(AbstractTask):
    """Sync miners' metadata from metagraph to database."""

    interval: float
    dkg_operations: DkgDatabaseOperations
    network: str
    netuid: int
    logger: NuminousLogger

    def __init__(
        self,
        interval_seconds: float,
        dkg_operations: DkgDatabaseOperations,
        netuid: int,
        network: str,
        logger: NuminousLogger,
    ):
        if not isinstance(interval_seconds, float) or interval_seconds <= 0:
            raise ValueError("interval_seconds must be a positive float")

        if not isinstance(dkg_operations, DkgDatabaseOperations):
            raise TypeError("dkg_operations must be an instance of DkgDatabaseOperations.")

        if not isinstance(netuid, int) or netuid < 0:
            raise ValueError("netuid must be a non-negative integer.")

        if not isinstance(network, str) or not network:
            raise ValueError("network must be a non-empty string.")

        if not isinstance(logger, NuminousLogger):
            raise TypeError("logger must be an instance of NuminousLogger.")

        self.interval = interval_seconds
        self.dkg_operations = dkg_operations
        self.netuid = netuid
        self.network = network
        self.logger = logger

    @property
    def name(self) -> str:
        return "sync-miners-metadata"

    @property
    def interval_seconds(self) -> float:
        return self.interval

    async def run(self) -> None:
        async with Subtensor(self.network) as chain_client:
            metagraph: Metagraph = await chain_client.subnets.metagraph(self.netuid)

        block = metagraph.block
        moment = datetime.now(timezone.utc)

        miners = []
        for neuron in metagraph.neurons:
            node_ip = axon_ip(neuron.axon)

            miners.append(
                (
                    neuron.uid,
                    neuron.hotkey,
                    node_ip,
                    registered_at(moment, block, neuron.block_at_registration).isoformat(),
                    block,
                    node_ip,
                    block,
                )
            )

        if miners:
            await self.dkg_operations.upsert_miners(miners=miners)

            self.logger.debug(
                "Miners metadata synced",
                extra={"miners_count": len(miners), "block": block},
            )
