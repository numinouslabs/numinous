import tempfile
from unittest.mock import MagicMock

import freezegun
import pytest

from neurons.validator.db.client import DatabaseClient
from neurons.validator.utils.logger.logger import NuminousLogger

# freezing the clock scans every loaded module, and these are slow
freezegun.configure(extend_ignore_list=["bittensor.evm", "eth_", "hexbytes", "jsonschema", "rlp"])


@pytest.fixture(scope="function")
async def mocked_if_logger():
    logger = MagicMock(spec=NuminousLogger)

    return logger


@pytest.fixture(scope="function")
async def db_client(mocked_if_logger: NuminousLogger):
    temp_db = tempfile.NamedTemporaryFile(delete=False)
    db_path = temp_db.name
    temp_db.close()

    db_client = DatabaseClient(db_path=db_path, logger=mocked_if_logger)

    await db_client.migrate()

    yield db_client
