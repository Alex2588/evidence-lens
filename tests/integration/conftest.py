import pytest
from qdrant_client import QdrantClient
from testcontainers.core.container import DockerContainer
from testcontainers.core.wait_strategies import HttpWaitStrategy

_QDRANT_IMAGE = "qdrant/qdrant:v1.20.1"
_QDRANT_PORT = 6333


@pytest.fixture(scope="session")
def qdrant_url():
    container = (
        DockerContainer(_QDRANT_IMAGE)
        .with_exposed_ports(_QDRANT_PORT)
        .waiting_for(HttpWaitStrategy(_QDRANT_PORT).for_status_code(200))
    )

    with container:
        host = container.get_container_host_ip()
        port = container.get_exposed_port(_QDRANT_PORT)

        yield f"http://{host}:{port}"


@pytest.fixture(scope="session")
def qdrant_client(qdrant_url):
    client = QdrantClient(url=qdrant_url)

    try:
        yield client
    finally:
        client.close()
