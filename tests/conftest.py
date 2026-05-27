import pytest

@pytest.fixture
def mock_gpu():
    return {"index": 0, "name": "AMD Instinct MI250X", "vram_total_mb": 65536}
