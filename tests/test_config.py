import pytest, tempfile, os
from tensorforge.config.settings import ForgeConfig, load_config, save_config

class TestConfig:
    def test_defaults(self):
        c = ForgeConfig()
        assert c.port == 8000

    def test_from_dict(self):
        c = ForgeConfig.from_dict({"server": {"port": 9000}})
        assert c.port == 9000

    def test_save_load(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "c.yaml")
            save_config(ForgeConfig(port=5555), p)
            assert load_config(p).port == 5555
