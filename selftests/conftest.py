import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))      # import llmbench without installing it
sys.path.insert(0, str(Path(__file__).resolve().parent))


@pytest.fixture(autouse=True)
def _isolate_from_real_env(monkeypatch, tmp_path_factory):
    """Never read the developer's real .env during tests.

    config.env_path() falls back to <repo>/.env, which on a working machine holds real settings (BUDGET_PROFILE,
    EVAL_* switches, tokens). load_dotenv() then fills os.environ with them and the mocked runs change shape (models
    skipped by MIN_CTX, extra datasets). Every test starts with an empty settings file instead; a test that needs its
    own file still sets config.ENV_FILE itself, which overrides this."""
    import llmbench.config as config
    empty = tmp_path_factory.getbasetemp() / "selftests-empty.env"
    if not empty.exists():
        empty.write_text("# empty settings file for the selftests (see conftest.py)\n", encoding="utf-8")
    monkeypatch.setattr(config, "ENV_FILE", empty)


@pytest.fixture(autouse=True)
def _no_real_gpu_or_rapl(monkeypatch, tmp_path_factory):
    """Mocked runs must not sample the machine's real GPU or CPU power.

    On a PC with an NVIDIA card, NVML reads real watts during the mocked runs (e.g. 26 W in one run, 27 W in the
    next), and the energy-based scores then differ between two runs that a test expects to be identical. Runs started
    through cli / batchprobe get the "no GPU" monitor, and RAPL points at a path that does not exist. The monitor code
    in telemetry.gpu stays real, so its own tests (with a fake pynvml) still test it."""
    from llmbench import batchprobe, cli
    from llmbench.telemetry import gpu
    no_gpu = lambda cfg, verbose=False: gpu.NoGpuMonitor(cfg)          # noqa: E731
    for mod in (cli, batchprobe):                       # the callers that start runs; telemetry.gpu itself stays real
        monkeypatch.setattr(mod, "open_gpu_monitor", no_gpu)
    monkeypatch.setenv("RAPL_PATH", str(tmp_path_factory.getbasetemp() / "no-rapl"))


@pytest.fixture
def sandbox_network_opt_in(monkeypatch):
    """EVAL_CODE_SANDBOX_ALLOW_NETWORK=true for ONE test that runs the selftests' own fixed programs (never model output)
    through the subprocess sandbox, so that test also runs where `unshare -rn` is blocked (AppArmor). Not autouse:
    only tests that ask for it get it, and monkeypatch removes it when the test ends, so it never reaches --demo, a
    real run or another test. Returns a helper for tests whose `cfg` fixture clears EVAL_* before load_config();
    `.env` holds the setting for run_cli(**...), which clears EVAL_* too."""
    monkeypatch.setenv("EVAL_CODE_SANDBOX_ALLOW_NETWORK", "true")

    def apply(cfg):
        cfg.eval_code_sandbox_allow_network = True
        return cfg
    apply.env = {"EVAL_CODE_SANDBOX_ALLOW_NETWORK": "true"}
    return apply
