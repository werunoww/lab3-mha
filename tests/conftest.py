import os
import pytest
import torch

# Выбор интерпретатора должен произойти до первого импорта Triton.
if not torch.cuda.is_available():
    os.environ.setdefault("TRITON_INTERPRET", "1")
INTERPRET = os.environ.get("TRITON_INTERPRET") == "1"
DEVICE = "cpu" if INTERPRET else "cuda"
if DEVICE == "cuda":
    torch.backends.cuda.matmul.allow_tf32 = False


@pytest.fixture(scope="session")
def device():
    return DEVICE


@pytest.fixture(scope="session")
def tolerance():
    return dict(rtol=1e-2, atol=1e-3)


@pytest.fixture(autouse=True)
def reproducible():
    torch.manual_seed(42)
    with torch.no_grad():
        yield


def pytest_report_header(config):
    import triton
    mode = "Triton interpreter / CPU" if INTERPRET else torch.cuda.get_device_name(0)
    return f"torch={torch.__version__}, triton={triton.__version__}, backend={mode}"
