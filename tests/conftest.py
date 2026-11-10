import pytest

from harness import gpu


@pytest.fixture(autouse=True)
def private_gpu_lock(request, tmp_path, monkeypatch):
    """Tests without a GPU use their own lock file, so they run even while a benchmark or the demo holds the GPU.
    gpu-marked tests load real models and keep the real work/gpu.lock: they wait their turn like everything else."""
    if request.node.get_closest_marker("gpu") is None:
        monkeypatch.setattr(gpu, "LOCK_PATH", tmp_path / "gpu.lock")
    elif (holder := gpu.lock_holder()) is not None:
        pytest.skip(f"GPU in use by {holder.get('purpose')}")
