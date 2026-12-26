import subprocess

from localbench.gpu import NVIDIA_SMI_QUERY, GpuSample, parse_nvidia_smi, query_gpus


def test_query_constant():
    assert NVIDIA_SMI_QUERY == "name,memory.used,memory.total,utilization.gpu,temperature.gpu"


def test_parse():
    text = "NVIDIA GeForce RTX 4070 SUPER, 11352, 12282, 7, 38.29\n\nbroken line\nGPU2, 1, 2, x, 4\n"
    assert parse_nvidia_smi(text) == [GpuSample("NVIDIA GeForce RTX 4070 SUPER", 11352, 12282, 7, 38)]
    assert parse_nvidia_smi("") == []


def test_query_uses_runner():
    calls = []

    class P:
        returncode = 0
        stdout = "G, 100, 200, 50, 60\n"

    def fake(cmd, **kw):
        calls.append((cmd, kw))
        return P()

    assert query_gpus(runner=fake) == [GpuSample("G", 100, 200, 50, 60)]
    cmd, kw = calls[0]
    assert cmd == ["nvidia-smi", f"--query-gpu={NVIDIA_SMI_QUERY}", "--format=csv,noheader,nounits"]
    assert kw.get("capture_output") is True
    assert kw.get("text") is True
    assert kw.get("timeout") == 10


def test_query_failures():
    def missing(cmd, **kw):
        raise FileNotFoundError("nvidia-smi")

    class Bad:
        returncode = 9
        stdout = "G, 1, 2, 3, 4\n"

    def slow(cmd, **kw):
        raise subprocess.TimeoutExpired(cmd, 10)

    assert query_gpus(runner=missing) == []
    assert query_gpus(runner=lambda cmd, **kw: Bad()) == []
    assert query_gpus(runner=slow) == []
