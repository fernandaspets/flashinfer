"""CPU unit tests for PCIe DCP multi-rep benchmarking and tiny-payload ordering."""

from types import SimpleNamespace

from b12x.comm.pcie import _benchmark as pcie_bench
from b12x.comm.pcie._collective_tuning import TUNING as COMM_TUNING


def test_dcp_repetitions_scales_with_payload_bytes():
    def q(shape, dtype="torch.bfloat16", surface="DcpAllToAll.all_gather_heads"):
        return SimpleNamespace(surface=surface, call={"shape": shape, "dtype": dtype})

    assert pcie_bench._dcp_repetitions(q((1, 8, 128))) == 16  # 2 KiB
    assert pcie_bench._dcp_repetitions(q((8, 8, 128))) == 16  # 16 KiB
    assert pcie_bench._dcp_repetitions(q((16, 8, 128))) == 8  # 32 KiB
    assert pcie_bench._dcp_repetitions(q((128, 8, 128))) == 4  # 256 KiB
    assert pcie_bench._dcp_repetitions(q((1024, 8, 128))) == 2  # 2 MiB
    assert pcie_bench._dcp_repetitions(q((4096, 8, 128))) == 1  # 8 MiB
    assert pcie_bench._dcp_repetitions(q((1, 8, 128), surface="Other.op")) == 1


def test_comm_pcie_tuning_contract_version_bumped():
    assert COMM_TUNING.candidate_contract_version == 15
