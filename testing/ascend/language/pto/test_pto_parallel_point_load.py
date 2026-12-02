"""A single Parallel iteration can normalize and update a point in UB."""
import pytest
import tilelang
import tilelang.ascend.language as T
from tilelang.engine.lower import lower


def point_update():
    @T.prim_func
    def main(a: T.Tensor((64,), 'float32'), out: T.Tensor((8,), 'float32'), index: T.int32):
        with T.Kernel(1):
            x = T.alloc_shared((64,), 'float32')
            stats = T.alloc_shared((8,), 'float32')
            T.copy(a, x)
            T.copy(out, stats)
            with T.SimdVF(lanes=64):
                total = T.alloc_reducer((1,), T.float32, op='sum')
                result = T.alloc_local((1,), T.float32)
                T.reducer_init(total)
                for i in T.Parallel(64):
                    T.reducer_update(total[0], x[i])
                T.finalize_reducer(total, result)
                for i in T.Parallel(1):
                    value = stats[index + i]
                    stats[index + i] = value / (result[0] + T.float32(1))
            T.copy(stats, out)

    return main


def test_point_load_structure():
    source = lower(point_update(), target='pto').kernel_source.split('pto.vmi.vcadd(', 1)[1]
    assert 'pto.vmi.vload(' in source and 'size=1)' in source
    assert 'pto.vmi.vstore(' in source
    assert 'pto.vmi.vscatter(' not in source
    assert 'size=64)' not in '\n'.join(line for line in source.splitlines() if 'create_mask' not in line)


@pytest.mark.pto
def test_point_load_npu():
    import torch
    import torch_npu  # noqa: F401

    kernel = tilelang.compile(point_update(), target='pto')
    for index in (0, 3, 7):
        a = torch.ones(64, device='npu')
        seed = torch.arange(1, 9, dtype=torch.float32)
        out = seed.npu()
        kernel(a, out, index)
        seed[index] /= 65
        torch.testing.assert_close(out.cpu(), seed, rtol=0, atol=0)
