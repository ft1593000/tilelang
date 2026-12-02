"""One-lane reducer consumers keep VMI predicates and nonzero UB stores."""
import tilelang
from tilelang.ascend import language as T
from tilelang.engine.lower import lower


def point_gate():
    @T.prim_func
    def main(a: T.Tensor((64,), 'float32'), out: T.Tensor((8,), 'float32')):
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
                    raw = result[0]
                    root = T.sqrt(T.abs(raw))
                    signed = T.Select(raw >= T.float32(0), root, T.float32(0) - root)
                    stats[3 + i] = T.float32(1) / (T.exp(T.float32(0) - signed) + T.float32(1))
            T.copy(stats, out)

    return main


def test_point_gate_structure():
    source = lower(point_gate(), target='pto').kernel_source
    assert 'pto.vmi.vcmp(' in source
    assert 'pto.vmi.vsel(' in source
    assert 'pto.vmi.vscatter(' not in source
    # All arithmetic after the reduction remains one lane.
    consumer = source.split('pto.vmi.vcadd(', 1)[1]
    assert 'size=64' not in '\n'.join(
        line for line in consumer.splitlines() if 'create_mask' not in line)


def test_point_gate_npu():
    import torch
    import torch_npu  # noqa: F401

    kernel = tilelang.compile(point_gate(), target='pto')
    for value in [0., -1e-8, 1e-8, -0.25, 0.25]:
        a = torch.full((64,), value, device='npu')
        out = torch.full((8,), -12345., device='npu')
        kernel(a, out)
        actual = out.cpu()
        dot = a.cpu().sum()
        root = dot.abs().sqrt()
        expected = torch.sigmoid(torch.where(dot >= 0, root, -root))
        torch.testing.assert_close(actual[3], expected, rtol=1e-6, atol=1e-7)
        assert torch.all(actual[torch.arange(8) != 3] == -12345.)
