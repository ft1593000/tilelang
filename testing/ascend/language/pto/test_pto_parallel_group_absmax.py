"""Grouped absmax and an explicit UB dependency barrier with a reducer."""
import pytest
import tilelang
from tilelang.ascend import language as T
from tilelang.ascend.language import simd as S
from tilelang.engine.lower import lower


def grouped_absmax(groups=6, stride=32, maximum=True):
    @T.prim_func
    def main(a: T.Tensor((groups, stride), 'float32'), out: T.Tensor((groups,), 'float32')):
        with T.Kernel(1):
            x = T.alloc_shared((groups, stride), 'float32')
            stats = T.alloc_shared((groups,), 'float32')
            T.copy(a, x)
            with T.SimdVF(lanes=64):
                total = T.alloc_reducer((1,), T.float32, op='sum')
                result = T.alloc_local((1,), T.float32)
                T.reducer_init(total)
                for i in T.Parallel(64):
                    T.reducer_update(total[0], T.float32(1))
                T.finalize_reducer(total, result)
                S.mem_bar('VST_VLD')
                if maximum:
                    T.reduce_absmax(x, stats, dim=1)
                else:
                    T.reduce_min(x, stats, dim=1)
                S.mem_bar('VST_VLD')
                for i in T.Parallel(groups):
                    stats[i] = stats[i] + result[0]
            T.copy(stats, out)
    return main


def test_group_absmax_structure():
    source = lower(grouped_absmax(), target='pto').kernel_source
    assert 'group=2' in source
    assert 'pto.mem_bar("VST_VLD")' in source
    assert 'reduce_output * 2' in source
    # Grouping must not cross padding, a row tail, or change min semantics.
    for groups, stride, maximum in [(5, 32, True), (6, 64, True), (6, 32, False)]:
        source = lower(grouped_absmax(groups, stride, maximum), target='pto').kernel_source
        assert 'group=2' not in source


@pytest.mark.pto
def test_group_absmax_npu():
    import torch
    import torch_npu  # noqa: F401

    kernel = tilelang.compile(grouped_absmax(), target='pto')
    x = torch.arange(192, dtype=torch.float32).reshape(6, 32).neg().npu()
    out = torch.empty(6, device='npu')
    kernel(x, out)
    torch.testing.assert_close(out.cpu(), x.cpu().abs().amax(1) + 64, rtol=0, atol=0)


def loop_carried_private():
    @T.prim_func
    def main(a: T.Tensor((128,), 'float32'), out: T.Tensor((64,), 'float32')):
        with T.Kernel(1):
            x = T.alloc_shared((128,), 'float32')
            partial = T.alloc_shared((64,), 'float32')
            T.copy(a, x)
            for block in T.serial(2):
                with T.SimdVF(lanes=64):
                    for i in T.Parallel(64):
                        value = T.alloc_var(T.float32, init=0.0)
                        if block != 0:
                            value = partial[i]
                        partial[i] = value + x[block * 64 + i]
            T.copy(partial, out)
    return main


@pytest.mark.pto
def test_loop_carried_private_npu():
    import torch
    import torch_npu  # noqa: F401

    kernel = tilelang.compile(loop_carried_private(), target='pto')
    x = torch.arange(128, dtype=torch.float32, device='npu')
    out = torch.empty(64, device='npu')
    kernel(x, out)
    torch.testing.assert_close(out.cpu(), x.cpu().reshape(2, 64).sum(0), rtol=0, atol=0)


def grouped_broadcast():
    @T.prim_func
    def main(a: T.Tensor((8,), 'float32'), out: T.Tensor((256,), 'float32')):
        with T.Kernel(1):
            x = T.alloc_shared((8,), 'float32')
            y = T.alloc_shared((256,), 'float32')
            T.copy(a, x)
            with T.SimdVF(lanes=64):
                for i in T.Parallel(256):
                    y[i] = x[i // 32]
            T.copy(y, out)
    return main


def test_grouped_broadcast_structure():
    source = lower(grouped_broadcast(), target='pto').kernel_source
    assert 'group=2' in source
    assert 'pto.vmi.vgather(' not in source


@pytest.mark.pto
def test_grouped_broadcast_npu():
    import torch
    import torch_npu  # noqa: F401

    kernel = tilelang.compile(grouped_broadcast(), target='pto')
    x = torch.tensor([.125, .25, .5, 1., 2., 4., 8., 16.], device='npu')
    out = torch.empty(256, device='npu')
    kernel(x, out)
    torch.testing.assert_close(out.cpu(), x.cpu().repeat_interleave(32), rtol=0, atol=0)


def divide_ftz():
    @T.prim_func
    def main(a: T.Tensor((128,), 'float32'), b: T.Tensor((128,), 'float32'), out: T.Tensor((128,), 'float32')):
        with T.Kernel(1):
            x = T.alloc_shared((128,), 'float32')
            y = T.alloc_shared((128,), 'float32')
            z = T.alloc_shared((128,), 'float32')
            T.copy(a, x)
            T.copy(b, y)
            with T.SimdVF(lanes=64):
                for i in T.Parallel(128):
                    z[i] = T.div_ftz(x[i], y[i])
            T.copy(z, out)
    return main


def test_divide_ftz_structure():
    source = lower(divide_ftz(), target='pto').kernel_source
    assert 'pto.vmi.vdiv(' in source
    assert 'precision=' not in source


@pytest.mark.pto
def test_divide_ftz_npu():
    import torch
    import torch_npu  # noqa: F401

    kernel = tilelang.compile(divide_ftz(), target='pto')
    x = torch.arange(-64, 64, dtype=torch.float32, device='npu')
    y = torch.full_like(x, 2)
    out = torch.empty_like(x)
    kernel(x, y, out)
    torch.testing.assert_close(out.cpu(), x.cpu() / 2, rtol=0, atol=0)
