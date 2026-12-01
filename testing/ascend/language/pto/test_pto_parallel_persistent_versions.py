"""Persistent buffer-version addresses and dynamic ABI shapes in PTO Parallel."""
import tilelang
from tilelang.ascend import language as T
from tilelang.engine.lower import lower


def persistent_kernel():
    n = T.dynamic('n')

    @T.prim_func
    def main(a: T.Tensor((n, 128), 'float32'), b: T.Tensor((n, 128), 'float32')):
        with T.Kernel(4) as core:
            x = T.alloc_shared((128,), 'float32')
            y = T.alloc_shared((128,), 'float32')
            T.annotate_buffer_versions({x: 3, y: 3})
            for token in T.Persistent([n], 4, core, num_stages=3):
                T.copy(a[token, :], x)
                with T.SimdVF(lanes=64):
                    for i in T.Parallel(128):
                        y[i] = x[i] * T.float32(2.0)
                T.copy(y, b[token, :])

    return main


def test_dynamic_persistent_versions_lower():
    result = lower(persistent_kernel(), target='pto')
    assert 'pto.vmi.vload' in result.kernel_source
    assert 'address_snapshot' in result.kernel_source


def test_dynamic_persistent_versions_run():
    import torch
    import torch_npu  # noqa: F401

    kernel = tilelang.compile(persistent_kernel(), target='pto')
    for n in [1, 5, 17]:
        a = torch.arange(n * 128, dtype=torch.float32).reshape(n, 128).npu()
        b = torch.empty_like(a)
        kernel(a, b)
        torch.testing.assert_close(b.cpu(), a.cpu() * 2, rtol=0, atol=0)


def uniform_float_kernel():
    @T.prim_func
    def main(a: T.Tensor((128,), 'float32'), stats: T.Tensor((32,), 'float32'),
             out: T.Tensor((128,), 'float32')):
        with T.Kernel(1):
            x = T.alloc_shared((128,), 'float32')
            s = T.alloc_shared((32,), 'float32')
            y = T.alloc_shared((128,), 'float32')
            T.copy(a, x)
            T.copy(stats, s)
            with T.SimdVF(lanes=64):
                for i in T.Parallel(128):
                    scale = s[0] * s[1]
                    magnitude = T.sqrt(T.abs(s[2]))
                    active = scale >= s[3]
                    y[i] = T.Select(active, x[i] * (scale / magnitude), T.float32(0.0))
            T.copy(y, out)

    return main


def test_uniform_float_data_run():
    import torch
    import torch_npu  # noqa: F401

    kernel = tilelang.compile(uniform_float_kernel(), target='pto')
    a = torch.arange(128, dtype=torch.float32).npu()
    out = torch.empty_like(a)
    for threshold in [5., 7.]:
        stats = torch.zeros(32)
        stats[:4] = torch.tensor([2., 3., -4., threshold])
        kernel(a, stats.npu(), out)
        expected = a.cpu() * 3 if threshold == 5 else torch.zeros(128)
        torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)


def fma_kernel(dtype='float32'):
    @T.prim_func
    def main(a: T.Tensor((128,), dtype), b: T.Tensor((128,), dtype),
             c: T.Tensor((128,), dtype), out: T.Tensor((128,), dtype)):
        with T.Kernel(1):
            x = T.alloc_shared((128,), dtype)
            y = T.alloc_shared((128,), dtype)
            z = T.alloc_shared((128,), dtype)
            T.copy(a, x)
            T.copy(b, y)
            T.copy(c, z)
            with T.SimdVF(lanes=64):
                for i in T.Parallel(128):
                    z[i] = T.call_intrin(dtype, 'tirx.fma', x[i], y[i], z[i])
            T.copy(z, out)

    return main


def test_fma_contract_and_run():
    import pytest
    import torch
    import torch_npu  # noqa: F401

    with pytest.raises(Exception, match='three float32 operands'):
        lower(fma_kernel('float16'), target='pto')
    source = lower(fma_kernel(), target='pto').kernel_source
    assert 'pto.vmi.vmula(' in source
    kernel = tilelang.compile(fma_kernel(), target='pto')
    # Separately-rounded mul+add returns zero; fused arithmetic is -2**-46.
    a = torch.full((128,), 1 + 2**-23, device='npu')
    b = torch.full((128,), 1 - 2**-23, device='npu')
    c = torch.full((128,), -1., device='npu')
    out = torch.empty_like(a)
    kernel(a, b, c, out)
    torch.testing.assert_close(out.cpu(), torch.full((128,), -2**-46), rtol=0, atol=0)
