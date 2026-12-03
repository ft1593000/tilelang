"""SwiGLU uint certificate reducers; also a standalone PTOAS repro producer."""

import argparse
from pathlib import Path
import tilelang
from tilelang.ascend import language as T
from tilelang.engine.lower import lower


def certificate_kernel(lanes=256):
    @T.prim_func
    def main(
        a: T.Tensor((lanes,), T.bfloat16),
        b: T.Tensor((lanes,), T.bfloat16),
        out: T.Tensor((lanes,), T.float32),
        stats: T.Tensor((2,), T.uint32),
        weight: T.float32,
    ):
        with T.Kernel(1):
            x = T.alloc_shared((lanes,), T.bfloat16)
            y = T.alloc_shared((lanes,), T.bfloat16)
            z = T.alloc_shared((lanes,), T.float32)
            s = T.alloc_shared((2,), T.uint32)
            T.copy(a, x)
            T.copy(b, y)
            with T.SimdVF(lanes=lanes):
                lo = T.alloc_reducer((1,), T.uint32, op="min")
                hi = T.alloc_reducer((1,), T.uint32, op="max")
                lo_result = T.alloc_local((1,), T.uint32)
                hi_result = T.alloc_local((1,), T.uint32)
                T.reducer_init(lo)
                T.reducer_init(hi)
                for i in T.Parallel(lanes):
                    left = T.float32(x[i])
                    right = T.float32(y[i])
                    denominator = T.exp(T.float32(0) - left) + T.float32(1)
                    value = T.div_ftz(left, denominator) * right * weight
                    z[i] = value
                    metric = T.reinterpret(value, T.uint32) & T.uint32(0x7FFFF)
                    T.reducer_update(lo[0], metric)
                    T.reducer_update(hi[0], metric)
                T.finalize_reducer(lo, lo_result)
                T.finalize_reducer(hi, hi_result)
                for i in T.Parallel(1):
                    s[0] = lo_result[0]
                    s[1] = hi_result[0]
            T.copy(z, out)
            T.copy(s, stats)

    return main


def test_certificate_structure():
    for lanes in (64, 128, 256):
        source = lower(certificate_kernel(lanes), target="pto").kernel_source
        assert "pto.vmi.vmin(" in source
        assert "pto.vmi.vmax(" in source


def test_certificate_npu():
    import torch
    import torch_npu

    for lanes in (64, 128, 256):
        kernel = tilelang.compile(certificate_kernel(lanes), target="pto")
        x = torch.randn(lanes, device="npu").to(torch.bfloat16)
        y = torch.randn(lanes, device="npu").to(torch.bfloat16)
        out = torch.empty(lanes, device="npu")
        stats = torch.empty(2, device="npu", dtype=torch.uint32)
        kernel(x, y, out, stats, 1.25)
        actual = out.cpu()
        torch.testing.assert_close(actual, torch.nn.functional.silu(x.cpu().float()) * y.cpu().float() * 1.25, rtol=2e-6, atol=1e-6)
        metric = actual.view(torch.int32).to(torch.int64) & 0x7FFFF
        assert stats.cpu().to(torch.int64).tolist() == [metric.min().item(), metric.max().item()]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.write_text(lower(certificate_kernel(), target="pto").kernel_source)


def test_group_absmax_widths():
    for lanes in (64, 128, 256):
        # Build independently to preserve the requested region width.
        @T.prim_func
        def main(a: T.Tensor((8, 32), T.float32), out: T.Tensor((8,), T.float32)):
            with T.Kernel(1):
                x = T.alloc_shared((8, 32), T.float32)
                s = T.alloc_shared((8,), T.float32)
                T.copy(a, x)
                with T.SimdVF(lanes=lanes):
                    T.reduce_absmax(x, s, dim=1)
                T.copy(s, out)

        source = lower(main, target="pto").kernel_source
        assert f"group={lanes // 32}" in source
        import torch
        import torch_npu

        kernel = tilelang.compile(main, target="pto")
        a = torch.randn(8, 32, device="npu")
        out = torch.empty(8, device="npu")
        kernel(a, out)
        torch.testing.assert_close(out.cpu(), a.cpu().abs().amax(1), rtol=0, atol=0)


def test_grouped_absmax_preserves_strided_destination():
    import tvm

    @T.prim_func
    def main(a: T.Tensor((8, 32), T.float32), out: T.Tensor((16,), T.float32)):
        with T.Kernel(1):
            x = T.alloc_shared((8, 32), T.float32)
            owner = T.alloc_shared((16,), T.float32)
            s = tvm.tirx.decl_buffer((8,), "float32", data=owner.data, strides=(2,), scope="shared.dyn")
            T.copy(a, x)
            T.copy(out, owner)
            with T.SimdVF(lanes=128):
                T.reduce_absmax(x, s, dim=1)
            T.copy(owner, out)

    source = lower(main, target="pto").kernel_source
    assert "group=4" not in source
    import torch
    import torch_npu

    kernel = tilelang.compile(main, target="pto")
    a = torch.randn(8, 32, device="npu")
    out = torch.full((16,), -321.0, device="npu")
    kernel(a, out)
    expected = torch.full((16,), -321.0)
    expected[::2] = a.cpu().abs().amax(1)
    torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)


def test_exp_difference_and_scalar_math_npu():
    import torch
    import torch_npu

    @T.prim_func
    def main(a: T.Tensor((128,), T.float32), b: T.Tensor((128,), T.float32), out: T.Tensor((128,), T.float32)):
        with T.Kernel(1):
            x = T.alloc_shared((128,), T.float32)
            y = T.alloc_shared((128,), T.float32)
            z = T.alloc_shared((128,), T.float32)
            T.copy(a, x)
            T.copy(b, y)
            with T.SimdVF(lanes=128):
                for i in T.Parallel(128):
                    z[i] = (T.exp(x[i] - y[i]) + T.float32(1)) * T.float32(2)
            T.copy(z, out)

    source = lower(main, target="pto").kernel_source
    assert "pto.vmi.vexpdif(" in source
    assert "pto.vmi.vadds(" in source
    assert "pto.vmi.vmuls(" in source
    kernel = tilelang.compile(main, target="pto")
    x, y = torch.randn(128, device="npu"), torch.randn(128, device="npu")
    out = torch.empty_like(x)
    kernel(x, y, out)
    torch.testing.assert_close(out.cpu(), ((x.cpu() - y.cpu()).exp() + 1) * 2, rtol=2e-6, atol=1e-6)
