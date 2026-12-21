from types import ModuleType

import pytest

torch = pytest.importorskip("torch")
F = torch.nn.functional

if not torch.cuda.is_available():
    pytest.skip("no CUDA device", allow_module_level=True)


@pytest.fixture(scope="module")
def rv() -> ModuleType:
    return pytest.importorskip("roboverse", reason="extension not built: pip install -e .")


FP32_EPS = torch.finfo(torch.float32).eps


def randn(*shape: int, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    return torch.randn(*shape, device="cuda", dtype=dtype)


def uniform(n: int, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    return (torch.rand(n, n, device="cuda") * 2 - 1).to(dtype)


@pytest.mark.parametrize("n", [1, 7, 65, 1000])
def test_gemm_variants(rv: ModuleType, n: int) -> None:
    a, b = uniform(n), uniform(n)
    expected = a.double() @ b.double()
    for variant in rv.gemm_variants:
        actual = rv.gemm(a, b, variant).double()
        torch.testing.assert_close(actual, expected, rtol=0, atol=2 * n * FP32_EPS, msg=variant)


@pytest.mark.parametrize("n", [16, 65, 1001])
def test_gemm_fp16(rv: ModuleType, n: int) -> None:
    a, b = uniform(n, torch.float16), uniform(n, torch.float16)
    expected = a.double() @ b.double()
    torch.testing.assert_close(rv.gemm_fp16(a, b).double(), expected, rtol=0, atol=2 * n * FP32_EPS)


@pytest.mark.parametrize("online", [False, True])
@pytest.mark.parametrize("cols", [255, 1000, 32768])
def test_softmax(rv: ModuleType, online: bool, cols: int) -> None:
    x = randn(64, cols) * 8
    torch.testing.assert_close(
        rv.softmax(x, online), torch.softmax(x, dim=-1), rtol=1e-5, atol=1e-6
    )


@pytest.mark.parametrize("cols", [257, 4096])
def test_rmsnorm(rv: ModuleType, cols: int) -> None:
    x, update, weight = randn(32, cols), randn(32, cols), randn(cols)
    expected = F.rms_norm(x, (cols,), weight, eps=1e-6)
    torch.testing.assert_close(rv.rmsnorm(x, weight), expected, rtol=1e-5, atol=1e-5)

    y, total = rv.rmsnorm_residual(x, update, weight)
    torch.testing.assert_close(total, x + update)
    torch.testing.assert_close(y, F.rms_norm(x + update, (cols,), weight, eps=1e-6))


@pytest.mark.parametrize("group_size", [32, 64, 128])
def test_gemv_int4(rv: ModuleType, group_size: int) -> None:
    rows, cols = 300, 1024
    packed, scales = rv.quantize_int4(randn(rows, cols), group_size)
    x = randn(cols)
    expected = rv.dequantize_int4(packed, scales).double() @ x.double()
    actual = rv.gemv_int4(packed, scales, x, group_size)
    torch.testing.assert_close(actual.double(), expected, rtol=0, atol=1e-3)


def test_quantize_round_trip(rv: ModuleType) -> None:
    w = randn(16, 256)
    packed, scales = rv.quantize_int4(w, 64)
    error = (rv.dequantize_int4(packed, scales) - w).abs()
    assert (error <= scales.float().repeat_interleave(64, dim=1) / 2 + 1e-6).all()


@pytest.mark.parametrize("seq", [1, 65, 257, 1024])
def test_attention_matches_sdpa(rv: ModuleType, seq: int) -> None:
    q, k, v = (randn(4, seq, 64) for _ in range(3))
    expected = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    torch.testing.assert_close(rv.attention_causal(q, k, v), expected, rtol=1e-4, atol=1e-5)


def test_rejects_wrong_dtype(rv: ModuleType) -> None:
    with pytest.raises(RuntimeError, match="must be Float"):
        rv.softmax(randn(4, 4, dtype=torch.float16))
