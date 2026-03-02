import numpy as np

from python.lora_c import CLoRA


def main():
    out_dim, in_dim, rank, alpha = 6, 4, 3, 8.0
    batch = 5
    rng = np.random.default_rng(123)

    x = rng.normal(size=(batch, in_dim)).astype(np.float32)
    A = rng.normal(scale=0.1, size=(rank, in_dim)).astype(np.float32)
    B = rng.normal(scale=0.1, size=(out_dim, rank)).astype(np.float32)

    lora = CLoRA(out_dim=out_dim, in_dim=in_dim, rank=rank, alpha=alpha)
    lora.set_weights(A, B)

    y_c = lora.forward(x)
    scale = alpha / rank
    y_np = scale * ((x @ A.T) @ B.T)

    max_err = np.max(np.abs(y_c - y_np))
    print("max_abs_error:", float(max_err))
    assert np.allclose(y_c, y_np, atol=1e-5), "C output does not match NumPy reference"


if __name__ == "__main__":
    main()
