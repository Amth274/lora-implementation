import ctypes
import os
from ctypes import POINTER, Structure, c_float, c_int, c_uint

import numpy as np


class _LoRAAdapter(Structure):
    _fields_ = [
        ("in_dim", c_int),
        ("out_dim", c_int),
        ("rank", c_int),
        ("alpha", c_float),
        ("scale", c_float),
        ("A", POINTER(c_float)),
        ("B", POINTER(c_float)),
    ]


class CLoRA:
    def __init__(self, out_dim: int, in_dim: int, rank: int, alpha: float, lib_path: str | None = None):
        if lib_path is None:
            root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            lib_path = os.path.join(root, "build", "liblora.so")
        self.lib = ctypes.CDLL(lib_path)

        self.lib.lora_create.argtypes = [c_int, c_int, c_int, c_float]
        self.lib.lora_create.restype = POINTER(_LoRAAdapter)
        self.lib.lora_free.argtypes = [POINTER(_LoRAAdapter)]
        self.lib.lora_free.restype = None
        self.lib.lora_init_random.argtypes = [POINTER(_LoRAAdapter), c_uint, c_float]
        self.lib.lora_init_random.restype = c_int
        self.lib.lora_forward.argtypes = [POINTER(_LoRAAdapter), POINTER(c_float), c_int, POINTER(c_float)]
        self.lib.lora_forward.restype = None

        self.adapter = self.lib.lora_create(out_dim, in_dim, rank, float(alpha))
        if not self.adapter:
            raise RuntimeError("Failed to create C LoRA adapter.")

        self.out_dim = out_dim
        self.in_dim = in_dim
        self.rank = rank

    def init_random(self, seed: int = 42, stddev: float = 0.01) -> None:
        rc = self.lib.lora_init_random(self.adapter, seed, stddev)
        if rc != 0:
            raise RuntimeError("lora_init_random failed.")

    def set_weights(self, A: np.ndarray, B: np.ndarray) -> None:
        A = np.asarray(A, dtype=np.float32)
        B = np.asarray(B, dtype=np.float32)
        if A.shape != (self.rank, self.in_dim):
            raise ValueError(f"A must have shape ({self.rank}, {self.in_dim}), got {A.shape}")
        if B.shape != (self.out_dim, self.rank):
            raise ValueError(f"B must have shape ({self.out_dim}, {self.rank}), got {B.shape}")

        a_ptr = self.adapter.contents.A
        b_ptr = self.adapter.contents.B
        a_flat = A.ravel()
        b_flat = B.ravel()
        ctypes.memmove(a_ptr, a_flat.ctypes.data, a_flat.nbytes)
        ctypes.memmove(b_ptr, b_flat.ctypes.data, b_flat.nbytes)

    def get_weights(self) -> tuple[np.ndarray, np.ndarray]:
        a_size = self.rank * self.in_dim
        b_size = self.out_dim * self.rank
        a_view = np.ctypeslib.as_array(self.adapter.contents.A, shape=(a_size,))
        b_view = np.ctypeslib.as_array(self.adapter.contents.B, shape=(b_size,))
        A = np.array(a_view, copy=True).reshape(self.rank, self.in_dim)
        B = np.array(b_view, copy=True).reshape(self.out_dim, self.rank)
        return A, B

    def forward(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float32)
        if x.ndim != 2 or x.shape[1] != self.in_dim:
            raise ValueError(f"x must be [batch, {self.in_dim}], got {x.shape}")

        batch = x.shape[0]
        out = np.zeros((batch, self.out_dim), dtype=np.float32)
        self.lib.lora_forward(
            self.adapter,
            x.ctypes.data_as(POINTER(c_float)),
            batch,
            out.ctypes.data_as(POINTER(c_float)),
        )
        return out

    def close(self) -> None:
        if getattr(self, "adapter", None):
            self.lib.lora_free(self.adapter)
            self.adapter = None

    def __del__(self) -> None:
        self.close()
