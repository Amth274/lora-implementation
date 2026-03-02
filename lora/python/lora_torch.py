from __future__ import annotations

import math
from collections import OrderedDict

import torch
import torch.nn as nn

from python.lora_c import CLoRA


class LoRALinear(nn.Module):
    def __init__(
        self,
        base: nn.Linear,
        rank: int = 8,
        alpha: float = 16.0,
        dropout: float = 0.0,
        use_c_in_eval: bool = False,
        c_lib_path: str | None = None,
    ) -> None:
        super().__init__()
        if rank <= 0:
            raise ValueError("rank must be > 0")

        self.in_features = base.in_features
        self.out_features = base.out_features
        self.rank = rank
        self.alpha = alpha
        self.scale = alpha / rank
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

        self.base = base
        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)

        # Keep PEFT-style naming for easier adapter state portability.
        self.lora_A = nn.Linear(self.in_features, rank, bias=False)
        self.lora_B = nn.Linear(rank, self.out_features, bias=False)
        nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B.weight)

        self.use_c_in_eval = use_c_in_eval
        self._c_lora = None
        if use_c_in_eval:
            self._c_lora = CLoRA(
                out_dim=self.out_features,
                in_dim=self.in_features,
                rank=rank,
                alpha=alpha,
                lib_path=c_lib_path,
            )

    def _lora_delta_torch(self, x: torch.Tensor) -> torch.Tensor:
        return self.lora_B(self.lora_A(self.dropout(x))) * self.scale

    def _lora_delta_c_eval(self, x: torch.Tensor) -> torch.Tensor:
        if self._c_lora is None:
            return self._lora_delta_torch(x)
        x_np = x.detach().cpu().float().contiguous().numpy()
        A_np = self.lora_A.weight.detach().cpu().float().contiguous().numpy()
        B_np = self.lora_B.weight.detach().cpu().float().contiguous().numpy()
        self._c_lora.set_weights(A_np, B_np)
        out_np = self._c_lora.forward(x_np)
        return torch.from_numpy(out_np).to(device=x.device, dtype=x.dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base(x)
        if self.training:
            return base_out + self._lora_delta_torch(x)

        flat = x.view(-1, x.shape[-1])
        if self.use_c_in_eval:
            delta = self._lora_delta_c_eval(flat).view(*x.shape[:-1], self.out_features)
        else:
            delta = self._lora_delta_torch(x)
        return base_out + delta


def inject_lora(
    model: nn.Module,
    rank: int = 8,
    alpha: float = 16.0,
    dropout: float = 0.0,
    target_modules: tuple[str, ...] = ("query", "value"),
    use_c_in_eval: bool = False,
    c_lib_path: str | None = None,
) -> int:
    replaced = 0
    for module_name, module in list(model.named_modules()):
        for child_name, child in list(module.named_children()):
            if not isinstance(child, nn.Linear):
                continue
            if not any(token in child_name.lower() for token in target_modules):
                continue

            wrapped = LoRALinear(
                child,
                rank=rank,
                alpha=alpha,
                dropout=dropout,
                use_c_in_eval=use_c_in_eval,
                c_lib_path=c_lib_path,
            )
            setattr(module, child_name, wrapped)
            replaced += 1

    for p in model.parameters():
        p.requires_grad = False
    for m in model.modules():
        if isinstance(m, LoRALinear):
            m.lora_A.weight.requires_grad = True
            m.lora_B.weight.requires_grad = True
    return replaced


def extract_lora_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    out: dict[str, torch.Tensor] = OrderedDict()
    for name, module in model.named_modules():
        if not isinstance(module, LoRALinear):
            continue
        out[f"{name}.lora_A.weight"] = module.lora_A.weight.detach().clone()
        out[f"{name}.lora_B.weight"] = module.lora_B.weight.detach().clone()
    return out


def load_lora_state_dict(model: nn.Module, state_dict: dict[str, torch.Tensor], strict: bool = False) -> list[str]:
    missing = []
    for name, module in model.named_modules():
        if not isinstance(module, LoRALinear):
            continue
        k_a = f"{name}.lora_A.weight"
        k_b = f"{name}.lora_B.weight"
        if k_a not in state_dict:
            missing.append(k_a)
        if k_b not in state_dict:
            missing.append(k_b)
        if k_a in state_dict:
            module.lora_A.weight.data.copy_(state_dict[k_a].to(module.lora_A.weight.device))
        if k_b in state_dict:
            module.lora_B.weight.data.copy_(state_dict[k_b].to(module.lora_B.weight.device))
    if strict and missing:
        raise KeyError(f"Missing LoRA keys: {missing}")
    return missing
