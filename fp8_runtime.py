"""fp8_runtime.py — scaled FP8 квантование + FP8Linear. Никаких глобальных патчей."""
from __future__ import annotations
import torch
from torch import nn
from torch.nn import functional as F

FP8 = torch.float8_e4m3fn
FP8_MAX = torch.finfo(FP8).max  # 448.0
SENSITIVE = ("norm", "bias", "embed", "time", "modulation", "adaln",
             "guidance", "pos_embed", "rope", "scale")

def quantize_weight(w: torch.Tensor, granularity: str = "row"):
    """[N,K] -> (fp8 [N,K], scale [1,N] для row | scalar для tensor)."""
    wf = w.float()
    if granularity == "row":
        amax = wf.abs().amax(dim=1, keepdim=True)          # [N,1] — на каждый выходной канал
        scale = (amax / FP8_MAX).clamp(min=1e-12)
        q = (wf / scale).clamp(-FP8_MAX, FP8_MAX).to(FP8)
        return q.contiguous(), scale.t().contiguous()      # [1,N] fp32
    scale = (wf.abs().amax() / FP8_MAX).clamp(min=1e-12)
    q = (wf / scale).clamp(-FP8_MAX, FP8_MAX).to(FP8)
    return q.contiguous(), scale.reshape(())

class FP8Linear(nn.Module):
    """FP8 Linear с weight_scale + input_scale.
    
    Переопределяет _apply чтобы буферы FP8 не умирали при .to(dtype).
    
    Правила:
    - weight: меняет device, НЕ меняет dtype (остается fp8)
    - weight_scale, input_scale: меняет device, НЕ меняет dtype (остается fp32)
    - bias: меняет device И dtype (следует за активациями)
    """
    
    def __init__(self, q, weight_scale, input_scale=None, bias=None, granularity="tensor"):
        super().__init__()
        self.granularity = granularity
        self.register_buffer("weight", q)                    # [N,K] fp8
        self.register_buffer("weight_scale", weight_scale)   # scalar fp32
        self.register_buffer("input_scale", input_scale)     # scalar fp32 или None
        self.register_buffer("bias", bias) if bias is not None else setattr(self, "bias", None)
    
    def _apply(self, fn, recurse=True):
        """Override .to() — защищает FP8 weight и FP32 scales от каста.
        
        fn — это замыкание из Module.to(device, dtype), которое делает:
            t.to(device, dtype if t.is_floating_point() else None)
        
        is_floating_point() == True для FP8 → fn приведёт FP8 к dtype.
        Мы предотвращаем это, временно убирая буферы из _apply.
        
        Используем super()._apply() чтобы сохранить оригинальное поведение:
        - обход всех буферов (не только protected)
        - param.grad
        - no_grad обёртка
        - requires_grad сохранение
        """
        # 1. Сохраняем буферы, которые нужно защитить (FP8 + scales)
        keep = {k: v for k, v in self._buffers.items()
                if v is not None and (v.dtype == torch.float8_e4m3fn or k.endswith("_scale"))}
        
        if not keep:
            return super()._apply(fn, recurse)
        
        # 2. ref_device — текущее устройство модуля (КРИТИЧНО для dtype-only вызовов)
        # .bfloat1() без device создаёт probe на CPU — weight утащится с GPU
        ref_device = next(iter(keep.values())).device
        
        # 3. Убираем protected буферы — _apply пропустит None
        for k in keep:
            self._buffers[k] = None
        
        # 4. Вызываем super()._apply — оригинальный обход всех буферов + params
        try:
            super()._apply(fn, recurse)
        finally:
            # 5. Восстанавливаем protected буферы:
            # probe на ref_device → fn сохранит device (не изменит)
            probe = fn(torch.zeros(1, dtype=torch.float32, device=ref_device))
            target_device = probe.device if probe is not None else ref_device
            for k, v in keep.items():
                self._buffers[k] = v.to(target_device) if v.device != target_device else v
        
        return self
    
    def _dequant(self, dtype):
        s = self.weight_scale
        return self.weight.to(dtype) * s.to(dtype)
    
    def forward(self, x):
        N, K = self.weight.shape
        if (not x.is_cuda) or K % 16 or N % 16:
            return F.linear(x, self._dequant(x.dtype), self.bias)
        
        x2 = x.reshape(-1, K)
        
        # Динамическая квантизация input (scale_a)
        if self.granularity == "row":
            amax = x2.abs().amax(dim=1, keepdim=True).float()
        else:
            amax = x2.abs().amax().float().reshape(())
        sa = (amax / FP8_MAX).clamp(min=1e-12)
        x8 = (x2 * (1.0 / sa).to(x2.dtype)).clamp(-FP8_MAX, FP8_MAX).to(FP8)
        
        # scale_b — weight_scale из файла (скаляр или row)
        sb = self.weight_scale
        
        try:
            out = torch._scaled_mm(
                x8, self.weight.t(), scale_a=sa, scale_b=sb,
                bias=None if self.bias is None else self.bias.to(x.dtype),
                out_dtype=x.dtype)
            out = out[0] if isinstance(out, tuple) else out
        except RuntimeError:
            return F.linear(x, self._dequant(x.dtype), self.bias)
        return out.reshape(*x.shape[:-1], N)
    
    @staticmethod
    def from_linear(lin: nn.Linear, weight, weight_scale, input_scale=None, bias=None):
        """Создаёт FP8Linear из nn.Linear с готовыми весами и масштабами."""
        q = weight.to(FP8)
        ws = weight_scale if weight_scale.numel() == 1 else weight_scale.reshape(())
        is_ = input_scale if input_scale is None else (input_scale.reshape(()) if input_scale.numel() == 1 else input_scale)
        return FP8Linear(q, ws, is_, lin.bias.data if lin.bias is not None else None, "tensor")
    
    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs):
        """Загрузка state_dict с корректной квантизацией.
        
        Принимает state_dict с ключами:
        - {prefix}weight: FP8 тензор ИЛИ bf16/float32 для повторной квантизации
        - {prefix}weight_scale: скалярный масштаб (ОБЯЗАТЕЛЕН для FP8)
        - {prefix}input_scale: скалярный масштаб активаций (опционально)
        - {prefix}bias: bias тензор
        
        Если weight уже FP8 — копирует напрямую + загружает scale из SD.
        Если weight bf16/float32 — квантует через amax/448 + сохраняет scale.
        """
        wpfx = prefix + "weight"
        wspfx = prefix + "weight_scale"
        ispfx = prefix + "input_scale"
        bpfx = prefix + "bias"
        
        # 1. Загружаем weight
        if wpfx in state_dict:
            new_weight = state_dict[wpfx]
            if new_weight.dtype == FP8:
                # Уже FP8 — копируем напрямую
                self.weight.copy_(new_weight)
            else:
                # bf16/float32 — квантуем через scaled quantization
                # НЕ используем naive copy_ (теряет 3.5% весов)
                amax = new_weight.abs().max()
                # clamp_min на scale (не на amax) — защищает от деления на ноль
                scale = (amax / FP8_MAX).clamp_min(1e-12)
                q = (new_weight / scale).clamp(-FP8_MAX, FP8_MAX).to(FP8)
                self.weight.copy_(q)
                # КРИТИЧНО: сохраняем scale в буфер!
                self.weight_scale.copy_(scale.to(self.weight_scale.device))
        
        # 2. Загружаем weight_scale (если есть в SD)
        if wspfx in state_dict:
            self.weight_scale.copy_(state_dict[wspfx])
        # Если weight_scale НЕТ в SD — остаётся старым (fallback)
        # Это нормально если FP8Linear инициализирован правильно
        
        # 3. Загружаем input_scale
        if ispfx in state_dict and self.input_scale is not None:
            self.input_scale.copy_(state_dict[ispfx])
        
        # 4. Загружаем bias
        if bpfx in state_dict and self.bias is not None:
            self.bias.copy_(state_dict[bpfx])

def convert_linears(model: nn.Module, *, granularity="row", min_numel=1 << 20) -> dict:
    stats = {"converted": 0, "kept_bf16": 0, "already_fp8": 0}
    for name, mod in list(model.named_modules()):
        for cname, child in list(mod.named_children()):
            if not isinstance(child, nn.Linear) or child.weight.device.type == "meta":
                continue
            full = f"{name}.{cname}" if name else cname
            w = child.weight
            if w.dtype == FP8:
                stats["already_fp8"] += 1
                continue
            if (w.ndim != 2 or w.numel() < min_numel
                    or any(h in full.lower() for h in SENSITIVE)):
                stats["kept_bf16"] += 1
                continue
            q, s = quantize_weight(w.data, granularity)
            bias = None if child.bias is None else child.bias.data.clone()
            setattr(mod, cname, FP8Linear(q, s, bias, granularity).to(w.device))
            stats["converted"] += 1
    return stats