"""Модуль загрузки и управления моделями Stable Diffusion."""
import os
import time
import warnings
import gc
from pathlib import Path
from typing import Optional, Union
import torch
import psutil

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["DIFFUSERS_OFFLINE"] = "1"

from diffusers.pipelines.stable_diffusion.pipeline_stable_diffusion import StableDiffusionPipeline
from diffusers.pipelines.stable_diffusion_xl.pipeline_stable_diffusion_xl import StableDiffusionXLPipeline
from diffusers.schedulers.scheduling_dpmsolver_multistep import DPMSolverMultistepScheduler
from diffusers.utils import logging as diffusers_logging

from monitor import SystemMonitor

diffusers_logging.set_verbosity_error()
warnings.filterwarnings("ignore")

def get_vram_info(device: str = "cuda:0"):
    """Возвращает информацию о VRAM: (total, allocated, free) в GB."""
    idx = int(device.split(":")[-1]) if ":" in device else 0
    total = torch.cuda.get_device_properties(idx).total_memory / 1024**3
    allocated = torch.cuda.memory_allocated(idx) / 1024**3
    free = total - allocated
    return total, allocated, free

class ModelLoader:
    """
    Загрузчик моделей SD/SDXL с умным управлением памятью.
    """
    def __init__(
        self,
        model_path: Path,
        torch_dtype=torch.float16,
        use_safetensors: bool = True,
        is_sdxl: bool = False,
        add_watermark: bool = False,
        scheduler_config: Optional[dict] = None,
        device: str = "cuda:0"
    ):
        self.model_path = Path(model_path)
        self.torch_dtype = torch_dtype
        self.use_safetensors = use_safetensors
        self.is_sdxl = is_sdxl
        self.add_watermark = add_watermark
        self.scheduler_config = scheduler_config or {}
        self.device = device
        self.device_idx = int(device.split(":")[-1]) if ":" in device else 0
        
        self.pipe: Optional[Union[StableDiffusionPipeline, StableDiffusionXLPipeline]] = None
        # Compel полностью удалён
        self._load_time: float = 0.0
        self._vram_peak: float = 0.0
        self._vae_on_gpu: bool = False
        self._stage_timings: dict = {}
        self._monitor: Optional[SystemMonitor] = None
        
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is required but not available.")
        
        if not self.model_path.is_file():
            raise FileNotFoundError(f"Model file not found: {self.model_path}")
        
        self._monitor = SystemMonitor(self.device)

    def load(self, performance_config: Optional[dict] = None):
        """Загружает модель в GPU (полная загрузка для первой генерации)."""
        perf = performance_config or {}
        self._stage_timings = {}
        
        print("=" * 60)
        print(f"  MODEL LOAD: {self.model_path.name}")
        print(f"  Dtype: {self.torch_dtype} | Pipeline: {'SDXL' if self.is_sdxl else 'SD 1.5'}")
        print(f"  PyTorch: {torch.__version__} | CUDA: {torch.version.cuda}")
        print(f"  GPU: {torch.cuda.get_device_name(self.device_idx)}")
        print("=" * 60)
        
        total, allocated, free = get_vram_info(self.device)
        is_fp32 = self.torch_dtype == torch.float32
        min_required = 14.0 if (self.is_sdxl and is_fp32) else (6.0 if self.is_sdxl else 3.0)
        print(f">> VRAM [{self.device}]: {allocated:.1f}GB used / {total:.1f}GB total ({free:.1f}GB free)")
        print(f">> Model dtype: {'FP32' if is_fp32 else 'FP16/BF16'} | Min required: ~{min_required}GB")
        if free < min_required:
            print(f"[!] WARNING: Only {free:.1f}GB VRAM free! Need ~{min_required}GB")
            if is_fp32 and free < 14.0:
                print(f"[!] FP32 model may not fit. Consider force_fp32=false or enable_cpu_offload")
        
        torch.cuda.empty_cache()
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(None)
        t_start = time.time()
        
        clip_skip = self.scheduler_config.get('clip_skip', 1) if self.scheduler_config else 1
        
        # ========== STAGE 1: Disk -> RAM ==========
        t_stage1 = time.time()
        if self.is_sdxl:
            self.pipe = StableDiffusionXLPipeline.from_single_file(
                str(self.model_path),
                torch_dtype=self.torch_dtype,
                use_safetensors=self.use_safetensors,
                add_watermark=self.add_watermark,
            )
            if clip_skip > 1:
                if hasattr(self.pipe, 'text_encoder') and self.pipe.text_encoder is not None:
                    self.pipe.text_encoder.config.num_hidden_layers = clip_skip
                if hasattr(self.pipe, 'text_encoder_2') and self.pipe.text_encoder_2 is not None:
                    self.pipe.text_encoder_2.config.num_hidden_layers = clip_skip
        else:
            self.pipe = StableDiffusionPipeline.from_single_file(
                str(self.model_path),
                torch_dtype=self.torch_dtype,
                use_safetensors=self.use_safetensors
            )
            if clip_skip > 1 and hasattr(self.pipe, 'text_encoder') and self.pipe.text_encoder is not None:
                self.pipe.text_encoder.config.num_hidden_layers = clip_skip
        
        self._stage_timings['disk_to_ram'] = time.time() - t_stage1
        
        # ========== STAGE 2: Component inspection ==========
        print("\n  [COMPONENTS]")
        components = {
            'unet': self.pipe.unet,
            'text_encoder': self.pipe.text_encoder,
            'text_encoder_2': self.pipe.text_encoder_2 if self.is_sdxl else None,
            'vae': self.pipe.vae,
        }
        total_params = 0
        total_mem_mb = 0
        for name, comp in components.items():
            if comp is not None:
                params = sum(p.numel() for p in comp.parameters())
                mem = sum(p.numel() * p.element_size() for p in comp.parameters()) / 1024**2
                total_params += params
                total_mem_mb += mem
                dtype = next(comp.parameters()).dtype
                print(f"    {name}: {params:,} params | {mem:.1f} MB | dtype={dtype}")
        print(f"    TOTAL: {total_params:,} params ({total_params/1e9:.2f}B) | {total_mem_mb:.1f} MB ({total_mem_mb/1024:.2f} GB)")
        
        if clip_skip > 1:
            print(f"    CLIP skip: {clip_skip}")
        
        self.pipe.safety_checker = None
        
        # ========== STAGE 2.5: VAE validation and fix ==========
        from vae_manager import VAEManager
        vae_mgr = VAEManager()
        model_type = "sdxl" if self.is_sdxl else "sd15"
        vae_ok = vae_mgr.validate_and_fix_vae(self.pipe, model_type, device="cpu", fast_test=True)
        if not vae_ok:
            print("[VAE] [WARN] WARNING: VAE validation failed, image quality may be degraded")
        
        # ========== STAGE 2.6: Text Encoder validation and fix ==========
        from text_encoder_manager import TextEncoderManager
        te_mgr = TextEncoderManager()
        te_ok = te_mgr.validate_and_fix(self.pipe, model_type)
        if self.is_sdxl:
            te2_ok = te_mgr.validate_text_encoder_2(self.pipe)
            if not te2_ok:
                print("[TE] [WARN] text_encoder_2 has issues")
        if not te_ok:
            print("[TE] [WARN] WARNING: Text encoder validation failed, prompt quality may be degraded")
        
        # ========== STAGE 3: Optimizations ==========
        t_stage3 = time.time()
        self._configure_optimizations(perf)
        self._stage_timings['optimizations'] = time.time() - t_stage3
        
        # ========== STAGE 4: Move to GPU ==========
        if perf.get("enable_cpu_offload", False) or perf.get("enable_model_cpu_offload", False):
            print(f"\n>> CPU offload active — model stays in RAM")
            self._vae_on_gpu = False
            self._stage_timings['ram_to_gpu'] = 0.0
        else:
            print(f"\n>> Moving model to {self.device}...")
            t_stage4 = time.time()
            torch.cuda.reset_peak_memory_stats(None)
            self.pipe = self.pipe.to(self.device)
            self._stage_timings['ram_to_gpu'] = time.time() - t_stage4
            self._vae_on_gpu = True
        
        # ========== STAGE 5: Scheduler ==========
        t_stage5 = time.time()
        self._setup_scheduler()
        self._stage_timings['scheduler'] = time.time() - t_stage5
        
        self._load_time = time.time() - t_start
        self._vram_peak = torch.cuda.max_memory_allocated(self.device_idx) / 1024**3
        vram_current = torch.cuda.memory_allocated(self.device_idx) / 1024**3
        ram = psutil.virtual_memory()
        
        print(f"\n[DONE] Model loaded in {self._load_time:.2f}s")
        print(f"   Disk->RAM:     {self._stage_timings['disk_to_ram']:.2f}s")
        print(f"   Optimizations: {self._stage_timings['optimizations']:.2f}s")
        print(f"   RAM->GPU:      {self._stage_timings['ram_to_gpu']:.2f}s")
        print(f"   Scheduler:     {self._stage_timings['scheduler']:.2f}s")
        print(f"   VRAM:          {vram_current:.2f} GB used / {total:.2f} GB total")
        print(f"   VRAM peak:     {self._vram_peak:.2f} GB")
        print(f"   VRAM free:     {total - vram_current:.2f} GB")
        print(f"   RAM:           {ram.used/1024**3:.2f} GB used / {ram.total/1024**3:.2f} GB total")
        
        monitor = SystemMonitor(self.device)
        cpu = monitor.get_cpu_info()
        print(f"   CPU:           {cpu['usage_percent']:.1f}% | {cpu['freq_mhz']:.0f} MHz | {cpu['cores_logical']} cores")
        
        print("=" * 60)
        
        return self.pipe

    def _get_pipe(self):
        if self.pipe is None:
            raise RuntimeError("Pipeline not loaded. Call load() first.")
        return self.pipe

    def offload_to_ram(self, keep_vae_on_gpu: bool = True):
        pipe = self._get_pipe()
        print(">> Offloading to RAM...")
        vram_before = torch.cuda.memory_allocated(self.device_idx) / 1024**3
        
        # При sequential CPU offload компоненты могут быть в meta-режиме — пропускаем их
        def _safe_to_cpu(module, name):
            if module is not None:
                try:
                    p = next(module.parameters(), None)
                    if p is not None and p.device.type != 'meta':
                        module.to("cpu")
                        print(f"  [OK] {name} -> RAM")
                    else:
                        print(f"  [SKIP] {name} is meta tensor, skipping")
                except Exception as e:
                    print(f"  [SKIP] {name} offload failed: {e}")
        
        if hasattr(pipe, 'unet') and pipe.unet is not None:
            _safe_to_cpu(pipe.unet, "UNet")
        if hasattr(pipe, 'text_encoder') and pipe.text_encoder is not None:
            _safe_to_cpu(pipe.text_encoder, "Text Encoder")
        if self.is_sdxl and hasattr(pipe, 'text_encoder_2') and pipe.text_encoder_2 is not None:
            _safe_to_cpu(pipe.text_encoder_2, "Text Encoder 2")
            
        if not keep_vae_on_gpu:
            if hasattr(pipe, 'vae') and pipe.vae is not None:
                _safe_to_cpu(pipe.vae, "VAE")
                self._vae_on_gpu = False
        else:
            self._vae_on_gpu = True
            if hasattr(pipe, 'vae') and pipe.vae is not None:
                try:
                    p = next(pipe.vae.parameters(), None)
                    if p is not None and p.device.type != 'meta':
                        print(f"  [OK] VAE stays on {self.device}")
                    else:
                        print(f"  [SKIP] VAE is meta tensor")
                except:
                    print(f"  [OK] VAE stays on {self.device}")
                
        gc.collect()
        torch.cuda.empty_cache()
        vram_after = torch.cuda.memory_allocated(self.device_idx) / 1024**3
        print(f"\n[DONE] VRAM freed: {vram_before - vram_after:.2f} GB")
        print(f"       VRAM current: {vram_after:.2f} GB")

    def reload_for_generation(self):
        pipe = self._get_pipe()
        if hasattr(pipe, '_offload_device'):
            print(">> Model CPU offload active — components managed by accelerate")
            return
        print(f">> Reloading UNet + Text Encoder to {self.device}...")
        if hasattr(pipe, 'text_encoder') and pipe.text_encoder is not None:
            pipe.text_encoder.to(self.device)
            print("  [OK] Text Encoder -> GPU")
        if self.is_sdxl and hasattr(pipe, 'text_encoder_2') and pipe.text_encoder_2 is not None:
            pipe.text_encoder_2.to(self.device)
            print("  [OK] Text Encoder 2 -> GPU")
        if hasattr(pipe, 'unet') and pipe.unet is not None:
            pipe.unet.to(self.device)
            print("  [OK] UNet -> GPU")
        if hasattr(pipe, 'vae') and pipe.vae is not None:
            if not self._vae_on_gpu:
                pipe.vae.to(self.device)
                self._vae_on_gpu = True
                print("  [OK] VAE -> GPU")
            else:
                print("  [SKIP] VAE already on GPU")
        torch.cuda.empty_cache()
        vram_current = torch.cuda.memory_allocated(self.device_idx) / 1024**3
        print(f"\n[DONE] VRAM current: {vram_current:.2f} GB")

    def _configure_optimizations(self, perf: dict):
        pipe = self._get_pipe()
        if perf.get("enable_xformers", False):
            print("  [OK] Using PyTorch SDPA (FlashAttention-3) - xformers not needed on RTX 50xx")
        if perf.get("enable_vae_slicing", False):
            pipe.enable_vae_slicing()
        elif hasattr(pipe.vae, 'disable_vae_slicing'):
            pipe.disable_vae_slicing()
        if perf.get("enable_vae_tiling", False):
            pipe.enable_vae_tiling()
        elif hasattr(pipe.vae, 'disable_vae_tiling'):
            pipe.disable_vae_tiling()
        if perf.get("enable_attention_slicing", False):
            pipe.enable_attention_slicing()
        elif hasattr(pipe, 'disable_attention_slicing'):
            pipe.disable_attention_slicing()
        if perf.get("enable_cpu_offload", False):
            pipe.enable_sequential_cpu_offload(device=self.device)
            print(f"  [OK] Sequential CPU offload enabled ({self.device})")
        elif perf.get("enable_model_cpu_offload", False):
            pipe.enable_model_cpu_offload(device=self.device)
            print(f"  [OK] Model CPU offload enabled ({self.device})")

    def _setup_scheduler(self):
        pipe = self._get_pipe()
        scheduler_type = self.scheduler_config.get("type", "DPMSolverMultistepScheduler")
        use_karras = self.scheduler_config.get("use_karras_sigmas", True)
        algorithm_type = self.scheduler_config.get("algorithm_type", "sde-dpmsolver++")
        if scheduler_type == "DPMSolverMultistepScheduler":
            pipe.scheduler = DPMSolverMultistepScheduler.from_config(
                pipe.scheduler.config,
                use_karras_sigmas=use_karras,
                algorithm_type=algorithm_type
            )
            print(f"  [OK] Scheduler: DPM++ 2M SDE Karras")
        else:
            print(f"  [!] Unknown scheduler type: {scheduler_type}, using default")

    def unload(self):
        if self.pipe is not None:
            for name in ['unet', 'text_encoder', 'text_encoder_2', 'vae']:
                if hasattr(self.pipe, name):
                    comp = getattr(self.pipe, name)
                    if comp is not None and hasattr(comp, 'to'):
                        try: comp.to('cpu')
                        except Exception: pass
            del self.pipe
            self.pipe = None
        self._vae_on_gpu = False
        torch.cuda.empty_cache()
        torch.cuda.synchronize(self.device_idx)
        gc.collect()
        torch.cuda.empty_cache()
        print("[DONE] GPU memory released")

    @property
    def load_time(self) -> float: return self._load_time
    @property
    def vram_peak(self) -> float: return self._vram_peak
    @property
    def vae_on_gpu(self) -> bool: return self._vae_on_gpu