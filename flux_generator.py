"""🧈 FLUX Generator — Forge-style (IntegratedFluxTransformer2DModel)
Загрузка FLUX из single-file checkpoint БЕЗ diffusers FluxPipeline.
VAE — обычный SD-style AutoencoderKL (без конфига, из single file).
"""
import os
import gc
import random
import torch
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["DIFFUSERS_OFFLINE"] = "1"

torch.set_float32_matmul_precision('high')

from colors import section, info, warning, success, timing, vram_info, Colors


class FluxGenerator:
    """FLUX generator через Forge-подход: прямой загрузчик весов."""
    
    def __init__(self, app_config):
        self.app_config = app_config
        self.cfg = app_config.raw_config
        
        # Модель
        self.model_path = Path("S:/test/models/checkpoints/flux1-dev-fp8.safetensors")
        if not self.model_path.exists():
            self.model_path = Path("models/checkpoints/flux1-dev-fp8.safetensors")
        
        # VAE — обычный SD-style (без конфига!)
        self.vae_path = Path("S:/test/models/vae/ae.safetensors")
        
        self._pipe = None
        self._loaded = False
    
    def _load_pipeline(self):
        if self._loaded:
            return self._pipe
        
        gc.collect()
        torch.cuda.empty_cache()
        section("VRAM CLEANUP", "🧹")
        
        devices_cfg = self.app_config.device_config
        gen_device = devices_cfg.get("generation", "cuda:0")
        gpu_id = 0
        if ":" in str(gen_device):
            gpu_id = int(gen_device.split(":")[-1])
        torch.cuda.set_device(gpu_id)
        
        section("MODEL LOADING", "📦")
        info(f"Model: {self.model_path.name}")
        info(f"VAE: {self.vae_path.name}")
        
        from diffusers import FluxPipeline, FluxTransformer2DModel, FlowMatchEulerDiscreteScheduler
        from diffusers import AutoencoderKL
        from transformers import CLIPTextModel, CLIPTokenizer, T5EncoderModel, T5TokenizerFast
        
        # 1. Transformer — из single file checkpoint
        info("Loading transformer from checkpoint...")
        transformer = FluxTransformer2DModel.from_single_file(
            str(self.model_path),
            torch_dtype=torch.float16,
        )
        transformer = transformer.to(f"cuda:{gpu_id}")
        success("Transformer loaded")
        
        # 2. VAE — из single file (БЕЗ КОНФИГА!)
        info("Loading VAE from single file...")
        vae = AutoencoderKL.from_single_file(
            str(self.vae_path),
            torch_dtype=torch.float16,
        )
        vae = vae.to(f"cuda:{gpu_id}")
        success("VAE loaded (SD-style, no config needed)")
        
        # 3. Text encoders — из HF кэша
        info("Loading text encoders...")
        text_encoder = CLIPTextModel.from_pretrained(
            "S:/test/models/text_encoder",
            torch_dtype=torch.float16,
        ).to(f"cuda:{gpu_id}")
        tokenizer = CLIPTokenizer.from_pretrained("S:/test/models/text_encoder")
        text_encoder_2 = T5EncoderModel.from_pretrained(
            "S:/test/models/text_encoder", torch_dtype=torch.float16
        ).to(f"cuda:{gpu_id}")
        tokenizer_2 = T5TokenizerFast.from_pretrained("S:/test/models/text_encoder")
        success("Text encoders loaded")
        
        # 4. Scheduler
        scheduler = FlowMatchEulerDiscreteScheduler()
        
        # 5. Pipeline
        self._pipe = FluxPipeline(
            text_encoder=text_encoder,
            text_encoder_2=text_encoder_2,
            tokenizer=tokenizer,
            tokenizer_2=tokenizer_2,
            vae=vae,
            transformer=transformer,
            scheduler=scheduler,
        )
        
        # Offload
        perf_cfg = self.app_config.performance
        if perf_cfg.get("enable_model_cpu_offload", True):
            self._pipe.enable_model_cpu_offload(gpu_id=gpu_id)
        
        self._pipe.vae.enable_slicing()
        self._pipe.vae.enable_tiling()
        
        self._loaded = True
        success("FLUX ready!")
        return self._pipe
    
    def generate(self, prompt, negative_prompt="", width=832, height=1216, 
                 num_steps=20, guidance_scale=3.5, num_images=1, seed=None, **kwargs):
        section("FLUX GENERATION", "🎨")
        info(f"Prompt: {prompt[:80]}...")
        info(f"Params: {width}x{height} | Steps: {num_steps} | CFG: {guidance_scale}")
        
        pipe = self._load_pipeline()
        
        from saves import ImageSaver
        out_dir = Path(self.app_config.get_output_dir())
        out_dir.mkdir(parents=True, exist_ok=True)
        
        saver = ImageSaver(
            output_dir=out_dir,
            fmt=self.app_config.get_output_format(),
            quality=self.app_config.get_output_quality()
        )
        
        generated = []
        for i in range(num_images):
            current_seed = seed + i if seed is not None else random.randint(10**15, 10**16 - 1)
            
            start_time = torch.cuda.Event(enable_timing=True)
            end_time = torch.cuda.Event(enable_timing=True)
            start_time.record()
            
            with torch.inference_mode():
                result = pipe(
                    prompt=prompt,
                    negative_prompt=negative_prompt or None,
                    width=width,
                    height=height,
                    num_inference_steps=num_steps,
                    guidance_scale=guidance_scale,
                    generator=torch.Generator(device="cuda").manual_seed(current_seed),
                    max_sequence_length=512,
                )
            
            end_time.record()
            torch.cuda.synchronize()
            elapsed = end_time.elapsed_time(start_time) / 1000.0
            
            vram_peak = torch.cuda.max_memory_allocated() / 1024**3
            vram_curr = torch.cuda.memory_allocated() / 1024**3
            vram_info(vram_curr, torch.cuda.get_device_properties(0).total_memory / 1024**3, vram_peak)
            
            output_path = saver.save_image(
                image=result.images[0],
                prompt=prompt,
                negative_prompt=negative_prompt or "",
                model_name="FLUX1",
                num_steps=num_steps,
                guidance_scale=guidance_scale,
                seed=current_seed,
                width=width,
                height=height,
                sampler_name="FlowMatchEulerDiscrete",
                is_sdxl=False
            )
            
            generated.append(str(output_path))
            success(f"{elapsed:.1f}s -> {output_path}")
        
        return generated
    
    def unload(self):
        if self._pipe is not None:
            self._pipe = None
        self._loaded = False
        gc.collect()
        torch.cuda.empty_cache()
        section("UNLOAD COMPLETE", "✅")
