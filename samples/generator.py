"""
🧈 Module for generating images.
Handles generation queue, saving, and metadata.
Supports offload mode (UNet+TE to RAM, VAE in GPU).
"""

import time
import random
from pathlib import Path
from typing import Optional, Union, List

import torch
from diffusers.pipelines.stable_diffusion.pipeline_stable_diffusion import StableDiffusionPipeline
from diffusers.pipelines.stable_diffusion_xl.pipeline_stable_diffusion_xl import StableDiffusionXLPipeline

from prompt.processor import PromptProcessor
from model_loader import ModelLoader
from saves import ImageSaver

from monitor import SystemMonitor
from colors import section, info, success, timing, vram_info, cpu_info, ram_info, file_saved, separator, Colors


class ImageGenerator:
    """Image generator supporting SD 1.5 and SDXL."""
    
    def __init__(
        self,
        pipe: Union[StableDiffusionPipeline, StableDiffusionXLPipeline],
        prompt_processor: PromptProcessor,
        output_dir: Path,
        is_sdxl: bool = False,
        model_loader: Optional[ModelLoader] = None,
        offload_after_generation: bool = True,
        output_config: Optional[dict] = None,
        upscale_config: Optional[dict] = None,
        config_path: str = ""
    ):
        self.pipe = pipe
        self.prompt_processor = prompt_processor
        self.is_sdxl = is_sdxl
        self.model_loader = model_loader
        self.offload_after_generation = offload_after_generation

        out_cfg = output_config or {}
        fmt = out_cfg.get("format", "JPEG").upper()
        quality = out_cfg.get("quality", 95)

        self.saver = ImageSaver(
            output_dir=output_dir,
            fmt=fmt,
            quality=quality
        )

        self.generated_files: List[str] = []
        self.seeds: List[int] = []
        self._peak_vram: float = 0.0
        self.current_prompt_data = None
        self._monitor = None
    
    def generate(
        self,
        prompt: Optional[str] = None,
        negative_prompt: Optional[str] = None,
        prompt_embeds: Optional[torch.Tensor] = None,
        negative_prompt_embeds: Optional[torch.Tensor] = None,
        pooled_prompt_embeds: Optional[torch.Tensor] = None,
        negative_pooled_prompt_embeds: Optional[torch.Tensor] = None,
        width: int = 512,
        height: int = 768,
        num_steps: int = 32,
        guidance_scale: float = 5.5,
        num_images: int = 1,
        seed: Optional[int] = None,
        model_name: str = "",
        sampler_name: str = "DPM++ 2M SDE Karras"
    ) -> List[str]:
        """Generates images. Accepts either prompt strings or precomputed embeddings."""
        
        if self.model_loader is not None and self.offload_after_generation:
            pipe = self.model_loader._get_pipe()
            if hasattr(pipe, '_sequential_cpu_offload') and pipe._sequential_cpu_offload:
                print(">> Sequential CPU offload active — skip manual reload")
            else:
                self.model_loader.reload_for_generation()
        
        # Determine what to pass to the pipeline
        if prompt_embeds is not None:
            # Use precomputed embeddings
            prompt_data = {}
            if prompt_embeds is not None:
                prompt_data["prompt_embeds"] = prompt_embeds
            if negative_prompt_embeds is not None:
                prompt_data["negative_prompt_embeds"] = negative_prompt_embeds
            if pooled_prompt_embeds is not None:
                prompt_data["pooled_prompt_embeds"] = pooled_prompt_embeds
            if negative_pooled_prompt_embeds is not None:
                prompt_data["negative_pooled_prompt_embeds"] = negative_pooled_prompt_embeds
            
            # Validate for SDXL
            if self.is_sdxl:
                if "pooled_prompt_embeds" not in prompt_data:
                    raise ValueError("SDXL requires pooled_prompt_embeds")
            else:
                # For SD 1.5, pooled embeddings are not used
                prompt_data.pop("pooled_prompt_embeds", None)
                prompt_data.pop("negative_pooled_prompt_embeds", None)
            
            # Log shape info
            if "prompt_embeds" in prompt_data:
                print(f"  [DEBUG] Using precomputed prompt_embeds shape: {prompt_data['prompt_embeds'].shape}")
                if "pooled_prompt_embeds" in prompt_data:
                    print(f"  [DEBUG] pooled shape: {prompt_data['pooled_prompt_embeds'].shape}")
        else:
            # Fallback to string prompts (old behaviour)
            if prompt is None:
                raise ValueError("Either prompt_embeds or prompt string must be provided")
            prompt_data = self.prompt_processor.process_prompts(
                prompt, negative_prompt or ""
            )
        
        total_gen_start = time.time()
        self._peak_vram = 0.0
        self.current_prompt_data = prompt_data
        
        if self.model_loader is not None:
            self._monitor = SystemMonitor(self.model_loader.device)
        print(f"\n>> Queue: {num_images} image(s) | Resolution: {width}x{height} | Steps: {num_steps}")
        separator()
        
        current_vram_peak = 0.0
        
        try:
            for i in range(1, num_images + 1):
                if seed is not None:
                    current_seed = seed + (i - 1)
                else:
                    current_seed = random.SystemRandom().randint(10**15, 10**16 - 1)
                
                if self.model_loader is not None:
                    device_idx = self.model_loader.device_idx
                    device_str = self.model_loader.device
                else:
                    device_str = str(next(self.pipe.unet.parameters()).device)
                    device_idx = int(device_str.split(":")[-1]) if ":" in device_str else 0

                torch.cuda.set_device(device_idx)
                generator = torch.Generator(device=device_str).manual_seed(current_seed)
                
                section(f"IMAGE {i}/{num_images}", "🖼️")
                info(f"Seed: {current_seed} | Device: {device_str}")
                
                torch.cuda.reset_peak_memory_stats()
                torch.cuda.synchronize()
                t_start = time.time()
                
                # Basic validation
                if not self.is_sdxl and "prompt_embeds" not in prompt_data and "prompt" not in prompt_data:
                    raise ValueError("SD 1.5 pipeline requires prompt_embeds or prompt string.")
                
                if "prompt_embeds" in prompt_data:
                    pe = prompt_data['prompt_embeds']
                    print(f"  [DEBUG] prompt_embeds shape: {pe.shape}, device: {pe.device}")
                    print(f"  [DEBUG] prompt_embeds stats: mean={pe.mean().item():.4f}, std={pe.std().item():.4f}, min={pe.min().item():.4f}, max={pe.max().item():.4f}")
                    if torch.isnan(pe).any():
                        raise RuntimeError("NaN detected in prompt_embeds!")
                    if torch.isinf(pe).any():
                        raise RuntimeError("Inf detected in prompt_embeds!")
                    
                    if "pooled_prompt_embeds" in prompt_data:
                        pp = prompt_data['pooled_prompt_embeds']
                        print(f"  [DEBUG] pooled shape: {pp.shape}, device: {pp.device}")
                        print(f"  [DEBUG] pooled stats: mean={pp.mean().item():.4f}, std={pp.std().item():.4f}, min={pp.min().item():.4f}, max={pp.max().item():.4f}")
                        if torch.isnan(pp).any():
                            raise RuntimeError("NaN in pooled_prompt_embeds!")
                        if torch.isinf(pp).any():
                            raise RuntimeError("Inf in pooled_prompt_embeds!")
                        # Pooled shape: (batch, 1280) where batch = 1 (no CFG) or 2 (with CFG)
                        if pp.shape[-1] != 1280:
                            raise RuntimeError(f"Wrong pooled dim: {pp.shape}, expected (*, 1280)")
                
                with torch.inference_mode():
                    result = self.pipe(
                        **prompt_data,
                        width=width,
                        height=height,
                        num_inference_steps=num_steps,
                        guidance_scale=guidance_scale,
                        generator=generator,
                        output_type="pil",
                    )
                
                torch.cuda.synchronize()
                current_vram_peak = torch.cuda.max_memory_allocated() / 1024**3
                self._peak_vram = max(self._peak_vram, current_vram_peak)
                vram_peak = torch.cuda.max_memory_allocated() / 1024**3
                t_total = time.time() - t_start

                if not result.images or len(result.images) == 0:
                    raise RuntimeError("StableDiffusion pipeline returned no images.")
                image = result.images[0]
                
                # Use the original prompt string for saving metadata (if available)
                save_prompt = prompt if prompt is not None else (negative_prompt if negative_prompt else "embeddings")
                save_negative = negative_prompt or ""
                
                output_path = self.saver.save_image(
                    image=image,
                    prompt=save_prompt,
                    negative_prompt=save_negative,
                    model_name=model_name,
                    num_steps=num_steps,
                    guidance_scale=guidance_scale,
                    seed=current_seed,
                    width=width,
                    height=height,
                    sampler_name=sampler_name,
                    is_sdxl=self.is_sdxl,
                )
                
                self.generated_files.append(str(output_path))
                self.seeds.append(current_seed)
                
                success(f"Image {i} complete")
                timing("Total", t_total)
                vram_info(vram_peak, torch.cuda.get_device_properties(device_idx).total_memory / 1024**3)
                file_saved(str(output_path))
                
                if self._monitor:
                    cpu = self._monitor.get_cpu_info()
                    ram = self._monitor.get_ram_info()
                    vram = self._monitor.get_vram_info()
                    section(f"SYSTEM AT IMAGE {i}", "💻")
                    cpu_info(cpu['usage_percent'])
                    ram_info(ram['used_gb'], ram['total_gb'])
                    if vram['available']:
                        vram_info(vram['allocated_gb'], vram['total_gb'])
                
                if num_images > 1 and i < num_images:
                    torch.cuda.empty_cache()
                    torch.cuda.synchronize()
        
        except KeyboardInterrupt:
            section("INTERRUPTED", "⛔")
            info("Generation interrupted by user.")
            if self.model_loader is not None:
                self.model_loader.unload()
        except Exception as e:
            section("GENERATION ERROR", "💥")
            info(str(e))
            import traceback
            traceback.print_exc()
        finally:
            if self.model_loader is not None and self.offload_after_generation:
                self.model_loader.offload_to_ram(keep_vae_on_gpu=False)

        total_time = time.time() - total_gen_start
        peak_for_summary = max(0.0, current_vram_peak if 'current_vram_peak' in locals() else 0.0)
        self._print_summary(total_time, num_images, model_name, width, height, num_steps, guidance_scale, peak_for_summary)
        
        return self.generated_files
    
    def _print_summary(self, total_time, num_images, model_name, width, height, num_steps, guidance_scale, peak_vram):
        print(f"\n{Colors.BOLD}{Colors.BG_CYAN}{'╔' + '╗'.ljust(79, '═') + '╣'}{Colors.RESET}")
        print(f"{Colors.BOLD}{Colors.BG_CYAN}║{Colors.RESET} {Colors.BOLD}{Colors.BG_CYAN}  🎨 GENERATION COMPLETE  {Colors.RESET}{Colors.BOLD}{Colors.BG_CYAN}║{Colors.RESET}")
        print(f"{Colors.BOLD}{Colors.BG_CYAN}╚══════════════════════════════════════════════════╝{Colors.RESET}")
        
        section("GENERATION SUMMARY", "📊")
        info(f"Model: {model_name}")
        info(f"Pipeline: {'SDXL' if self.is_sdxl else 'SD 1.5'}")
        info(f"Resolution: {width}x{height}")
        info(f"Steps: {num_steps}")
        info(f"CFG scale: {guidance_scale}")
        info(f"Images: {num_images}/{num_images}")
        timing("Total time", total_time)
        vram_info(peak_vram, torch.cuda.get_device_properties(0).total_memory / 1024**3)
        info("Offload mode: UNet+TE -> RAM, VAE -> GPU")
        
        section("OUTPUTS", "💾")
        for f in self.generated_files:
            file_saved(f)
        
        if self._monitor:
            section("FINAL SYSTEM STATUS", "💻")
            cpu = self._monitor.get_cpu_info()
            ram = self._monitor.get_ram_info()
            vram = self._monitor.get_vram_info()
            cpu_info(cpu['usage_percent'])
            ram_info(ram['used_gb'], ram['total_gb'])
            if vram['available']:
                vram_info(vram['allocated_gb'], vram['total_gb'])
            timing("Total generation time", total_time)
        
        print(f"\n{Colors.BOLD}{Colors.BG_GREEN}{Colors.BLACK}{'╔' + '╗'.ljust(79, '═') + '╣'}{Colors.RESET}")
        print(f"{Colors.BOLD}{Colors.BG_GREEN}{Colors.BLACK}║{Colors.RESET} {Colors.BOLD}{Colors.BG_GREEN}{Colors.BLACK}  ✅ ALL DONE!  {Colors.RESET}{Colors.BOLD}{Colors.BG_GREEN}{Colors.BLACK}║{Colors.RESET}")
        print(f"{Colors.BOLD}{Colors.BG_GREEN}{Colors.BLACK}╚══════════════════════════════════════════════════╝{Colors.RESET}")
    

