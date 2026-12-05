#!/usr/bin/env python3
"""
Тестовый скрипт для генерации изображений с FLUX моделями.
Загружает компоненты FLUX из локальных файлов без доступа к HuggingFace.
"""
import os
import sys
import gc
from pathlib import Path
import torch

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["DIFFUSERS_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

CONFIGS_DIR = Path("S:/test/models/flux/FLUX.1-dev")
CLIP_DIR = Path("S:/test/models/clip-vit-large-patch14")
T5_DIR = Path("S:/test/models/t5")
VAE_PATH = Path("S:/test/models/vae/FLUX.VAE.safetensors")
OUTPUT_DIR = Path("S:/test/output/test_flux")


def detect_model_type(model_path: Path) -> str:
    model_name = model_path.stem.lower()
    
    if any(x in model_name for x in ["flux", "flux1"]):
        return "flux"
    
    if any(x in model_name for x in ["xl", "sdxl", "xL"]):
        return "sdxl"
    
    if any(x in model_name for x in ["pony", "ponydiffusion"]):
        return "pony"
    
    return "sd15"


def find_vae_for_model(model_path: Path) -> Path | None:
    model_name = model_path.stem.lower()
    
    if "flux" in model_name and VAE_PATH.exists():
        return VAE_PATH
    
    return None


def load_flux_pipeline(model_path: Path, vae_path: Path) -> dict:
    from transformers import T5EncoderModel, T5TokenizerFast, CLIPTextModel, CLIPTokenizer
    from diffusers import FlowMatchEulerDiscreteScheduler, FluxTransformer2DModel
    
    print(f"  [FLUX] Loading pipeline from {model_path.name}")
    
    print(f"  [FLUX] Loading CLIP text encoder from {CLIP_DIR / 'clip_g.safetensors'}")
    text_encoder = CLIPTextModel.from_pretrained(
        str(CLIP_DIR / "clip_g.safetensors"),
        config=str(CONFIGS_DIR / "text_encoder" / "config.json"),
        torch_dtype=torch.float16,
        local_files_only=True,
    )
    tokenizer = CLIPTokenizer.from_pretrained(
        str(CONFIGS_DIR / "tokenizer"),
        local_files_only=True,
    )
    print(f"  [FLUX] Loading T5 text encoder from {T5_DIR / 't5xxl_fp16.safetensors'}")
    text_encoder_2 = T5EncoderModel.from_pretrained(
        str(T5_DIR / "t5xxl_fp16.safetensors"),
        config=str(CONFIGS_DIR / "text_encoder_2" / "config.json"),
        torch_dtype=torch.float16,
        local_files_only=True,
    )
    tokenizer_2 = T5TokenizerFast.from_pretrained(
        str(CONFIGS_DIR / "tokenizer_2"),
        local_files_only=True,
    )
    
    transformer = FluxTransformer2DModel.from_single_file(
        str(model_path),
        config=str(CONFIGS_DIR / "transformer" / "config.json"),
        torch_dtype=torch.float16,
        local_files_only=True,
    )
    
    scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(
        str(CONFIGS_DIR / "scheduler"),
        local_files_only=True,
    )
    
    vae = None
    if vae_path:
        from diffusers import AutoencoderKL
        try:
            vae = AutoencoderKL.from_single_file(
                str(vae_path),
                config=str(CONFIGS_DIR / "vae" / "config.json"),
                torch_dtype=torch.float16,
                local_files_only=True,
            )
        except Exception as e:
            print(f"    [WARN] Failed to load custom VAE: {e}")
    
    return {
        "type": "flux",
        "model_path": model_path,
        "vae_path": vae_path,
        "components": {
            "text_encoder": text_encoder,
            "text_encoder_2": text_encoder_2,
            "tokenizer": tokenizer,
            "tokenizer_2": tokenizer_2,
            "transformer": transformer,
            "scheduler": scheduler,
            "vae": vae,
        },
    }


def load_sdxl_pipeline(model_path: Path, vae_path: Path) -> dict:
    from diffusers import StableDiffusionXLPipeline
    
    print(f"  [SDXL] Loading model from {model_path.name}")
    
    pipe = StableDiffusionXLPipeline.from_single_file(
        str(model_path),
        local_files_only=True,
    )
    
    if vae_path:
        from diffusers import AutoencoderKL
        vae = AutoencoderKL.from_single_file(
            str(vae_path),
            torch_dtype=torch.float16,
        )
        pipe.vae = vae
    
    return {
        "type": "sdxl",
        "pipeline_class": StableDiffusionXLPipeline,
        "components": {"pipeline": pipe},
    }


def load_sd15_pipeline(model_path: Path, vae_path: Path) -> dict:
    from diffusers import StableDiffusionPipeline
    
    print(f"  [SD15] Loading model from {model_path.name}")
    
    pipe = StableDiffusionPipeline.from_single_file(
        str(model_path),
        local_files_only=True,
    )
    
    if vae_path:
        from diffusers import AutoencoderKL
        vae = AutoencoderKL.from_single_file(
            str(vae_path),
            torch_dtype=torch.float16,
        )
        pipe.vae = vae
    
    return {
        "type": "sd15",
        "pipeline_class": StableDiffusionPipeline,
        "components": {"pipeline": pipe},
    }


def load_model(model_path: Path) -> dict:
    model_type = detect_model_type(model_path)
    print(f"\n[MODEL] {model_path.name}")
    print(f"  Type: {model_type}")
    
    vae_path = find_vae_for_model(model_path)
    
    if model_type == "flux":
        return load_flux_pipeline(model_path, vae_path)
    elif model_type in ["sdxl", "pony"]:
        return load_sdxl_pipeline(model_path, vae_path)
    else:
        return load_sd15_pipeline(model_path, vae_path)


def generate_image(model_data: dict, prompt: str, negative_prompt: str = "",
                   width: int = 832, height: int = 1216,
                   num_steps: int = 20, guidance_scale: float = 3.5,
                   seed: int = 42) -> str:
    model_type = model_data["type"]
    
    if model_type == "flux":
        components = model_data["components"]
        from diffusers import FluxPipeline, AutoencoderKL
        
        vae = components.get("vae")
        if vae is None and model_data["vae_path"]:
            try:
                vae = AutoencoderKL.from_single_file(
                    str(model_data["vae_path"]),
                    config=str(CONFIGS_DIR / "vae" / "config.json"),
                    torch_dtype=torch.float16,
                    local_files_only=True,
                )
            except Exception as e:
                print(f"    [WARN] Failed to load VAE: {e}")
        
        pipe = FluxPipeline(
            text_encoder=components["text_encoder"],
            text_encoder_2=components["text_encoder_2"],
            tokenizer=components["tokenizer"],
            tokenizer_2=components["tokenizer_2"],
            vae=vae,
            transformer=components["transformer"],
            scheduler=components["scheduler"],
        )
    else:
        pipe = model_data["components"]["pipeline"]
    
    pipe.enable_model_cpu_offload()
    if hasattr(pipe, 'vae') and pipe.vae is not None:
        pipe.vae.enable_slicing()
        pipe.vae.enable_tiling()
    
    generator = torch.Generator(device="cpu").manual_seed(seed)
    
    result = pipe(
        prompt=prompt,
        negative_prompt=negative_prompt,
        width=width,
        height=height,
        num_inference_steps=num_steps,
        guidance_scale=guidance_scale,
        generator=generator,
        output_type="pil",
    )
    
    output_dir = OUTPUT_DIR / model_type
    output_dir.mkdir(parents=True, exist_ok=True)
    
    from datetime import datetime
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = output_dir / f"gen_{timestamp}_seed{seed}.png"
    
    result.images[0].save(output_path, format="PNG", quality=100)
    
    print(f"  [OK] Saved: {output_path}")
    
    return str(output_path)


def main():
    print("=" * 70)
    print("  FLUX Model Tester")
    print("=" * 70)
    
    flux_models_dir = Path("S:/SD_paint/sd-webui-forge-classic-neo/models/Stable-diffusion")
    flux_models = [
        "flux_dev.safetensors",
        "flux1-dev-bnb-nf4-v2.safetensors",
        "flux1-dev-fp8.safetensors",
        "flux1DevHyperNF4Flux1DevBNB_flux1DevHyperNF4.safetensors",
        "moxieFlux1DS_v16D.safetensors",
        "msFluxSFWNSFWV3_v3.safetensors",
        "stoiqoNewrealityFLUXSD35_f1DAlphaTwo.safetensors",
    ]
    
    models = [flux_models_dir / m for m in flux_models if (flux_models_dir / m).exists()]
    
    print(f"\n[INFO] Found {len(models)} FLUX models")
    
    test_prompts = [
        "a beautiful landscape, mountains, sunset, 8k uhd",
        "professional portrait photo, detailed, 8k uhd",
        "cyberpunk city, neon lights, rain, futuristic",
    ]
    
    for i, model_path in enumerate(models, 1):
        print(f"\n[{i}/{len(models)}] Testing: {model_path.name}")
        
        try:
            model_data = load_model(model_path)
            
            prompt = test_prompts[i % len(test_prompts)]
            generate_image(
                model_data,
                prompt=prompt,
                negative_prompt="bad quality, low quality, blurry",
                width=832,
                height=1216,
                num_steps=20,
                guidance_scale=3.0,
                seed=42 + i,
            )
            
            del model_data
            gc.collect()
            torch.cuda.empty_cache()
            
        except Exception as e:
            print(f"  [ERROR] {e}")
            import traceback
            traceback.print_exc()
            
            gc.collect()
            torch.cuda.empty_cache()
    
    print("\n" + "=" * 70)
    print("  Testing complete!")
    print("=" * 70)


if __name__ == "__main__":
    main()
