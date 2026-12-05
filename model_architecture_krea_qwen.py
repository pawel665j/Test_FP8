"""
Архитектура моделей FLUX / FLUX2 / Krea2 / Qwen-Image

================================================================================
1. FLUX.1 (black-forest-labs/FLUX.1-dev)
================================================================================
UNet:       FluxTransformer2DModel (double_blocks + single_transformer_blocks)
Text Enc:   CLIP-L + T5-XXL
VAE:        FLUX VAE (4ch)
Scheduler:  FlowMatchEulerDiscrete

================================================================================
2. FLUX.2 [dev] (black-forest-labs/FLUX.2-dev)
================================================================================
UNet:       Flux2Transformer2DModel (double_stream_modulation_img)
Text Enc:   CLIP-L + T5-XXL + Mistral3 Small 3.x
VAE:        FLUX2 VAE (384ch small decoder)
Scheduler:  FlowMatchEulerDiscrete (klein schedule)

================================================================================
3. KREA 2 (krea/Krea-2-Turbo) — МОДЕЛЬ ОТ QWEN!
================================================================================
UNet:       Krea2Transformer2DModel (SingleStreamDiT)
            ├── blocks.{idx}.{attn,mlp,norm}
            ├── txtfusion.{projector,layerwise_blocks,refiner_blocks}
            ├── img_in, txt_in
            ├── time_embed (timestep MLP)
            └── final_layer (scale_shift_table + linear)

Text Enc:   Qwen3-VL 4B (НЕ T5-XXL!)
            ├── language_model.* (LLM backbone)
            └── visual.* (vision encoder)
            
VAE:        FLUX VAE (4ch) — тот же, что у FLUX.1

Scheduler:  FlowMatchEulerDiscrete

Ключевые особенности:
- Text encoder Qwen3-VL 4B обрабатывает текст + изображения (vision)
- SingleStreamDiT: единый поток для text + image (в отличие от FLUX's double stream)
- txtfusion: проектор для объединения текстовых и визуальных эмбеддингов
- Поддержка reference images (grounded conditioning)

Файлы:
- krea2_turbo_fp8_scaled.safetensors (12 GB, UNet)
- text_encoder/ (Qwen3-VL 4B, Diffusers format)
- vae/ (FLUX VAE, 4ch)

================================================================================
4. QWEN-IMAGE (Qwen/Qwen-Image)
================================================================================
UNet:       QwenImageTransformer2DModel
            ├── transformer.blocks.*
            └── transformer.single_transformer_blocks.*

Text Enc:   Qwen2.5-VL 7B (НЕ Qwen3-VL!)
            ├── language_model.*
            └── visual.*

VAE:        QwenImage VAE (4ch, но отличается от FLUX)

Ключевые особенности:
- Text encoder Qwen2.5-VL 7B (больше, чем Qwen3-VL 4B у Krea2)
- Double-stream DiT (как FLUX, а не SingleStream как Krea2)
- QwenImageEditPipeline, QwenImageEditPlusPipeline для edit задач

================================================================================
СРАВНЕНИЕ TEXT ENCODERS
================================================================================

Модель          | Text Encoder    | Размер | Vision | Stream
----------------|-----------------|--------|--------|--------
FLUX.1          | CLIP-L + T5-XXL | 350M   | Нет    | Double
FLUX.2 [dev]    | CLIP-L + T5 +   | 350M+  | Нет    | Double
                | Mistral3 Small  | 3B     |        |
Krea2           | Qwen3-VL 4B     | 4B     | Да     | Single
Qwen-Image      | Qwen2.5-VL 7B   | 7B     | Да     | Double

================================================================================
ДЕТЕКЦИЯ ПО КЛЮЧАМ
================================================================================

FLUX.1:
  - model.diffusion_model.double_blocks.*
  - model.diffusion_model.single_transformer_blocks.*

FLUX.2:
  - model.diffusion_model.double_stream_modulation_img.*
  - text_encoders.mistral3.*

Krea2:
  - blocks.{idx}.mod.lin
  - txtfusion.*
  - text_encoders.qwen3vl_4b.*

Qwen-Image:
  - transformer.blocks.*
  - transformer.single_transformer_blocks.*
  - text_encoders.qwen25_7b.*

================================================================================
ЗАГРУЗКА В LOADER.PY
================================================================================

Krea2:
  1. UNet: Krea2Transformer2DModel → convert_diffusers_krea2_transformer()
  2. Text Enc: Qwen3-VL 4B → normalize_qwen3vl_key()
  3. VAE: FLUX VAE (4ch) → convert_diffusers_wan_vae()

Qwen-Image:
  1. UNet: QwenImageTransformer2DModel → model.diffusion_model. prefix
  2. Text Enc: Qwen2.5-VL 7B → normalize_qwen_vl_key()
  3. VAE: QwenImage VAE → convert_diffusers_wan_vae()

================================================================================
"""
