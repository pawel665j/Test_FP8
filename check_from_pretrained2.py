from diffusers import FluxPipeline
import inspect

src = inspect.getsource(FluxPipeline.from_pretrained)
with open('S:\\test\\from_pretrained_src.txt', 'w', encoding='utf-8') as f:
    f.write(src)
print(f"Written {len(src)} chars")
