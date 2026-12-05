from diffusers import FluxPipeline
import inspect

# Check from_pretrained source to understand how it loads transformer
src = inspect.getsource(FluxPipeline.from_pretrained)
# Print first 200 lines
lines = src.split('\n')
for i, line in enumerate(lines[:150]):
    print(f"{i+1}: {line}")
