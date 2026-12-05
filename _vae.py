"""
ProcessLatent — standalone latent processing utility.
No Forge, no huggingface_guess dependencies.
"""
import torch


class LatentFormat:
    """Base latent format for VAE scaling."""
    
    def __init__(self, scale_factor: float = 1.0):
        self.scale_factor = scale_factor

    def process_in(self, latent: torch.Tensor) -> torch.Tensor:
        return latent * self.scale_factor

    def process_out(self, latent: torch.Tensor) -> torch.Tensor:
        return latent / self.scale_factor


class ProcessLatent:
    """Wrapper that applies latent format transformations."""
    
    latent_format: LatentFormat = None

    def __init__(self, latent_format: LatentFormat = None):
        self.latent_format = latent_format or LatentFormat()

    def process_in(self, latent: torch.Tensor) -> torch.Tensor:
        return self.latent_format.process_in(latent)

    def process_out(self, latent: torch.Tensor) -> torch.Tensor:
        return self.latent_format.process_out(latent)
