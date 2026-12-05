"""
Менеджер апскейлов с очередью.
Поддерживает RealESRGAN и model upscale.
Все задачи выполняются последовательно в фоновом потоке.
"""

import threading
import time
from pathlib import Path
from typing import Optional, List, Dict, Any


class UpscaleManager:
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.enabled = config.get("enabled", False)
        self.scale = config.get("scale", 4)
        self.type = config.get("type", "realesrgan")
        self.device = config.get("device", "cuda:0")
        self.tile = config.get("tile", 1344)
        self.tile_width = config.get("tile_width", self.tile)
        self.tile_height = config.get("tile_height", self.tile)
        self.tile_pad = config.get("tile_pad", 10)
        self.denoise = config.get("denoise_strength", 0.35)
        self.num_steps = config.get("num_steps", 20)
        self.guidance = config.get("guidance_scale", 5.5)
        self.config_path = config.get("config_path", "")
        self.raw_config = config.get("raw_config", None)
        self.is_sdxl = config.get("is_sdxl", True)

        self._queue = []
        self._lock = threading.Lock()
        self._thread = None
        self._stop = False
        self._busy = False  # True когда идёт обработка тайла

    def enqueue(self, image_path: str, model_name: str = "", seed: int = 0,
                model_path: str = "", config_path: str = "", prompt_data: dict = None) -> None:
        if not self.enabled:
            return
        with self._lock:
            self._queue.append({
                "image_path": image_path,
                "model_name": model_name,
                "seed": seed,
                "model_path": model_path,
                "config_path": config_path or self.config_path,
                "config": self.raw_config,
                "prompt_data": prompt_data,
                "is_sdxl": self.is_sdxl
            })
        if self._thread is None or not self._thread.is_alive():
            self._start_worker()

    def _start_worker(self):
        self._stop = False
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()
        print("  [UPSCALE] Queue worker started")

    def _worker(self):
        while not self._stop:
            task = None
            with self._lock:
                if self._queue:
                    task = self._queue.pop(0)
            if task:
                self._busy = True
                try:
                    self._run_upscale(task)
                finally:
                    self._busy = False
            else:
                time.sleep(0.2)

    def _run_upscale(self, task: Dict):
        from model_upscale import tile_upscale
        image_path = task["image_path"]
        model_path = task.get("model_path", "")
        config = task.get("config", None)
        prompt_data = task.get("prompt_data", None)
        is_sdxl = task.get("is_sdxl", True)
        out_path = str(Path(image_path).with_suffix('')) + f"_upscaled{Path(image_path).suffix}"
        try:
            if self.type == "model":
                if not model_path:
                    raise RuntimeError("model_path required for 'model' upscale")
                tile_upscale(
                    input_path=image_path,
                    model_path=model_path,
                    output_path=out_path,
                    config=config,
                    device=self.device,
                    prompt_data=prompt_data,
                    is_sdxl=is_sdxl
                )
            else:  # realesrgan
                from upscale import upscale_image
                upscale_image(
                    input_path=str(Path(image_path).resolve()),
                    output_path=out_path,
                    scale=self.scale,
                    device=self.device,
                    tile=0,
                    tile_pad=self.tile_pad,
                    tile_width=self.tile_width,
                    tile_height=self.tile_height
                )
        except Exception as e:
            print(f"  [UPSCALE ERROR] {e}")
            import traceback
            traceback.print_exc()

    def shutdown(self, timeout: float = 30.0):
        self._stop = True
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=timeout)
        with self._lock:
            self._queue.clear()
        print("  [UPSCALE] Manager shutdown")

    def wait_for_completion(self, timeout: float = 300.0):
        if not self.enabled:
            return
        start = time.time()
        while (self.queue_size > 0 or self._busy) and (time.time() - start) < timeout:
            time.sleep(0.5)
        if self.queue_size > 0 or self._busy:
            print(f"  [UPSCALE] Warning: tasks still running after {timeout}s")
        else:
            print("  [UPSCALE] All tasks completed")

    @property
    def queue_size(self) -> int:
        with self._lock:
            return len(self._queue)
