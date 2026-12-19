"""The whole-pipeline drawing step (run_detect synth --named-forms) with stand-in models: every product gets a 'named'
set, each drawing uses its form's own prompt, own and family forms both drawn."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_detect import StubFinder, StubInpainter, disc_img        # noqa: E402

REPO = Path(__file__).resolve().parent.parent


class Inp(StubInpainter):
    prompts = []

    def __init__(self):
        super().__init__(); Inp.prompts.clear()

    def add_lora(self, path, name):
        pass

    def __call__(self, image, region, prompt, **kw):
        Inp.prompts.append(prompt)
        return super().__call__(image, region, prompt)
