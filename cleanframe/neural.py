import hashlib
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np


MODEL_SHA256 = "1faef5301d78db7dda502fe59966957ec4b79dd64e16f03ed96913c7a4eb68d6"
MODEL_PATH = Path(__file__).resolve().parent.parent / ".cleanframe" / "models" / "lama.onnx"


@lru_cache(maxsize=1)
def load_model():
    import onnxruntime

    if not MODEL_PATH.is_file():
        raise ValueError("Install the reconstruction model with Install-Reconstruction.ps1.")
    with MODEL_PATH.open("rb") as file:
        if hashlib.file_digest(file, "sha256").hexdigest() != MODEL_SHA256:
            raise ValueError("The reconstruction model checksum failed. Reinstall the model.")
    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = 4
    return onnxruntime.InferenceSession(str(MODEL_PATH), sess_options=options,
                                         providers=["CPUExecutionProvider"])


def infer(image, mask, session):
    height, width = mask.shape
    scale = 512 / max(height, width)
    target = (max(1, round(width * scale)), max(1, round(height * scale)))
    rgb = cv2.resize(image, target, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    binary = cv2.resize(mask, target, interpolation=cv2.INTER_NEAREST)
    right, bottom = 512 - target[0], 512 - target[1]
    rgb = cv2.copyMakeBorder(rgb, 0, bottom, 0, right, cv2.BORDER_REFLECT_101)
    binary = cv2.copyMakeBorder(binary, 0, bottom, 0, right, cv2.BORDER_REFLECT_101)
    normalized = np.ascontiguousarray(rgb.transpose(2, 0, 1)[None], dtype=np.float32) / 255
    selected = np.ascontiguousarray(binary[None, None] != 0, dtype=np.float32)
    image_input, mask_input = session.get_inputs()
    prediction, = session.run(None, {image_input.name: normalized, mask_input.name: selected})
    prediction = prediction[0, :, :target[1], :target[0]].transpose(1, 2, 0)
    # This export returns RGB in byte range despite its normalized input.
    prediction = np.uint8(np.rint(prediction.clip(0, 255)))
    return cv2.resize(prediction, (width, height), interpolation=cv2.INTER_LINEAR)


class Reconstruction:
    """Reuse the previous prediction only while the same nearby scene stays in view."""

    def __init__(self):
        self.model = load_model()
        self.mask_token = None
        self.previous_context = None
        self.previous_result = None
        self.inferences = 0

    def __call__(self, image, mask, bounds, token, harmonize):
        context = cv2.resize(image, (96, 96), interpolation=cv2.INTER_AREA)
        if self.mask_token is token and self.previous_context is not None:
            difference = cv2.absdiff(context, self.previous_context)
            if difference.mean() < 1.3 and (difference >= 10).mean() < 0.008:
                return self.previous_result
        output = infer(image, mask, self.model)
        left, top, right, bottom = bounds
        self.mask_token = token
        self.previous_context = context
        self.previous_result = harmonize(image, mask, bounds, output[top:bottom, left:right].astype(np.float32))
        self.inferences += 1
        return self.previous_result
