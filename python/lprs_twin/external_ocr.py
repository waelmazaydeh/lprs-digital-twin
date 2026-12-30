"""Independently trained scene-text recogniser (PP-OCRv3, ONNX weights shipped in the rapidocr-onnxruntime 1.2.3 wheel).
It was not trained or tuned in this work and never saw the rendered plates."""
import importlib.util
import os
from pathlib import Path
import cv2
import numpy as np

SYMBOLS = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
_S = None


def _session():
    global _S
    if _S is None:
        import onnxruntime as ort
        root = os.environ.get("RAPIDOCR_DIR") or Path(importlib.util.find_spec("rapidocr_onnxruntime").origin).parent
        o = ort.SessionOptions(); o.intra_op_num_threads = 1
        s = ort.InferenceSession(str(Path(root) / "models/ch_PP-OCRv3_rec_infer.onnx"), o, providers=["CPUExecutionProvider"])
        keys = [""] + s.get_modelmeta().custom_metadata_map["character"].splitlines() + [" "]
        # every class that reads as one of the 36 plate symbols (lower case folds to upper case)
        _S = s, keys, [SYMBOLS.find(k.upper()) if len(k) == 1 else -1 for k in keys]
    return _S


def read(crops, batch=16):
    """BGR crops -> list of (symbol indices, confidence per symbol). Greedy CTC decoding; non-plate symbols are dropped."""
    s, keys, fold = _session()
    out = []
    for b in range(0, len(crops), batch):
        part = crops[b:b + batch]
        W = [max(int(np.ceil(48 * c.shape[1] / c.shape[0])), 16) for c in part]
        x = np.zeros((len(part), 3, 48, max(max(W), 320)), np.float32)
        for i, (c, w) in enumerate(zip(part, W)):
            x[i, :, :, :w] = (cv2.resize(c, (w, 48)).astype(np.float32) / 127.5 - 1).transpose(2, 0, 1)
        p = s.run(None, {s.get_inputs()[0].name: x})[0]
        for q in p:
            k = q.argmax(1)
            keep = [t for t in range(len(k)) if k[t] and (t == 0 or k[t - 1] != k[t]) and fold[k[t]] >= 0]
            out.append((np.array([fold[k[t]] for t in keep], int), np.array([q[t, k[t]] for t in keep], float)))
    return out


# the 1990-2018 Brazilian format is three letters followed by four digits
_TO_LETTER = {0: 24, 1: 18, 2: 35, 4: 10, 5: 28, 6: 16, 8: 11}                       # 0->O 1->I 2->Z 4->A 5->S 6->G 8->B
_TO_DIGIT = {24: 0, 13: 0, 26: 0, 18: 1, 21: 1, 35: 2, 10: 4, 28: 5, 16: 6, 11: 8, 29: 7}   # O D Q I L Z A S G B T


def apply_br_syntax(chars):
    """Resolve letter/digit look-alikes by position. Returns None when the length is not seven."""
    if len(chars) != 7:
        return None
    return np.array([_TO_LETTER.get(int(c), int(c)) if i < 3 else _TO_DIGIT.get(int(c), int(c)) for i, c in enumerate(chars)])
