"""Optional local all-MiniLM-L6-v2 ONNX encoder. No downloads at import or init."""
from __future__ import annotations

from .embedding import cosine


class MiniLMEncoder:
    dim = 384
    cosine = staticmethod(cosine)

    def __init__(self, model_path: str, tokenizer_path: str) -> None:
        import onnxruntime as ort
        from tokenizers import Tokenizer

        self.tokenizer = Tokenizer.from_file(tokenizer_path)
        self.tokenizer.enable_truncation(max_length=256)
        # One sentence per inference. Mean pooling can omit the padding mask.
        self.tokenizer.no_padding()
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        self.session = ort.InferenceSession(
            model_path, options, providers=["CPUExecutionProvider"]
        )
        if self.session.get_outputs()[0].shape[-1] != self.dim:
            raise ValueError("Expected all-MiniLM-L6-v2 token embeddings (384 dimensions)")

    def embed(self, text: str) -> list[float]:
        import numpy as np

        tokens = self.tokenizer.encode(text)
        inputs = {
            "input_ids": np.asarray([tokens.ids], dtype=np.int64),
            "attention_mask": np.asarray([tokens.attention_mask], dtype=np.int64),
            "token_type_ids": np.asarray([tokens.type_ids], dtype=np.int64),
        }
        hidden = self.session.run(None, inputs)[0]
        vector = hidden[0].mean(axis=0)
        return (vector / max(float(np.linalg.norm(vector)), 1e-12)).tolist()
