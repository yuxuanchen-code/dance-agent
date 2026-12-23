"""Qwen3 text embeddings and a reusable caption-vector index."""

import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile


ROOT = Path(__file__).resolve().parent
MODEL_ID = "Qwen/Qwen3-Embedding-0.6B"
MODEL_REVISION = "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3"
DEFAULT_MODEL_DIR = ROOT.parents[1] / "models" / "Qwen3-Embedding-0.6B"
CACHE_DIR = ROOT.parents[1] / "cache" / "motion_retrieval"
QUERY_INSTRUCTION = (
    "Given a description of a dance movement, retrieve captions of matching clips. "
    "Pay attention to the body part, left and right, direction, and order of actions."
)
STYLE_INSTRUCTION = (
    "Retrieve dance clips that fit the requested overall rhythm, amplitude, movement quality, "
    "relationship to the beat, or progression of movements."
)
MAX_LENGTH = 512


class QwenTextIndex:
    def __init__(self, captions: list[str], *, model_dir: Path | None, device: str,
                 style_captions: list[str] | None = None):
        self._captions = {False: captions, True: style_captions or captions}
        self._model_dir = model_dir
        self._device = device
        self._encoder = None
        self._vectors = {}

    def similarities(self, query: str, *, style: bool = False) -> list[float]:
        if self._encoder is None:
            self._encoder = QwenEncoder(self._model_dir, self._device)
        if style not in self._vectors:
            self._vectors[style] = self._encoder.caption_vectors(self._captions[style])
        instruction = STYLE_INSTRUCTION if style else QUERY_INSTRUCTION
        query_text = f"Instruct: {instruction}\nQuery: {query.strip()}"
        vector = self._encoder.encode([query_text])[0]
        return (self._vectors[style] @ vector).clip(0.0, 1.0).tolist()


class QwenEncoder:
    def __init__(self, model_dir: Path | None, device: str):
        try:
            import numpy as np
            import torch
            from transformers import AutoModel, AutoTokenizer
        except ImportError as error:
            raise RuntimeError("模型检索需要 PyTorch、NumPy 和 Transformers >= 4.51。") from error

        self.np = np
        self.torch = torch
        self.device = torch.device(device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("当前 Python 环境没有可用的 CUDA 设备。")
        dtype = torch.bfloat16 if self.device.type == "cuda" else torch.float32

        if model_dir is None and DEFAULT_MODEL_DIR.is_dir():
            model_dir = DEFAULT_MODEL_DIR
        if model_dir is None:
            checkpoint = MODEL_ID
            options = {"revision": MODEL_REVISION, "cache_dir": CACHE_DIR / "hub"}
            source = (MODEL_ID, MODEL_REVISION)
        else:
            model_dir = Path(model_dir).expanduser().resolve()
            if not model_dir.is_dir():
                raise ValueError(f"模型目录不存在：{model_dir}")
            checkpoint = str(model_dir)
            options = {"local_files_only": True}
            files = []
            for path in sorted(model_dir.iterdir()):
                if path.is_file() and path.suffix in (".json", ".txt", ".safetensors"):
                    stat = path.stat()
                    files.append((path.name, stat.st_size, stat.st_mtime_ns))
            source = (checkpoint, files)
        self.cache_key = (source, str(dtype), MAX_LENGTH)

        try:
            self.tokenizer = AutoTokenizer.from_pretrained(checkpoint, padding_side="left", **options)
            self.model = AutoModel.from_pretrained(
                checkpoint, torch_dtype=dtype, use_safetensors=True, **options
            ).eval().to(self.device)
        except (KeyError, OSError, ValueError) as error:
            raise RuntimeError(
                f"无法加载 {checkpoint}。请检查模型目录、下载连通性和 Transformers 版本。{error}"
            ) from error
        if self.model.config.model_type != "qwen3":
            raise ValueError(f"请提供 Qwen3 Embedding 模型目录，当前模型为 {self.model.config.model_type}。")

    def encode(self, texts: list[str], batch_size: int = 32):
        batches = []
        with self.torch.inference_mode():
            for start in range(0, len(texts), batch_size):
                inputs = self.tokenizer(
                    texts[start:start + batch_size],
                    padding=True,
                    truncation=True,
                    max_length=MAX_LENGTH,
                    return_tensors="pt",
                ).to(self.device)
                output = self.model(**inputs, use_cache=False).last_hidden_state
                # The final token belongs to the text because padding is on the left.
                vectors = self.torch.nn.functional.normalize(output[:, -1].float(), dim=-1)
                batches.append(vectors.cpu().numpy())
        return self.np.concatenate(batches, axis=0)

    def caption_vectors(self, captions: list[str]):
        key = json.dumps([self.cache_key, captions], ensure_ascii=False).encode("utf-8")
        index_dir = CACHE_DIR / "indexes"
        index_dir.mkdir(parents=True, exist_ok=True)
        index_path = index_dir / f"{hashlib.sha256(key).hexdigest()}.npy"
        try:
            vectors = self.np.load(index_path, allow_pickle=False)
            if (vectors.shape == (len(captions), self.model.config.hidden_size)
                    and vectors.dtype == self.np.float32 and self.np.isfinite(vectors).all()):
                return vectors
        except (OSError, ValueError):
            pass

        vectors = self.encode(captions)
        with NamedTemporaryFile(dir=index_dir, suffix=".npy", delete=False) as handle:
            temporary_path = Path(handle.name)
            try:
                self.np.save(handle, vectors, allow_pickle=False)
                handle.close()
                os.replace(temporary_path, index_path)
            finally:
                temporary_path.unlink(missing_ok=True)
        return vectors
