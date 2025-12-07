# src/embeddings_index.py
import os, pickle
from typing import List, Optional, Dict, Any
import numpy as np
from sentence_transformers import SentenceTransformer
import faiss
from .config import EMBEDDING_MODEL, PERSIST_DIR_BASE

def _paths(base_dir):
    os.makedirs(base_dir, exist_ok=True)
    return {"index": os.path.join(base_dir, "faiss.index"),
            "docs": os.path.join(base_dir, "documents.pkl"),
            "metas": os.path.join(base_dir, "metadatas.pkl")}

class VectorIndex:
    def __init__(self, collection_name: str, persist_directory: Optional[str] = None):
        base = persist_directory or os.path.join(PERSIST_DIR_BASE + "_" + collection_name)
        self.base = base
        self.paths = _paths(self.base)
        self.model = SentenceTransformer(EMBEDDING_MODEL)
        self._index = None
        self._dim = None
        self.documents: List[str] = []
        self.metadatas: List[dict] = []
        # try load
        try:
            if os.path.exists(self.paths["index"]) and os.path.exists(self.paths["docs"]) and os.path.exists(self.paths["metas"]):
                with open(self.paths["docs"], "rb") as f: self.documents = pickle.load(f)
                with open(self.paths["metas"], "rb") as f: self.metadatas = pickle.load(f)
                self._index = faiss.read_index(self.paths["index"])
                self._dim = self._index.d
        except Exception:
            self._index = None; self.documents = []; self.metadatas = []

    def _init_index(self, dim:int):
        self._dim = dim
        self._index = faiss.IndexFlatIP(dim)

    def embed_texts(self, texts: List[str]):
        arr = self.model.encode(texts, convert_to_numpy=True, show_progress_bar=False)
        if arr.ndim == 1: arr = np.expand_dims(arr, 0)
        arr = arr.astype("float32")
        faiss.normalize_L2(arr)
        return arr

    def add_documents(self, texts: List[str], metadatas: Optional[List[dict]] = None, ids: Optional[List[str]] = None):
        if not texts: return
        embs = self.embed_texts(texts)
        n, dim = embs.shape
        if self._index is None:
            self._init_index(dim)
        self._index.add(embs)
        self.documents.extend(texts)
        self.metadatas.extend(metadatas if metadatas else [{}]*len(texts))
        # persist
        faiss.write_index(self._index, self.paths["index"])
        with open(self.paths["docs"], "wb") as f: pickle.dump(self.documents, f)
        with open(self.paths["metas"], "wb") as f: pickle.dump(self.metadatas, f)

    def query(self, query_text: str, n_results: int = 5) -> Dict[str, Any]:
        if self._index is None or len(self.documents) == 0:
            return {"documents": [], "metadatas": [], "distances": []}
        q = self.embed_texts([query_text])
        D, I = self._index.search(q, n_results)
        scores = D[0].tolist()
        idxs = I[0].tolist()
        docs = []
        metas = []
        for idx in idxs:
            if idx == -1:
                docs.append(""); metas.append({})
            else:
                docs.append(self.documents[idx] if 0<=idx<len(self.documents) else "")
                metas.append(self.metadatas[idx] if 0<=idx<len(self.metadatas) else {})
        return {"documents": docs, "metadatas": metas, "distances": scores}
