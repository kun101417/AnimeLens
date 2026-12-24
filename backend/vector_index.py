"""Vector index backend for AnimeLens.

Flat backends are exact (inner product on L2-normalized vectors).
HNSW is approximate, explicitly opt-in, and must be calibrated separately.
"""

import numpy as np

class VectorIndex:
    def __init__(self, normalized, backend="auto"):
        v = np.asarray(normalized, dtype=np.float32)
        if v.ndim != 2:
            raise ValueError("corpus must be 2-D")
        if v.shape[1] == 0 or not np.isfinite(v).all():
            raise ValueError("corpus empty or non-finite")
        self._vecs = v
        self.count, self.dimension = v.shape
        self._faiss = None
        self._class_count = None
        backend = str(backend).lower()
        if backend not in ("auto", "numpy", "faiss_flat", "faiss_hnsw"):
            raise ValueError("unknown backend: %s" % backend)
        if backend in ("auto", "faiss_flat", "faiss_hnsw"):
            try:
                import faiss  # lazy
                faiss.omp_set_num_threads(4)
                self._faiss = faiss
            except ImportError:
                if backend != "auto":
                    raise RuntimeError("faiss unavailable")
        if self._faiss is None or backend == "numpy":
            self.backend = "numpy"
            self._index = None
        else:
            f = self._faiss
            kind = "faiss_flat" if backend in ("auto", "faiss_flat") else "faiss_hnsw"
            if kind == "faiss_flat":
                self._index = f.IndexFlatIP(self.dimension)
            else:
                self._index = f.IndexHNSWFlat(self.dimension, 32, f.METRIC_INNER_PRODUCT)
                self._index.hnsw.efConstruction = 160
                self._index.hnsw.efSearch = 256
            if self.count:
                self._index.add(np.ascontiguousarray(self._vecs, dtype=np.float32))
            self.backend = kind

    def search(self, query, k):
        k = int(k)
        if k <= 0 or self.count == 0:
            return np.empty(0, dtype=np.int64)
        q = np.asarray(query, dtype=np.float32).reshape(-1)
        if q.shape[0] != self.dimension or not np.isfinite(q).all():
            raise ValueError("invalid query")
        n = np.linalg.norm(q)
        q = q / n if n > 0 else q
        k = min(k, self.count)
        if self._index is not None:
            _, idx = self._index.search(q.reshape(1, -1), k)
            idx = idx[0]
            out = idx[idx >= 0].astype(np.int64)
        else:
            sims = self._vecs @ q
            part = min(k * 4, self.count) if k * 4 >= self.count else k * 4
            if k < 64:
                sel = np.argpartition(-sims, part - 1)[:part]
                out = sel[np.argsort(-sims[sel], kind="stable")][:k]
            else:
                out = np.argsort(-sims, kind="stable")[:k]
        return out.astype(np.int64, copy=False)

    def shortlist(self, query, labels, budget, class_budget):
        labels = np.asarray(labels)
        budget, class_budget = int(budget), int(class_budget)
        if not (0 < budget <= 128 and 0 < class_budget <= 128):
            raise ValueError("budget/class_budget must be in 1..128")
        if labels.shape != (self.count,) or self.count == 0:
            raise ValueError("labels must match corpus size")
        if self._class_count is None:
            self._class_count = len(np.unique(labels))
        goal = min(class_budget, self._class_count)
        k = min(self.count, max(128, 4 * budget))
        while True:
            refs = self.search(query, min(k, self.count))
            if goal <= 1 or len(np.unique(labels[refs])) >= goal or k >= self.count:
                break
            k = min(self.count, k * 2)
        seen, reserved = set(), []
        for r in refs:
            c = labels[r]
            if c not in seen:
                seen.add(c)
                reserved.append(int(r))
                if len(seen) >= class_budget:
                    break
        chosen = list(reserved)
        picked = set(chosen)
        for r in refs:
            if len(chosen) >= budget:
                break
            if int(r) not in picked:
                picked.add(int(r))
                chosen.append(int(r))
        if len(chosen) < budget:  # fill from remaining rows
            for i in range(self.count):
                if len(chosen) >= budget:
                    break
                if i not in picked:
                    picked.add(i)
                    chosen.append(i)
        return np.array(chosen[:budget], dtype=np.int64)
