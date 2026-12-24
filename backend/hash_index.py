"""Exact 64-bit Hamming-distance index for near-duplicate grouping."""

class MultiIndexHash:
    """精确替代 BKTree：固定半径<=3 用 4×16-bit 分块倒排（鸽巢原理保证无假阴性）。
    API: add(value, index), query(value, radius) -> list[index]
    重复 hash 只保留第一次加入的 index（与原 BKTree 行为一致）。"""
    __slots__ = ("_buckets", "_first", "_unique")

    def __init__(self):
        # 4 张表，每张: chunk -> set(hash)
        self._buckets = [dict() for _ in range(4)]
        # hash -> first index
        self._first = {}
        # 所有唯一 hash 列表（radius>3 全量回退用）
        self._unique = []

    def add(self, value, index):
        if value in self._first:          # 重复 hash 只存第一 index
            return
        self._first[value] = index
        self._unique.append(value)
        for c in range(4):
            chunk = (value >> (16 * c)) & 0xFFFF
            b = self._buckets[c]
            s = b.get(chunk)
            if s is None:
                b[chunk] = s = set()
            s.add(value)

    def query(self, value, radius):
        if radius < 0:
            raise ValueError("radius must be >= 0")
        if radius > 3:
            # 保持完整行为：全量精确扫描（30万库约 0.1–0.3s，仍正确）
            out = []
            for h in self._unique:
                if (h ^ value).bit_count() <= radius:
                    out.append(self._first[h])
            return out
        # 鸽巢：<=3 位翻转分布在 4 块，至少 1 块完全相同
        candidates = None
        for c in range(4):
            s = self._buckets[c].get((value >> (16 * c)) & 0xFFFF)
            if s:
                candidates = s if candidates is None else candidates | s
        if not candidates:
            return []
        first = self._first
        return [first[h] for h in candidates
                if (h ^ value).bit_count() <= radius]

    def __len__(self):
        return len(self._unique)
