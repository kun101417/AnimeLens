import random
from backend.hash_index import MultiIndexHash
from scripts.prepare_dataset import BKTree, UnionFind


def test_hash_results_equal_original_for_clustered_and_extreme_values():
    rng=random.Random(42)
    bases=[0,2**64-1]+[rng.getrandbits(64) for _ in range(100)]
    values=bases[:]
    for base in bases:
        for radius in range(1,6):
            mask=sum(1<<i for i in rng.sample(range(64),radius))
            values.append(base^mask)
    values+=values[:30]
    rng.shuffle(values)
    before=BKTree();after=MultiIndexHash()
    for i,value in enumerate(values):
        for radius in [0,1,2,3,4,64]:
            assert set(before.query(value,radius))==set(after.query(value,radius))
        before.add(value,i)
        after.add(value,i)
    assert len(after)==len(set(values))


def test_group_memberships_equal():
    rng=random.Random(17)
    values=[rng.getrandbits(64) for _ in range(400)]
    values.extend(value^(1<<rng.randrange(64)) for value in values[:200])
    values.extend(values[:50])
    def groups(cls):
        tree=cls();uf=UnionFind(len(values))
        for i,v in enumerate(values):
            for old in tree.query(v,3):uf.union(i,old)
            tree.add(v,i)
        g={}
        for i in range(len(values)):g.setdefault(uf.find(i),[]).append(i)
        return sorted(tuple(x) for x in g.values())
    assert groups(BKTree)==groups(MultiIndexHash)
