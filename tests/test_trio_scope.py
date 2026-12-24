from backend.sample_quality import collection_quotas

import unittest

class CollectionQuotasScopeTest(unittest.TestCase):
    def setUp(self):
        # a: 独占tag，范围内；b: 与 c 重名（c 在范围外）；d: 独占tag，范围外
        self.chars = [
            {"id": "a", "danbooru_tag": "gundam_a", "mapping_work_status": "matched"},
            {"id": "b", "danbooru_tag": "shared_tag", "mapping_work_status": "matched"},
            {"id": "c", "danbooru_tag": "shared_tag", "mapping_work_status": "matched"},
            {"id": "d", "danbooru_tag": "other_d", "mapping_work_status": "matched"},
        ]
        self.support = {"a": {"train": set(range(10)), "val": {1}, "test": {1}},
                        "b": {"train": set(range(10)), "val": {1}, "test": {1}},
                        "d": {"train": set(range(10)), "val": {1}, "test": {1}}}

    def test_scope_restricts_ids(self):
        plan = collection_quotas(self.chars, self.support, {}, scope_ids={"a"})
        self.assertEqual([p["character_id"] for p in plan], ["a"])

    def test_duplicate_checked_against_full_library(self):
        # b 在范围内，但同名 c 在范围外 -> 仍被排除
        plan = collection_quotas(self.chars, self.support, {}, scope_ids={"a", "b"})
        self.assertNotIn("b", {p["character_id"] for p in plan})

    def test_empty_scope_returns_empty_not_leak(self):
        plan = collection_quotas(self.chars, self.support, {}, scope_ids=set())
        self.assertEqual(plan, [])

    def test_none_scope_keeps_behavior(self):
        plan = collection_quotas(self.chars, self.support, {}, scope_ids=None)
        self.assertEqual({p["character_id"] for p in plan}, {"a", "d"})

    def test_bad_scope_type_rejected(self):
        with self.assertRaises(TypeError):
            collection_quotas(self.chars, self.support, {}, scope_ids=["a"])

    def test_mistaken_identity_cannot_reenter_via_priority(self):
        from backend.sample_quality import support_by_character
        from scripts.prepare_dataset import prepare
        from pathlib import Path
        cid = "178065"
        candidate = dict(self.chars[0], id=cid, danbooru_tag="reed_(arknights)")
        rows = [dict(character_id=cid, group_id="g", split="train",
                     source_site="safebooru", path="images/blocked.jpg")]
        self.assertEqual(collection_quotas([candidate], {cid: self.support["a"]}, {},
                                           scope_ids={cid}, priority_ids={cid}), [])
        self.assertNotIn(cid, support_by_character(rows))
        selected, rejected, _ = prepare(rows, Path("."))
        self.assertEqual(selected, [])
        self.assertIn("reed_(arknights)", rejected[0]["reason"])

if __name__ == "__main__":
    unittest.main()
