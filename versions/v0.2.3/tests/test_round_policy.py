import unittest

from contest_submission import (experiment_key, experiment_menu, object_from_reply, recipes,
                                validation_pair)


class RoundPolicyTests(unittest.TestCase):
    def setUp(self):
        self.context = {"dataset": "A", "parent_sha256": "p1", "train_sha256": "t1",
                        "validation_sha256": "v1", "trainer_sha256": "src1", "seed": 42, "stage_id": "first"}

    def test_experiment_fingerprint_only_excludes_exact_repeats(self):
        recipe = recipes("A")["cautious"]
        key = experiment_key(self.context, recipe)
        journal = [{"measurements": [{"experiment_key": key}]}]
        self.assertNotIn("cautious", experiment_menu("A", self.context, journal)[0])
        for field in ("parent_sha256", "train_sha256", "validation_sha256", "trainer_sha256", "seed"):
            with self.subTest(field=field):
                changed = {**self.context, field: "changed"}
                self.assertIn("cautious", experiment_menu("A", changed, journal)[0])

    def test_same_stage_uses_a_complete_pair_or_two_local_measurements(self):
        local = {"before": {"macro_f1": .55}, "after": {"macro_f1": .65}}
        frame = {"current_validation": {"metrics": {"macro_f1": .5}}}
        candidate = {"summary": {"metrics": {"macro_f1": .6}}}
        compare = lambda result: validation_pair(frame, result, local, "macro_f1", self.context, self.context)
        self.assertEqual(compare(candidate), (.5, .6, "platform_public_validation"))
        self.assertEqual(compare({}), (.55, .65, "local_public_validation"))

    def test_stage_or_projection_change_never_uses_stale_parent_score(self):
        local = {"before": {"macro_f1": .55}, "after": {"macro_f1": .65}}
        frame = {"current_validation": {"metrics": {"macro_f1": .99}}}
        candidate = {"summary": {"metrics": {"macro_f1": .6}}}
        for changed in ({**self.context, "stage_id": "second"}, {**self.context, "validation_sha256": "v2"}):
            with self.subTest(changed=changed):
                measured = validation_pair(frame, candidate, local, "macro_f1", changed, self.context)
                self.assertEqual(measured, (.55, .65, "local_current_projection"))

    def test_model_output_can_be_missing_truncated_or_fenced(self):
        for content in ("", None, '{"recipe_ids": ["fine",', '{"choice":"candidate"}'):
            with self.subTest(content=content):
                self.assertEqual(object_from_reply(content, "recipe_ids"), {})
        content = 'Example: {"recipe_ids":[]}. Final:\n```json\n{"recipe_ids":["fine"]}\n```'
        self.assertEqual(object_from_reply(content, "recipe_ids"), {"recipe_ids": ["fine"]})


if __name__ == "__main__":
    unittest.main()
