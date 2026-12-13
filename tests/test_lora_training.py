import unittest

from sklearn.model_selection import GroupShuffleSplit

from train_lora import grouped_split, validate_group_counts


class LoraTrainingTests(unittest.TestCase):
    def test_grouped_split_keeps_groups_disjoint_and_both_labels_present(self) -> None:
        examples = []
        for index in range(5):
            examples.extend(
                [
                    {
                        "label": 0,
                        "group_id": f"human-{index}",
                    },
                    {
                        "label": 1,
                        "group_id": f"ai-{index}",
                    },
                ]
            )

        train_indices, validation_indices = grouped_split(
            examples,
            GroupShuffleSplit,
        )
        training_groups = {
            examples[index]["group_id"] for index in train_indices
        }
        validation_groups = {
            examples[index]["group_id"] for index in validation_indices
        }
        self.assertTrue(training_groups.isdisjoint(validation_groups))
        self.assertEqual(
            {examples[index]["label"] for index in train_indices},
            {0, 1},
        )
        self.assertEqual(
            {examples[index]["label"] for index in validation_indices},
            {0, 1},
        )

    def test_training_refuses_too_few_independent_groups(self) -> None:
        examples = [
            {"label": label, "group_id": f"{label}-{index}"}
            for label in (0, 1)
            for index in range(4)
        ]
        with self.assertRaisesRegex(RuntimeError, "at least 5 distinct groups"):
            validate_group_counts(examples)


if __name__ == "__main__":
    unittest.main()
