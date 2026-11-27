"""Preserve the conservative B route; use compact model-directed experiments on A/C."""

import compact_policy
import conservative_policy

TASKS = compact_policy.TASKS
predict = compact_policy.predict


def train(rnd):
    if rnd.dataset_key == "B":
        return conservative_policy.train(rnd)
    return compact_policy.train(rnd)
