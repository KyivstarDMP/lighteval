# MIT License

# Copyright (c) 2024 The HuggingFace Team

# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:

# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.

# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

import math

import pytest

from lighteval.logging.info_loggers import MetricsLogger


def test_average_and_all_rows_combine_subtask_stderrs_in_quadrature():
    # The `_average` and `all` rows are unweighted means of G subtask scores computed on disjoint samples,
    # so their standard error is sqrt(sum_i stderr_i**2) / G, not the mean of the subtask stderrs.
    logger = MetricsLogger()
    subtasks = {
        "mmlu:anatomy|5": {"acc": 0.5, "acc_stderr": 0.05},
        "mmlu:astronomy|5": {"acc": 0.7, "acc_stderr": 0.03},
        "mmlu:virology|5": {"acc": 0.6, "acc_stderr": 0.04},
    }
    for task, metrics in subtasks.items():
        logger.metric_aggregated[task] = dict(metrics)

    logger.aggregate(task_dict={}, bootstrap_iters=1000)

    expected_stderr = math.sqrt(0.05**2 + 0.03**2 + 0.04**2) / 3
    for row in ("mmlu:_average|5", "all"):
        assert logger.metric_aggregated[row]["acc"] == pytest.approx(0.6)
        assert logger.metric_aggregated[row]["acc_stderr"] == pytest.approx(expected_stderr)


def _aggregated(subtasks: dict[str, dict[str, float]]) -> MetricsLogger:
    logger = MetricsLogger()
    for task, metrics in subtasks.items():
        logger.metric_aggregated[task].update(metrics)
    logger.aggregate(task_dict={}, bootstrap_iters=1000)
    return logger


@pytest.mark.parametrize("order", [("many", "one"), ("one", "many")])
def test_an_average_has_a_stderr_only_when_every_subtask_has_one(order):
    # A subtask with one sample has no stderr. Counting it as 0 would report an error that is too small, and which
    # subtask comes first must not matter.
    subtasks = {"many": {"acc": 0.5, "acc_stderr": 0.5}, "one": {"acc": 1.0}}

    logger = _aggregated({f"bench:{name}|0": subtasks[name] for name in order})

    for row in ("bench:_average|0", "all"):
        assert dict(logger.metric_aggregated[row]) == {"acc": pytest.approx(0.75)}


def test_a_metric_only_one_subtask_has_is_not_averaged_or_added_to_the_others():
    # GPQA's subtasks are scored with different metrics: a metric a subtask doesn't have isn't a score of 0.
    main = {"extractive_match": 0.4, "extractive_match_stderr": 0.02, "shared": 0.2}
    diamond = {"pass@k": 0.3, "pass@k_stderr": 0.03, "shared": 0.6}

    logger = _aggregated({"gpqa:main|0": main, "gpqa:diamond|0": diamond})

    assert dict(logger.metric_aggregated["gpqa:main|0"]) == main
    assert dict(logger.metric_aggregated["gpqa:diamond|0"]) == diamond
    assert logger.metric_aggregated["gpqa:_average|0"] == {"shared": pytest.approx(0.4)}


def test_subtasks_without_a_common_metric_get_no_average_row():
    logger = _aggregated({"gpqa:main|0": {"extractive_match": 0.4}, "gpqa:diamond|0": {"pass@k": 0.3}})

    assert "gpqa:_average|0" not in logger.metric_aggregated
