# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

from fairseq2.metrics.text.bleu import DEFAULT_BLEU_TOKENIZER as DEFAULT_BLEU_TOKENIZER
from fairseq2.metrics.text.bleu import BleuMetric as BleuMetric
from fairseq2.metrics.text.char_3gram import (
    calculate_3gram_recall_score as calculate_3gram_recall_score,
)
from fairseq2.metrics.text.chrf import ChrfMetric as ChrfMetric
from fairseq2.metrics.text.em import calculate_em_score as calculate_em_score
from fairseq2.metrics.text.lang_consistency import LangIdConfig as LangIdConfig
from fairseq2.metrics.text.lang_consistency import (
    LangConsistencyChecker as LangConsistencyChecker,
)
from fairseq2.metrics.text.llm_judge import LlmJudge as LlmJudge
from fairseq2.metrics.text.llm_judge import LlmJudgeConfig as LlmJudgeConfig
from fairseq2.metrics.text.llm_judge import _load_api_key as _load_api_key
from fairseq2.metrics.text.llm_judge import _track_usage as _track_usage
from fairseq2.metrics.text.wer import WerMetric as WerMetric
