# Copyright 2026 Jayce-Ping
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""VeOmni rollout adapter for Qwen-Image.

Current scope is runtime engine compatibility in Flow-Factory:
- `train.model_engine=veomni` switches to this adapter for `model_type=qwen-image`.
- Fallback behavior intentionally reuses the existing diffusers Qwen-Image
  implementation when `vllm_omni` runtime is unavailable.

This mirrors VeRL-Omni's engine-switching pattern while keeping Flow-Factory
stable in environments without `vllm_omni` installed.
"""

from __future__ import annotations

from accelerate import Accelerator

from ...hparams import Arguments
from ...utils.logger_utils import setup_logger
from .qwen_image import QwenImageAdapter

logger = setup_logger(__name__)


class VeOmniQwenImageAdapter(QwenImageAdapter):
    """Qwen-Image adapter entrypoint for `train.model_engine=veomni`.

    For now, this class keeps behavior identical to :class:`QwenImageAdapter`
    and only provides engine-level dispatch + explicit environment diagnostics.
    """

    def __init__(self, config: Arguments, accelerator: Accelerator):
        super().__init__(config=config, accelerator=accelerator)

        try:
            import vllm_omni  # noqa: F401

            logger.info(
                "VeOmni engine selected for Qwen-Image. "
                "Using VeOmni adapter entrypoint with available `vllm_omni` runtime."
            )
        except ImportError:
            logger.warning(
                "VeOmni engine selected for Qwen-Image but `vllm_omni` is not installed. "
                "Falling back to diffusers execution path in VeOmni adapter."
            )

