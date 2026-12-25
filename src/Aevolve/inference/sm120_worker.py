"""Evaluation-only SM120 fixed-reduction worker; no installed-package edits.

Physical CUDA_VISIBLE_DEVICES is supplied by shared configure_resources using
explicit AVAILABLE_GPUS and TARGET_GPUS/EDITOR_GPUS subsets. No allocation here.
Reuse upstream vLLM 0.11.2 fixed matmul kernels on RTX5090/PyTorch2.9, where the
upstream capability==100 guard otherwise skips them. Actual replay is required.
"""

import hashlib
import json
import os
from pathlib import Path

import torch
from vllm.v1.worker.gpu_worker import Worker


class StableSM120Worker(Worker):
    def init_device(self):
        super().init_device()
        from vllm.model_executor.layers import batch_invariant as bi

        cap = torch.cuda.get_device_capability(self.device)
        if cap != (12, 0) or not bi._batch_invariant_MODE:
            raise RuntimeError(f"Validated SM120 invariant worker required, got {cap}")
        operators = {
            "aten::mm": bi.mm_batch_invariant,
            "aten::addmm": bi.addmm_batch_invariant,
            "aten::matmul": bi.matmul_batch_invariant,
            "aten::linear": bi.linear_batch_invariant,
        }
        for name, implementation in operators.items():
            bi._batch_invariant_LIB.impl(name, implementation, "CUDA")
        # FA2 switches to a grouped-query decode specialization at max_q==1.
        # Mixed prefill/decode batches can therefore change the reduction path.
        # Keep max_q>=2 in both cases while preserving true cu_seqlens masks.
        from vllm.v1.attention.backends import flash_attn

        original_attention = flash_attn.flash_attn_varlen_func

        def invariant_fa2(*args, **kwargs):
            if kwargs.get("fa_version") != 2:
                raise RuntimeError("This local numerical protocol validates FA2 only")
            kwargs["max_seqlen_q"] = max(2, kwargs["max_seqlen_q"])
            return original_attention(*args, **kwargs)

        flash_attn.flash_attn_varlen_func = invariant_fa2
        record = dict(
            pid=os.getpid(),
            capability=list(cap),
            visible_gpus=os.environ["CUDA_VISIBLE_DEVICES"],
            operators=list(operators),
            fa2_min_max_query_length=2,
            worker_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            upstream_sha256=hashlib.sha256(Path(bi.__file__).read_bytes()).hexdigest(),
            torch_version=torch.__version__,
            tf32=torch.backends.cuda.matmul.allow_tf32,
            fp16_reduced=torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction,
            bf16_reduced=torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
        )
        directory = Path(os.environ["AEVOLVE_NUMERIC_AUDIT_DIR"])
        directory.mkdir(parents=True, exist_ok=True)
        (directory / f"worker_{os.getpid()}.json").write_text(json.dumps(record, indent=2) + "\n")
        print("AEVOLVE_SM120_FIXED_MATMUL " + json.dumps(record), flush=True)
