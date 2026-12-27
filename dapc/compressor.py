from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import torch
from torch import Tensor
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer


@dataclass
class DAPCConfig:
    chunk_size: int = 1024
    target_len: Optional[int] = 2000
    keep_ratio: Optional[float] = None
    alpha: float = 1.0
    query_attn_type: str = "mean"
    budget_policy: str = "chunk"
    pos_prefix: str = " Pay more attention to key information about:"
    neg_prefix: str = " Pay attention to redundant information."


class DAPCCompressor:
    """Minimal DAPC implementation.

    DAPC scores each context token by contrasting positive query attention with a
    query-invariant negative prompt:

        score_i = A_i(C, q+) - alpha * A_i(C, q-)

    Attention is summed over all layers and heads, then pooled over suffix tokens.
    """

    def __init__(
        self,
        model_name: str,
        config: Optional[DAPCConfig] = None,
        device_map: Optional[str] = None,
        torch_dtype: Optional[str] = None,
        trust_remote_code: bool = False,
    ) -> None:
        self.model_name = model_name
        self.cfg = config or DAPCConfig()
        if device_map is None:
            device_map = "auto" if torch.cuda.is_available() else "cpu"
        if torch_dtype is None:
            torch_dtype = "auto" if torch.cuda.is_available() else "float32"

        hf_config = AutoConfig.from_pretrained(model_name, trust_remote_code=trust_remote_code)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=trust_remote_code)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id

        dtype = torch_dtype
        if torch_dtype == "float32":
            dtype = torch.float32
        elif torch_dtype == "float16":
            dtype = torch.float16
        elif torch_dtype == "bfloat16":
            dtype = torch.bfloat16

        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            config=hf_config,
            torch_dtype=dtype,
            device_map=device_map,
            trust_remote_code=trust_remote_code,
            attn_implementation="eager",
        )
        self.model.eval()

    def token_len(self, text: str) -> int:
        return len(self.tokenizer(text, add_special_tokens=False).input_ids)

    def chunk_text(self, text: str, chunk_size: Optional[int] = None) -> List[str]:
        chunk_size = chunk_size or self.cfg.chunk_size
        tokens = self.tokenizer.tokenize(text)
        if len(tokens) <= chunk_size:
            return [text]

        chunks: List[str] = []
        st = 0
        while st < len(tokens):
            ed = min(st + chunk_size, len(tokens))
            if ed < len(tokens):
                for j in range(ed - 1, st, -1):
                    if tokens[j] in {".", "\n"}:
                        ed = j + 1
                        break
            chunks.append(self.tokenizer.convert_tokens_to_string(tokens[st:ed]))
            st = ed
        return chunks

    def _resolve_query_pool(self, suffix_len: int, query_attn_type: str) -> tuple[int, str]:
        query_attn_type = (query_attn_type or "mean").lower()
        if query_attn_type == "last":
            return 1, "mean"
        if query_attn_type == "max":
            return max(1, suffix_len), "max"
        return max(1, suffix_len), "mean"

    @torch.inference_mode()
    def _prefill_context_cache(self, chunk_input_ids: Tensor):
        chunk_input_ids = chunk_input_ids.to(self.model.device)
        attention_mask = torch.ones_like(chunk_input_ids, device=self.model.device)
        outputs = self.model(
            input_ids=chunk_input_ids,
            attention_mask=attention_mask,
            use_cache=True,
            output_attentions=False,
            return_dict=True,
        )
        return outputs.past_key_values

    @torch.inference_mode()
    def _suffix_attention_to_context(
        self,
        suffix: str,
        context_cache,
        context_len: int,
        query_attn_type: Optional[str] = None,
    ) -> Tensor:
        suffix_len = self.token_len(suffix)
        if suffix_len == 0:
            return torch.zeros(context_len, dtype=torch.float32)
        last_n, agg = self._resolve_query_pool(
            suffix_len, query_attn_type or self.cfg.query_attn_type
        )
        suffix_inputs = self.tokenizer(
            suffix,
            return_tensors="pt",
            add_special_tokens=False,
        )
        suffix_input_ids = suffix_inputs["input_ids"].to(self.model.device)
        suffix_len = int(suffix_input_ids.size(1))
        attention_mask = torch.ones(
            (1, context_len + suffix_len),
            dtype=torch.long,
            device=self.model.device,
        )

        outputs = self.model(
            input_ids=suffix_input_ids,
            attention_mask=attention_mask,
            past_key_values=context_cache,
            use_cache=True,
            output_attentions=True,
            return_dict=True,
        )

        last_n = min(max(1, last_n), suffix_len)

        score = torch.zeros(context_len, dtype=torch.float32)
        for layer_attn in outputs.attentions:
            # With past_key_values, query length is suffix_len and key length is
            # context_len + suffix_len. We only score keys in the context span.
            query_to_context = layer_attn[0, :, -last_n:, :context_len].detach().float().cpu()
            if agg == "max":
                per_head = query_to_context.max(dim=1).values
            else:
                per_head = query_to_context.mean(dim=1)
            score += per_head.sum(dim=0)

        del outputs
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return score

    @torch.inference_mode()
    def _attention_to_context(
        self,
        context: str,
        suffix: str,
        context_len: int,
        query_attn_type: Optional[str] = None,
    ) -> Tensor:
        """Compatibility path: prefill context once, then score one suffix."""
        input_ids = self.tokenizer(context, return_tensors="pt", add_special_tokens=False)["input_ids"]
        cache = self._prefill_context_cache(input_ids)
        return self._suffix_attention_to_context(suffix, cache, context_len, query_attn_type)

    def score_chunk(
        self,
        chunk: str,
        question: str,
        pos_prefix: Optional[str] = None,
        neg_prefix: Optional[str] = None,
        alpha: Optional[float] = None,
        query_attn_type: Optional[str] = None,
    ) -> Dict[str, List[float]]:
        input_ids = self.tokenizer(chunk, return_tensors="pt", add_special_tokens=False)["input_ids"]
        chunk_ids = input_ids[0].tolist()
        context_len = len(chunk_ids)

        pos_prefix = self.cfg.pos_prefix if pos_prefix is None else pos_prefix
        neg_prefix = self.cfg.neg_prefix if neg_prefix is None else neg_prefix
        alpha = self.cfg.alpha if alpha is None else alpha

        pos_suffix = f"{pos_prefix} {question} " if pos_prefix.strip() else f" {question} "
        neg_suffix = f" {neg_prefix.strip()} " if neg_prefix.strip() else " "

        context_cache = self._prefill_context_cache(input_ids)
        pos = self._suffix_attention_to_context(
            pos_suffix, context_cache, context_len, query_attn_type
        )
        neg = self._suffix_attention_to_context(
            neg_suffix, context_cache, context_len, query_attn_type
        )
        score = pos - float(alpha) * neg

        return {
            "tokens": chunk_ids,
            "scores": score.tolist(),
            "scores_pos": pos.tolist(),
            "scores_neg": neg.tolist(),
        }

    def score_context(self, context: str, question: str) -> Dict[str, object]:
        chunks = self.chunk_text(context, self.cfg.chunk_size)
        original_tokens: List[int] = []
        scores: List[List[float]] = []
        scores_pos: List[List[float]] = []
        scores_neg: List[List[float]] = []

        for chunk in chunks:
            out = self.score_chunk(chunk, question)
            original_tokens.extend(out["tokens"])
            scores.append(out["scores"])
            scores_pos.append(out["scores_pos"])
            scores_neg.append(out["scores_neg"])

        return {
            "method": "dapc",
            "chunk_size": self.cfg.chunk_size,
            "query_attn_type": self.cfg.query_attn_type,
            "alpha": self.cfg.alpha,
            "pos_prefix": self.cfg.pos_prefix,
            "neg_prefix": self.cfg.neg_prefix,
            "original_tokens": original_tokens,
            "scores": scores,
            "scores_pos": scores_pos,
            "scores_neg": scores_neg,
        }

    def compress_from_scores(
        self,
        original_tokens: Sequence[int],
        scores: Sequence[Sequence[float]],
        target_len: Optional[int] = None,
        keep_ratio: Optional[float] = None,
        budget_policy: Optional[str] = None,
    ) -> Dict[str, object]:
        target_len = self.cfg.target_len if target_len is None else target_len
        keep_ratio = self.cfg.keep_ratio if keep_ratio is None else keep_ratio
        budget_policy = budget_policy or self.cfg.budget_policy
        if budget_policy not in {"chunk", "global"}:
            raise ValueError("budget_policy must be 'chunk' or 'global'")

        total_len = len(original_tokens)
        if keep_ratio is not None:
            total_budget = max(1, int(total_len * keep_ratio))
        elif target_len is not None:
            total_budget = max(1, min(int(target_len), total_len))
        else:
            total_budget = total_len

        selected_positions: List[int] = []
        if budget_policy == "global":
            flat_scores = [float(x) for chunk in scores for x in chunk]
            top = sorted(range(total_len), key=lambda i: flat_scores[i], reverse=True)[:total_budget]
            selected_positions = sorted(top)
        else:
            shift = 0
            for chunk_scores in scores:
                chunk_len = len(chunk_scores)
                if chunk_len == 0:
                    continue
                k = max(1, int(total_budget * chunk_len / max(total_len, 1)))
                k = min(k, chunk_len)
                top = sorted(range(chunk_len), key=lambda i: chunk_scores[i], reverse=True)[:k]
                selected_positions.extend(shift + i for i in sorted(top))
                shift += chunk_len

        selected_ids = [int(original_tokens[i]) for i in selected_positions]
        return {
            "compressed_prompt": self.tokenizer.decode(selected_ids, skip_special_tokens=False),
            "selected_positions": selected_positions,
            "kept_tokens": len(selected_ids),
            "original_len": total_len,
            "actual_ratio": len(selected_ids) / max(total_len, 1),
            "budget_policy": budget_policy,
        }

    def compress(self, context: str, question: str) -> Dict[str, object]:
        scored = self.score_context(context, question)
        selected = self.compress_from_scores(scored["original_tokens"], scored["scores"])
        return {**scored, **selected}
