"""Optional Hugging Face LLM repair planner for V2.2."""

from __future__ import annotations

import warnings

import pandas as pd

from clean_mas.agents.planners import (
    build_constraint_suggestion_prompt,
    build_repair_planner_prompt,
    deterministic_repair_planner,
    parse_constraint_suggestions_safely,
    parse_json_safely,
    sanitize_repair_candidates,
)
from clean_mas.config import ALLOWED_OPERATIONS


class HuggingFaceLLMPlanner:
    """JSON-only repair planner backed by an instruction-tuned HF model.

    The class is intentionally conservative:
    - It never executes code.
    - It returns only candidates from the allowed operation library.
    - It falls back to the deterministic planner when loading/generation fails.
    """

    def __init__(
        self,
        model_name: str,
        max_new_tokens: int = 512,
        use_4bit: bool = False,
        device: str = "auto",
        trust_remote_code: bool = False,
        use_cache: bool = True,
        fallback_to_deterministic: bool = True,
        fallback_on_empty_candidates: bool = False,
        self_consistency_samples: int = 1,
        self_consistency_temperature: float = 0.2,
    ) -> None:
        self.model_name = model_name
        self.max_new_tokens = max_new_tokens
        self.use_4bit = use_4bit
        self.requested_device = device
        self.resolved_device = "unknown"
        self.trust_remote_code = trust_remote_code
        self.use_cache = use_cache
        self.fallback_to_deterministic = fallback_to_deterministic
        self.fallback_on_empty_candidates = fallback_on_empty_candidates
        self.self_consistency_samples = max(1, int(self_consistency_samples))
        self.self_consistency_temperature = float(self_consistency_temperature)
        self.calls = 0
        self.failures = 0
        self.last_raw_output = ""
        self.last_error = ""
        self.events: list[dict] = []
        self.load_failed = False
        self.tokenizer = None
        self.model = None
        self._load_model()

    def _record_event(
        self,
        status: str,
        error: str = "",
        raw_output: str = "",
        parsed_count: int = 0,
        sanitized_count: int = 0,
    ) -> None:
        self.events.append(
            {
                "call_index": self.calls,
                "status": status,
                "error": error,
                "parsed_candidate_count": parsed_count,
                "sanitized_candidate_count": sanitized_count,
                "raw_output_excerpt": raw_output[:2000],
            }
        )
        self.events = self.events[-100:]

    def _resolve_device(self, torch) -> str:
        requested = self.requested_device.lower()
        if requested in {"cpu", "cuda"}:
            return requested
        if not torch.cuda.is_available():
            return "cpu"
        major, _minor = torch.cuda.get_device_capability(0)
        if major < 7:
            warnings.warn(
                "CUDA GPU capability is below sm_70; forcing CPU to avoid incompatible PyTorch kernels. "
                "For real LLM speed on Kaggle, switch accelerator to T4 or newer."
            )
            return "cpu"
        return "cuda"

    def _load_model(self) -> None:
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer

            self.tokenizer = AutoTokenizer.from_pretrained(
                self.model_name,
                trust_remote_code=self.trust_remote_code,
            )
            self.resolved_device = self._resolve_device(torch)
            kwargs = {
                "trust_remote_code": self.trust_remote_code,
                "attn_implementation": "eager",
            }
            if self.resolved_device == "cuda":
                kwargs["device_map"] = "auto"
            if self.use_4bit and self.resolved_device == "cuda":
                try:
                    from transformers import BitsAndBytesConfig

                    kwargs["quantization_config"] = BitsAndBytesConfig(
                        load_in_4bit=True,
                        bnb_4bit_compute_dtype=torch.float16,
                        bnb_4bit_quant_type="nf4",
                    )
                except Exception as exc:
                    warnings.warn(f"4-bit quantization unavailable, loading normally: {exc}")
            else:
                kwargs["dtype"] = torch.float16 if self.resolved_device == "cuda" else torch.float32

            self.model = AutoModelForCausalLM.from_pretrained(self.model_name, **kwargs)
            if self.resolved_device == "cpu":
                self.model.to("cpu")
            if hasattr(self.model, "config"):
                self.model.config.use_cache = self.use_cache
            self.model.eval()
            self.load_failed = False
        except Exception as exc:
            self.last_error = str(exc)
            self.load_failed = True
            self.failures += 1
            if not self.fallback_to_deterministic:
                raise
            warnings.warn(f"LLM planner load failed; using deterministic fallback: {exc}")

    def _format_prompt(self, prompt: str) -> str:
        if self.tokenizer is None:
            return prompt
        messages = [
            {
                "role": "system",
                "content": "You are a strict JSON-producing data cleaning repair planner.",
            },
            {"role": "user", "content": prompt},
        ]
        try:
            return self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        except Exception:
            return prompt

    def generate(self, prompt: str, do_sample: bool = False) -> str:
        if self.model is None or self.tokenizer is None:
            raise RuntimeError("LLM model is not loaded")
        import torch

        formatted = self._format_prompt(prompt)
        inputs = self.tokenizer([formatted], return_tensors="pt").to(self.model.device)
        generate_kwargs = {
            "max_new_tokens": self.max_new_tokens,
            "do_sample": do_sample,
            "use_cache": self.use_cache,
            "pad_token_id": self.tokenizer.eos_token_id,
        }
        if do_sample:
            generate_kwargs["temperature"] = self.self_consistency_temperature
            generate_kwargs["top_p"] = 0.9
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                **generate_kwargs,
            )
        generated = outputs[0][inputs.input_ids.shape[-1] :]
        return self.tokenizer.decode(generated, skip_special_tokens=True)

    def _dedupe_candidates(self, candidates: list[dict]) -> list[dict]:
        deduped: list[dict] = []
        seen: set[str] = set()
        for candidate in candidates:
            key = str(
                {
                    "operation": candidate.get("operation"),
                    "column": candidate.get("column"),
                    "parameters": candidate.get("parameters") or {},
                }
            )
            if key in seen:
                continue
            seen.add(key)
            deduped.append(candidate)
        return deduped

    def __call__(self, profile: dict, X: pd.DataFrame | None = None) -> list[dict]:
        if X is None:
            return []
        if self.model is None or self.tokenizer is None:
            self.calls += 1
            self.failures += 1
            self._record_event(
                "fallback_model_not_loaded",
                error=self.last_error or "LLM model is not loaded",
            )
            return deterministic_repair_planner(profile, X) if self.fallback_to_deterministic else []

        prompt = build_repair_planner_prompt(profile, ALLOWED_OPERATIONS)
        try:
            self.calls += 1
            raw_outputs: list[str] = []
            candidates: list[dict] = []
            parse_errors: list[str] = []
            for sample_idx in range(self.self_consistency_samples):
                raw = self.generate(prompt, do_sample=self.self_consistency_samples > 1)
                raw_outputs.append(raw)
                parsed = parse_json_safely(raw)
                if "parse_error" in parsed:
                    parse_errors.append(parsed["parse_error"])
                    continue
                sample_candidates = parsed.get("repair_candidates", [])
                if not isinstance(sample_candidates, list):
                    parse_errors.append("repair_candidates is not a list")
                    continue
                candidates.extend(sample_candidates)
            self.last_raw_output = "\n---SAMPLE---\n".join(raw_outputs)
            if not candidates:
                raise ValueError("; ".join(parse_errors) if parse_errors else "LLM produced no candidates")
            candidates = self._dedupe_candidates(candidates)
            sanitized = sanitize_repair_candidates(candidates, X)
            if sanitized:
                dropped = max(0, len(candidates) - len(sanitized))
                self._record_event(
                    "llm_success",
                    raw_output=self.last_raw_output,
                    parsed_count=len(candidates),
                    sanitized_count=len(sanitized),
                    error=f"dropped_by_sanitizer={dropped}" if dropped else "",
                )
                return sanitized
            self._record_event(
                "fallback_no_executable_candidates",
                error="LLM produced no executable candidates",
                raw_output=self.last_raw_output,
                parsed_count=len(candidates),
                sanitized_count=0,
            )
            if not self.fallback_on_empty_candidates:
                return []
            raise ValueError("LLM produced no executable candidates")
        except Exception as exc:
            self.last_error = str(exc)
            self.failures += 1
            if not self.events or self.events[-1].get("call_index") != self.calls:
                self._record_event("fallback_error", error=str(exc), raw_output=self.last_raw_output)
            if self.fallback_to_deterministic:
                return deterministic_repair_planner(profile, X)
            return []

    def suggest_constraints(self, profile: dict) -> list[dict]:
        """Ask the LLM for constraint suggestions without applying repairs."""
        if self.model is None or self.tokenizer is None:
            self.calls += 1
            self.failures += 1
            self._record_event(
                "constraint_suggestion_model_not_loaded",
                error=self.last_error or "LLM model is not loaded",
            )
            return []

        prompt = build_constraint_suggestion_prompt(profile)
        try:
            self.calls += 1
            raw = self.generate(prompt, do_sample=False)
            self.last_raw_output = raw
            parsed = parse_constraint_suggestions_safely(raw)
            suggestions = parsed.get("constraint_suggestions", [])
            if not isinstance(suggestions, list):
                raise ValueError("constraint_suggestions is not a list")
            clean_suggestions: list[dict] = []
            for item in suggestions:
                if not isinstance(item, dict):
                    continue
                confidence = item.get("confidence", 0.0)
                try:
                    confidence = max(0.0, min(1.0, float(confidence)))
                except Exception:
                    confidence = 0.0
                clean_suggestions.append(
                    {
                        "constraint_type": item.get("constraint_type"),
                        "column": item.get("column"),
                        "description": str(item.get("description", ""))[:500],
                        "evidence": str(item.get("evidence", ""))[:500],
                        "confidence": confidence,
                        "risk": item.get("risk", "medium"),
                    }
                )
            self._record_event(
                "constraint_suggestion_success",
                raw_output=raw,
                parsed_count=len(suggestions),
                sanitized_count=len(clean_suggestions),
            )
            return clean_suggestions
        except Exception as exc:
            self.last_error = str(exc)
            self.failures += 1
            self._record_event(
                "constraint_suggestion_error",
                error=str(exc),
                raw_output=self.last_raw_output,
            )
            return []
