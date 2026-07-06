import os
import re
import json
import time
from dataclasses import dataclass
from typing import Any, Dict, Optional, List
from .config import API_KEYS

from google import genai
from google.genai import types
from groq import Groq

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM


def build_taxonomy_prompt(
    num_intents=32,
    domain_context=(
        "Music listening and playlist creation contexts. "
        "Psychological intents are internal goals/functions such as emotion regulation, motivation, cognition, "
        "identity, social connection, arousal modulation, focus, mood repair, nostalgia, etc."
    ),
    variant=1,
):
    requirements = [
        f"Define exactly {num_intents} intents.",
        "Each intent MUST be a psychological listening function (emotion, motivation, cognition, identity, regulation, social).",
        "DO NOT use genres (e.g., rock, techno), eras (e.g., 90s), artists, or languages as intents.",
        "DO NOT use activities as intents (e.g., 'gym', 'study', 'party') unless the psychological function is explicit and primary.",
        "Intents must be mutually distinct and non-overlapping; avoid near-duplicates/synonyms.",
        "Use short intent names (max 3 words).",
        "Write definitions that would allow another annotator to apply them consistently.",
        "Return VALID JSON ONLY. No markdown. No explanations. No trailing text.",
    ]

    if variant == 1:
        ordered = requirements
        requirements_text = "\n".join([f"- {r}" for r in ordered])

    elif variant == 2:
        order_idx = [0, 4, 1, 5, 7, 3, 2, 6]
        ordered = [requirements[i] for i in order_idx]
        requirements_text = "\n".join([f"- {r}" for r in ordered])

    elif variant == 3:
        order_idx = [0, 7, 1, 4, 6, 5, 2, 3]
        ordered = [requirements[i] for i in order_idx]
        requirements_text = "\n".join([f"- {r}" for r in ordered])

    else:
        raise ValueError("variant must be 1, 2, or 3")

    schema = {
        "intents": [
            {
                "intent_name": "string (max 3 words)",
                "definition": "string (1-2 sentences)",
                # "examples": ["string", "string"],
            }
        ]
    }

    prompt = f"""
You are designing an intent taxonomy.

Domain context:
{domain_context}

Requirements:
{requirements_text}

Output format:
Return a single JSON object with this exact structure:
{json.dumps(schema, indent=2)}

Important:
- The top-level key must be "intents".
- "intents" must contain exactly {num_intents} objects.
""".strip()

    return prompt


# Local Models Wrappers
# ---------------------------------- #
@dataclass
class TaxonomyLLM:
    model_id: str
    device: str = "cuda:0"
    torch_dtype: Any = torch.float16
    max_new_tokens: int = 3000   # 32 intents need more tokens

    def __post_init__(self):
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_id)

        if self.tokenizer.pad_token_id is None and self.tokenizer.eos_token_id is not None:
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id

        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_id,
            device_map=self.device,
            torch_dtype=self.torch_dtype,
            low_cpu_mem_usage=True,
        )
        self.model.eval()

    def _format_prompt(self, prompt: str) -> str:
        if hasattr(self.tokenizer, "apply_chat_template"):
            messages = [{"role": "user", "content": prompt}]
            try:
                return self.tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True
                )
            except Exception:
                return prompt
        return prompt

    @staticmethod
    def _extract_first_json_object(text: str) -> Optional[Dict[str, Any]]:
        text = text.strip()

        try:
            obj = json.loads(text)
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass

        m = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if not m:
            return None

        block = m.group(0)
        try:
            obj = json.loads(block)
            if isinstance(obj, dict):
                return obj
        except Exception:
            return None

        return None

    def generate_taxonomy(
        self,
        prompt: str,
        temperature: float = 0.0,
        do_sample: bool = False,
        num_intents: int = 32,
    ) -> Dict[str, Any]:
        formatted = self._format_prompt(prompt)
        inputs = self.tokenizer(formatted, return_tensors="pt").to("cuda")
        input_len = inputs["input_ids"].shape[1]

        t0 = time.time()
        with torch.no_grad():
            out = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                temperature=temperature,
                do_sample=do_sample,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )
        latency = time.time() - t0

        gen_tokens = out[0][input_len:]
        raw_text = self.tokenizer.decode(gen_tokens, skip_special_tokens=True).strip()
        parsed = self._extract_first_json_object(raw_text)

        is_valid_json = (
            parsed is not None
            and isinstance(parsed, dict)
            and "intents" in parsed
            and isinstance(parsed["intents"], list)
        )

        has_expected_count = is_valid_json and len(parsed["intents"]) == num_intents

        return {
            "parsed": parsed,
            "raw_text": raw_text,
            "latency_s": latency,
            "is_valid_json": is_valid_json,
            "has_expected_count": has_expected_count,
            "n_intents_found": len(parsed["intents"]) if is_valid_json else None,
        }


# API Models Wrappers
# ------------------------------------ #
@dataclass
class GeminiTaxonomyLLM:
    model_id: str

    def __post_init__(self):
        api_key = API_KEYS.google_api_key
        self.client = genai.Client(api_key=api_key)

    @staticmethod
    def _extract_first_json_object(text: str) -> Optional[Dict[str, Any]]:
        text = text.strip()

        try:
            obj = json.loads(text)
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass

        m = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if not m:
            return None

        try:
            obj = json.loads(m.group(0))
            if isinstance(obj, dict):
                return obj
        except Exception:
            return None

        return None

    def generate_taxonomy(
        self,
        prompt: str,
        temperature: float = 0.0,
        do_sample: bool = False,
        num_intents: int = 10,
    ) -> Dict[str, Any]:

        t0 = time.time()

        for attempt in range(100):
            try:
                response = self.client.models.generate_content(
                    model=self.model_id,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        temperature=temperature,
                        max_output_tokens=10_000,
                        response_mime_type="application/json",
                    ),
                )
                break

            except Exception as e:
                print(f"Attempt {attempt+1}/100 failed: {e}")

                if attempt == 100:
                    raise

                time.sleep(20)

        latency = time.time() - t0

        raw_text = response.text.strip() if response.text else ""
        parsed = self._extract_first_json_object(raw_text)

        is_valid_json = (
            parsed is not None
            and isinstance(parsed, dict)
            and "intents" in parsed
            and isinstance(parsed["intents"], list)
        )

        has_expected_count = is_valid_json and len(parsed["intents"]) == num_intents

        return {
            "parsed": parsed,
            "raw_text": raw_text,
            "latency_s": latency,
            "is_valid_json": is_valid_json,
            "has_expected_count": has_expected_count,
            "n_intents_found": len(parsed["intents"]) if is_valid_json else None,
        }


@dataclass
class GroqTaxonomyLLM:
    model_id: str

    def __post_init__(self):
        api_key = API_KEYS.groq_api_key
        self.client = Groq(api_key=api_key)

    @staticmethod
    def _extract_first_json_object(text: str) -> Optional[Dict[str, Any]]:
        text = text.strip()

        try:
            obj = json.loads(text)
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass

        m = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if not m:
            return None

        try:
            obj = json.loads(m.group(0))
            if isinstance(obj, dict):
                return obj
        except Exception:
            return None

        return None

    def generate_taxonomy(
        self,
        prompt: str,
        temperature: float = 0.0,
        do_sample: bool = False,
        num_intents: int = 10,
    ) -> Dict[str, Any]:

        t0 = time.time()

        for attempt in range(10):
            try:
                response = self.client.chat.completions.create(
                    model=self.model_id,
                    messages=[
                        {"role": "user", "content": prompt}
                    ],
                    temperature=temperature,
                    max_completion_tokens=5_000,
                    response_format={"type": "json_object"},
                )
                break

            except Exception as e:
                print(f"Groq attempt {attempt + 1}/10 failed: {e}")

                if attempt == 9:
                    raise

                time.sleep(20)

        latency = time.time() - t0

        raw_text = response.choices[0].message.content.strip()
        parsed = self._extract_first_json_object(raw_text)

        is_valid_json = (
            parsed is not None
            and isinstance(parsed, dict)
            and "intents" in parsed
            and isinstance(parsed["intents"], list)
        )

        has_expected_count = is_valid_json and len(parsed["intents"]) == num_intents

        return {
            "parsed": parsed,
            "raw_text": raw_text,
            "latency_s": latency,
            "is_valid_json": is_valid_json,
            "has_expected_count": has_expected_count,
            "n_intents_found": len(parsed["intents"]) if is_valid_json else None,
        }


# -------------------------
# Generation Executor
# -------------------------
def run_taxonomy_induction(
    model_ids,
    temperature,
    do_sample,
    runs_per_model,
    num_intents,
    variations,
    out_dir,
    device="cuda:0",
    max_new_tokens=1500,
):
    os.makedirs(out_dir, exist_ok=True)

    def sanitize(s):
        return re.sub(r"[^a-zA-Z0-9._-]+", "_", s)

    rows = []

    for model_id in model_ids:

        if model_id.startswith("gemini"):
            llm = GeminiTaxonomyLLM(model_id=model_id)
            
        elif model_id.startswith("openai/gpt") or model_id.startswith("llama-3.3-70b"):
            llm = GroqTaxonomyLLM(model_id=model_id)
        
        else:
            llm = TaxonomyLLM(
                model_id=model_id,
                device=device,
                max_new_tokens=max_new_tokens,
            )

        for k in range(runs_per_model):
            
            if not variations:
                prompt_variant = 1
            if variations:
                prompt_variant = k % 3 + 1
            
            prompt = build_taxonomy_prompt(
                num_intents=num_intents,
                variant=prompt_variant
            )

            print(f"Model: {model_id} | Run: {k+1} | Prompt variant: {prompt_variant}")

            resp = llm.generate_taxonomy(
                prompt,
                temperature=temperature,
                do_sample=do_sample,
                num_intents=num_intents
            )

            base = f"taxonomy_{num_intents}_{sanitize(model_id)}_run{k}"
            raw_path = os.path.join(out_dir, base + ".txt")
            json_path = os.path.join(out_dir, base + ".json")

            with open(raw_path, "w", encoding="utf-8") as f:
                f.write(resp["raw_text"])

            with open(json_path, "w", encoding="utf-8") as f:
                if resp["parsed"] is None:
                    json.dump(
                        {"error": "no_json_parsed", "raw_text": resp["raw_text"]},
                        f, ensure_ascii=False, indent=2
                    )
                else:
                    json.dump(resp["parsed"], f, ensure_ascii=False, indent=2)

        del llm

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()

    print("Generation Done!")