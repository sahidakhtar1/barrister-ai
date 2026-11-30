import os
import time
import json
from google import genai
from google.genai import types


class GeminiProvider:

    def __init__(self, api_key, model=None):
        self.model = model or os.getenv(
            "BARRISTER_LLM_MODEL",
            "gemini-3.5-flash-lite"
        )

        self.client = genai.Client(
            api_key=api_key,
            vertexai=False
        )

    def generate(self, system_prompt, payload):

        start = time.perf_counter()

        response = self.client.models.generate_content(
            model=self.model,
            contents=json.dumps(
                payload,
                ensure_ascii=False
            ),
            config=types.GenerateContentConfig(
                system_instruction=system_prompt,
                temperature=0.1,
                response_mime_type="application/json",
                max_output_tokens=4096
            )
        )

        if not response.text:
            raise RuntimeError("Empty LLM response")

        usage = response.usage_metadata

        return {
            "model": self.model,
            "answer": json.loads(response.text),
            "latency_ms": round(
                (time.perf_counter() - start) * 1000, 2
            ),
            "token_usage": {
                "input_tokens": getattr(
                    usage, "prompt_token_count", None
                ),
                "output_tokens": getattr(
                    usage, "candidates_token_count", None
                ),
                "total_tokens": getattr(
                    usage, "total_token_count", None
                )
            }
        }

