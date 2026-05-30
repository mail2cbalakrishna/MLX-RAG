from langchain_core.language_models.llms import LLM
from typing import Optional, List
from mlx_lm import load, generate


class MLXLLM(LLM):
    model_name: str = "mlx-community/Qwen2.5-7B-Instruct-4bit"

    model:any = None
    tokenizer:any = None

    def __init__(self, model_name: Optional[str] = None):
        super().__init__()
        if model_name:
            self.model_name = model_name

        print("Loading Model Name %s" % self.model_name)

        self.model, self.tokenizer = load(self.model_name)

    @property
    def _llm_type(self):
        return "MLX"

    def _call(self, prompt: str, stop=None):
        messages = [
            {"role": "user", "content": prompt}
        ]

        formatted_prompt = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )

        output = generate(
            self.model,
            self.tokenizer,
            prompt=formatted_prompt,
            max_tokens=200
        )

        return output



