import tempfile
import unittest

import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import WhitespaceSplit
from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM

from totem_router.routing import Assignment, LocalModel


class LocalInferenceTests(unittest.TestCase):
    def test_chat_tokenizer_and_causal_model_work_together(self):
        answer = '{"agentId":"demo","reason":"Test output."}'
        vocab = {"<unk>": 0, "<eos>": 1, "<assistant>": 2, answer: 3}
        backend = Tokenizer(WordLevel(vocab=vocab, unk_token="<unk>"))
        backend.pre_tokenizer = WhitespaceSplit()
        tokenizer = PreTrainedTokenizerFast(
            tokenizer_object=backend, unk_token="<unk>", eos_token="<eos>",
            additional_special_tokens=["<assistant>"],
        )
        tokenizer.chat_template = (
            "{% for m in messages %}{{ m.content }} {% endfor %}"
            "{% if add_generation_prompt %}{{ '<assistant>' }}{% endif %}"
        )
        model = Qwen2ForCausalLM(Qwen2Config(
            vocab_size=4, hidden_size=8, intermediate_size=16, num_hidden_layers=1,
            num_attention_heads=2, num_key_value_heads=2, max_position_embeddings=512,
            pad_token_id=0, bos_token_id=0, eos_token_id=1, tie_word_embeddings=False,
        ))
        # Produce a fixed decision then EOS so this checks real generation without a network download.
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.zero_()
            model.model.norm.weight.fill_(1)
            model.get_input_embeddings().weight[2, 0] = 1
            model.get_input_embeddings().weight[3, 1] = 1
            model.get_output_embeddings().weight[3, 0] = 5
            model.get_output_embeddings().weight[1, 1] = 5
        with tempfile.TemporaryDirectory() as checkpoint:
            tokenizer.save_pretrained(checkpoint)
            model.save_pretrained(checkpoint, safe_serialization=True)
            router = LocalModel(checkpoint, "cpu")
            task = Assignment(kind="specialist", task="Test the service.", candidates=[
                {"id": "demo", "name": "Demo", "capabilities": ["testing"]},
            ])
            self.assertEqual(router.decide(task, max_tokens=8).model_dump_json(), answer)
