"""Exercise the actual causal LM and LoRA backward pass on CPU, without weights."""

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("peft")
pytest.importorskip("datasets")

from llm_extract.train.sft import SupervisedCollator, build_supervised_example, count_parameters


class ToyTokenizer:
    pad_token_id = 0
    eos_token_id = 1

    def apply_chat_template(self, *args, **kwargs):
        return "prefix"

    def __call__(self, text, **kwargs):
        return {"input_ids": list(text.encode("utf8"))}


def test_partial_answer_is_rejected_even_when_only_eos_would_be_lost():
    tok = ToyTokenizer()
    full = build_supervised_example(tok, "x", "{}", 9)
    assert full["labels"] == [-100] * 6 + [123, 125, 1]
    for length in (6, 7, 8):
        assert build_supervised_example(tok, "x", "{}", length)["input_ids"] == []


def test_count_uses_logical_parameter_count():
    fake = SimpleNamespace(get_nb_trainable_parameters=lambda: (3, 20))
    assert count_parameters(fake) == {"trainable": 3, "total": 20}


def test_logits_to_keep_matches_full_loss():
    from peft import LoraConfig, get_peft_model
    from transformers import Qwen2Config, Qwen2ForCausalLM

    torch.manual_seed(42)
    config = Qwen2Config(
        vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, use_cache=False,
    )
    model = get_peft_model(Qwen2ForCausalLM(config), LoraConfig(
        r=4, lora_alpha=8, target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM",
    ))
    features = [
        {"input_ids": list(range(2, 11)), "labels": [-100] * 6 + [8, 9, 10],
         "attention_mask": [1] * 9},
        {"input_ids": list(range(3, 10)), "labels": [-100] * 5 + [8, 9],
         "attention_mask": [1] * 7},
    ]

    def backward(keep):
        batch = SupervisedCollator(ToyTokenizer(), use_logits_to_keep=keep)(features)
        model.zero_grad(set_to_none=True)
        output = model(**batch)
        output.loss.backward()
        grads = {name: p.grad.clone() for name, p in model.named_parameters() if p.requires_grad}
        assert any(g.abs().sum() > 0 for g in grads.values())
        return output.loss.detach(), grads, output.logits.size(1)

    full, reference, n = backward(False)
    reduced, actual, k = backward(True)
    assert (n, k) == (9, 5)
    torch.testing.assert_close(reduced, full)
    torch.testing.assert_close(actual, reference)
