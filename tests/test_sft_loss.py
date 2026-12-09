"""Потери дообучения: «только ответ» (паддинг слева + logits_to_keep) = обычная кросс-энтропия."""

import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "train"))
import sft  # noqa: E402


class _Out:
    def __init__(self, logits):
        self.logits = logits


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_answer_loss_matches_cross_entropy(dtype):
    torch.manual_seed(0)
    width, keep, vocab = 9, 7, 50
    logits = (torch.randn(3, keep, vocab) * 3).to(dtype).requires_grad_()
    labels = torch.randint(0, vocab, (3, width))
    labels[:, :4] = -100          # промпт
    labels[1, 4:6] = -100         # короткий ответ во второй строке

    loss = sft.answer_loss(_Out(logits), labels)
    loss.backward()
    ours = logits.grad.clone()
    logits.grad = None

    target = labels[:, width - keep + 1:]
    ref = torch.nn.functional.cross_entropy(logits[:, :-1].float().reshape(-1, vocab), target.reshape(-1),
                                            ignore_index=-100)
    ref.backward()
    assert loss.item() == pytest.approx(ref.item(), rel=1e-5)
    tol = 1e-6 if dtype == torch.float32 else 2e-3
    assert (ours.float() - logits.grad.float()).abs().max().item() < tol


def test_collator_keeps_only_answer_logits():
    class Tok:
        padding_side = "right"
        pad_token_id = 0

        def pad(self, features, **kw):
            width = max(len(f["input_ids"]) for f in features)
            width += -width % kw.get("pad_to_multiple_of", 1)
            ids = [[0] * (width - len(f["input_ids"])) + f["input_ids"] for f in features]
            mask = [[0] * (width - len(f["input_ids"])) + [1] * len(f["input_ids"]) for f in features]
            return {"input_ids": torch.tensor(ids), "attention_mask": torch.tensor(mask)}

    feats = [{"input_ids": [5] * 6 + [7] * 3, "labels": [-100] * 6 + [7] * 3},
             {"input_ids": [5] * 3 + [7] * 5, "labels": [-100] * 3 + [7] * 5}]
    batch = sft.AnswerCollator(Tok())(feats)
    labels = batch["labels"]
    assert labels.shape[1] % 8 == 0
    # паддинг слева: ответы в конце строк; логитов нужно на самый длинный ответ + 1
    assert batch["logits_to_keep"] == 5 + 1
    assert (labels[:, -batch["logits_to_keep"] + 1:] != -100).sum() == 8
