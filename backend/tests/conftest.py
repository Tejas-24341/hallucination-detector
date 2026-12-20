"""Mock heavy ML imports before application modules load."""
import sys
from unittest.mock import MagicMock

mock_torch = MagicMock()
mock_torch.no_grad.return_value.__enter__ = MagicMock(return_value=None)
mock_torch.no_grad.return_value.__exit__ = MagicMock(return_value=False)
mock_torch.softmax.side_effect = lambda x, dim=-1: x
mock_torch.argmax.return_value.item.return_value = 0
sys.modules["torch"] = mock_torch

mock_transformers = MagicMock()
_mock_model = MagicMock()
_mock_model.config.id2label = {0: "ENTAILMENT", 1: "NEUTRAL", 2: "CONTRADICTION"}
_mock_model.eval.return_value = None
_mock_model.return_value.logits = [MagicMock()]
mock_transformers.AutoTokenizer.from_pretrained.return_value = MagicMock()
mock_transformers.AutoModelForSequenceClassification.from_pretrained.return_value = _mock_model
sys.modules["transformers"] = mock_transformers

sys.modules.setdefault("sentence_transformers", MagicMock())
sys.modules.setdefault("faiss", MagicMock())
sys.modules.setdefault("fitz", MagicMock())

mock_spacy = MagicMock()
mock_spacy.load.return_value = MagicMock()
sys.modules["spacy"] = mock_spacy

sys.modules.setdefault("google", MagicMock())
sys.modules.setdefault("google.generativeai", MagicMock())
