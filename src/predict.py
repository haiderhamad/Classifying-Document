from pathlib import Path

import torch
import torchtext
from torchtext.data.utils import get_tokenizer
from torchtext.datasets import AG_NEWS
from torchtext.vocab import build_vocab_from_iterator

from model import TextClassificationModel

torchtext.disable_torchtext_deprecation_warning()

AG_NEWS_LABEL = {1: "World", 2: "Sports", 3: "Business", 4: "Sci/Tec"}
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
TOKENIZER = get_tokenizer("basic_english")
EMSIZE = 64

ROOT_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT_DIR / "artifacts" / "my_model.pth"


def yield_tokens(data_iter):
    for _, text in data_iter:
        yield TOKENIZER(text.lower())


def build_vocab():
    train_iter = AG_NEWS(split="train")
    vocab = build_vocab_from_iterator(yield_tokens(train_iter), specials=["<unk>"])
    vocab.set_default_index(vocab["<unk>"])
    return vocab


def text_pipeline(text, vocab):
    return vocab(TOKENIZER(text.lower()))


def load_model(vocab):
    model = TextClassificationModel(len(vocab), EMSIZE, 4).to(DEVICE)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model.eval()
    return model


def predict(text, model, vocab):
    with torch.no_grad():
        text_tensor = torch.tensor(text_pipeline(text, vocab), dtype=torch.int64).to(DEVICE)
        offsets = torch.tensor([0]).to(DEVICE)
        output = model(text_tensor, offsets)
        return AG_NEWS_LABEL[output.argmax(1).item() + 1]


def main():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model file not found: {MODEL_PATH}. Run train.py first.")

    vocab = build_vocab()
    model = load_model(vocab)

    user_text = input("Put your text here and press Enter:\n> ")

    label = predict(user_text, model, vocab)

    print("\nYour Text:")
    print(user_text)
    print(f"\nPredicted Class: {label}")


if __name__ == "__main__":
    main()