from pathlib import Path

import torch
import torchtext
from torch.utils.data import DataLoader
from torch.utils.data.dataset import random_split
from torchtext.data.functional import to_map_style_dataset
from torchtext.data.utils import get_tokenizer
from torchtext.datasets import AG_NEWS
from torchtext.vocab import build_vocab_from_iterator
from tqdm import tqdm

from model import TextClassificationModel

torchtext.disable_torchtext_deprecation_warning()

AG_NEWS_LABEL = {1: "World", 2: "Sports", 3: "Business", 4: "Sci/Tec"}
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
TOKENIZER = get_tokenizer("basic_english")
EMSIZE = 64
BATCH_SIZE = 64
LR = 0.1
EPOCHS = 10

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


def label_pipeline(label):
    return int(label) - 1


def build_collate_batch(vocab):
    def collate_batch(batch):
        label_list, text_list, offsets = [], [], [0]

        for _label, _text in batch:
            label_list.append(label_pipeline(_label))
            processed_text = torch.tensor(text_pipeline(_text, vocab), dtype=torch.int64)
            text_list.append(processed_text)
            offsets.append(processed_text.size(0))

        label_list = torch.tensor(label_list, dtype=torch.int64)
        offsets = torch.tensor(offsets[:-1]).cumsum(dim=0)
        text_list = torch.cat(text_list)

        return label_list.to(DEVICE), text_list.to(DEVICE), offsets.to(DEVICE)

    return collate_batch


def build_dataloaders(vocab):
    train_iter, test_iter = AG_NEWS()

    train_dataset = to_map_style_dataset(train_iter)
    test_dataset = to_map_style_dataset(test_iter)

    num_train = int(len(train_dataset) * 0.95)
    split_train_, split_valid_ = random_split(
        train_dataset,
        [num_train, len(train_dataset) - num_train]
    )

    collate_batch = build_collate_batch(vocab)

    train_loader = DataLoader(
        split_train_,
        batch_size=BATCH_SIZE,
        shuffle=True,
        collate_fn=collate_batch
    )
    valid_loader = DataLoader(
        split_valid_,
        batch_size=BATCH_SIZE,
        shuffle=False,
        collate_fn=collate_batch
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        collate_fn=collate_batch
    )

    return train_loader, valid_loader, test_loader


def evaluate(model, dataloader):
    model.eval()
    total_acc, total_count = 0, 0

    with torch.no_grad():
        for label, text, offsets in dataloader:
            predicted_label = model(text, offsets)
            total_acc += (predicted_label.argmax(1) == label).sum().item()
            total_count += label.size(0)

    return total_acc / total_count


def main():
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

    vocab = build_vocab()
    train_loader, valid_loader, test_loader = build_dataloaders(vocab)

    vocab_size = len(vocab)
    num_class = 4

    model = TextClassificationModel(vocab_size, EMSIZE, num_class).to(DEVICE)

    criterion = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=LR)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, 1.0, gamma=0.1)

    best_val_acc = 0.0

    for epoch in tqdm(range(1, EPOCHS + 1), desc="Training"):
        model.train()
        total_loss = 0.0

        for label, text, offsets in train_loader:
            optimizer.zero_grad()
            predicted_label = model(text, offsets)
            loss = criterion(predicted_label, label)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.1)
            optimizer.step()
            total_loss += loss.item()

        val_acc = evaluate(model, valid_loader)

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), MODEL_PATH)

        scheduler.step()
        print(f"Epoch {epoch}: loss={total_loss:.4f}, val_acc={val_acc:.4f}")

    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    test_acc = evaluate(model, test_loader)

    print(f"\nBest validation accuracy: {best_val_acc:.4f}")
    print(f"Test accuracy: {test_acc:.4f}")
    print(f"Model saved to: {MODEL_PATH}")


if __name__ == "__main__":
    main()