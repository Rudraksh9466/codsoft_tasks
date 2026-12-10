"""Task 3: Image captioning with a pre-trained ResNet50 encoder and an LSTM decoder.

Dataset: Flickr8k (a folder 'Images/' and a file 'captions.txt').
Train:   python task3_image_captioning.py train --data flickr8k
Caption: python task3_image_captioning.py caption --image photo.jpg
"""
import argparse
import csv
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

import torch
from PIL import Image
from torch import nn
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader
from torchvision.models import ResNet50_Weights, resnet50

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
PAD, START, END, UNK = 0, 1, 2, 3


def tokenize(text):
    return re.findall(r"[a-z]+", text.lower())


def build_encoder():
    weights = ResNet50_Weights.DEFAULT
    model = resnet50(weights=weights)
    model.fc = nn.Identity()  # output 2048 features instead of class scores
    return model.to(DEVICE).eval(), weights.transforms()


@torch.no_grad()
def extract(encoder, transform, path):
    image = transform(Image.open(path).convert("RGB")).unsqueeze(0).to(DEVICE)
    return encoder(image)[0].cpu()


class Decoder(nn.Module):
    def __init__(self, vocab_size, embed=256, hidden=512):
        super().__init__()
        self.init_h = nn.Linear(2048, hidden)
        self.embed = nn.Embedding(vocab_size, embed, padding_idx=PAD)
        self.lstm = nn.LSTM(embed, hidden, batch_first=True)
        self.drop = nn.Dropout(0.5)
        self.out = nn.Linear(hidden, vocab_size)

    def start_state(self, features):
        h = torch.tanh(self.init_h(features)).unsqueeze(0)
        return h, torch.zeros_like(h)

    def forward(self, words, state):
        output, state = self.lstm(self.embed(words), state)
        return self.out(self.drop(output)), state


def train(args):
    data = Path(args.data)
    captions = defaultdict(list)
    with open(data / "captions.txt", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            captions[row["image"]].append(tokenize(row["caption"]))

    names = sorted(captions)
    random.Random(42).shuffle(names)
    split = int(0.9 * len(names))

    counts = Counter(w for n in names[:split] for c in captions[n] for w in c)
    vocab = ["<pad>", "<start>", "<end>", "<unk>"] + [w for w, k in counts.items() if k >= 3]
    index = {w: i for i, w in enumerate(vocab)}

    print(f"Extracting features for {len(names)} images...")
    encoder, transform = build_encoder()
    features = {n: extract(encoder, transform, data / "Images" / n) for n in names}

    def pairs(subset):
        return [(features[n],
                 torch.tensor([START] + [index.get(w, UNK) for w in c] + [END]))
                for n in subset for c in captions[n]]

    def collate(batch):
        feats, seqs = zip(*batch)
        return torch.stack(feats), pad_sequence(seqs, batch_first=True, padding_value=PAD)

    train_dl = DataLoader(pairs(names[:split]), 64, shuffle=True, collate_fn=collate)
    val_dl = DataLoader(pairs(names[split:]), 64, collate_fn=collate)

    model = Decoder(len(vocab)).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.CrossEntropyLoss(ignore_index=PAD)

    def run(loader, training):
        model.train(training)
        total = 0.0
        with torch.set_grad_enabled(training):
            for feats, seqs in loader:
                feats, seqs = feats.to(DEVICE), seqs.to(DEVICE)
                logits, _ = model(seqs[:, :-1], model.start_state(feats))
                loss = loss_fn(logits.flatten(0, 1), seqs[:, 1:].flatten())
                if training:
                    optimizer.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 5)
                    optimizer.step()
                total += loss.item()
        return total / len(loader)

    best = float("inf")
    for epoch in range(1, args.epochs + 1):
        train_loss, val_loss = run(train_dl, True), run(val_dl, False)
        print(f"Epoch {epoch}: train {train_loss:.3f}, validation {val_loss:.3f}")
        if val_loss < best:
            best = val_loss
            torch.save({"vocab": vocab, "model": model.state_dict()}, args.model)
    print("Best model saved to", args.model)


@torch.no_grad()
def caption(args):
    saved = torch.load(args.model, map_location=DEVICE)
    vocab = saved["vocab"]
    model = Decoder(len(vocab)).to(DEVICE)
    model.load_state_dict(saved["model"])
    model.eval()
    encoder, transform = build_encoder()
    feats = extract(encoder, transform, args.image).unsqueeze(0).to(DEVICE)

    state, word, result = model.start_state(feats), START, []
    for _ in range(25):  # greedy decoding
        logits, state = model(torch.tensor([[word]], device=DEVICE), state)
        scores = logits[0, -1]
        scores[[PAD, START, UNK]] = float("-inf")
        word = scores.argmax().item()
        if word == END:
            break
        result.append(vocab[word])
    print("Caption:", " ".join(result))


def main():
    parser = argparse.ArgumentParser(description="Image captioning")
    parser.add_argument("mode", choices=["train", "caption"])
    parser.add_argument("--data", default="flickr8k")
    parser.add_argument("--image")
    parser.add_argument("--model", default="captioner.pt")
    parser.add_argument("--epochs", type=int, default=10)
    args = parser.parse_args()
    if args.mode == "train":
        train(args)
    elif not args.image:
        parser.error("caption mode needs --image")
    else:
        caption(args)


if __name__ == "__main__":
    main()
