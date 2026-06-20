
# -*- coding: utf-8 -*-
"""
实验4：基于 Transformer 的神经机器翻译
支持 NiuTrans 中英平行语料，默认做 中文 -> 英文 翻译。
数据目录示例：
data/sample-submission-version/
    TM-training-set/chinese.txt
    TM-training-set/english.txt
    Test-set/Niu.test.txt
    Test-set/Niu.test.reference
运行：
python transformer_nmt.py --data_dir data/sample-submission-version --direction zh2en --epochs 20
测试翻译：
python transformer_nmt.py --data_dir data/sample-submission-version --mode translate --sentence "我 是 学生 。"
"""
import argparse
import math
import os
import random
from collections import Counter
from pathlib import Path
from typing import List, Tuple

import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader


SPECIALS = ["<pad>", "<sos>", "<eos>", "<unk>"]
PAD, SOS, EOS, UNK = SPECIALS


def set_seed(seed: int = 42):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class Vocab:
    def __init__(self, counter: Counter, min_freq: int = 2, max_size: int = 30000):
        self.itos = list(SPECIALS)
        words = [w for w, c in counter.most_common() if c >= min_freq and w not in SPECIALS]
        if max_size is not None:
            words = words[: max_size - len(self.itos)]
        self.itos += words
        self.stoi = {w: i for i, w in enumerate(self.itos)}
        self.pad_id = self.stoi[PAD]
        self.sos_id = self.stoi[SOS]
        self.eos_id = self.stoi[EOS]
        self.unk_id = self.stoi[UNK]

    def __len__(self):
        return len(self.itos)

    def encode(self, tokens: List[str], add_special=True) -> List[int]:
        ids = [self.stoi.get(t, self.unk_id) for t in tokens]
        if add_special:
            ids = [self.sos_id] + ids + [self.eos_id]
        return ids

    def decode(self, ids: List[int]) -> List[str]:
        out = []
        for i in ids:
            if i == self.eos_id:
                break
            if i in (self.pad_id, self.sos_id):
                continue
            out.append(self.itos[i] if 0 <= i < len(self.itos) else UNK)
        return out


def read_lines(path: Path) -> List[List[str]]:
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        return [line.strip().split() for line in f if line.strip()]


def find_data_files(data_dir: Path, direction: str):
    train_dir = data_dir / "TM-training-set"
    zh_file = train_dir / "chinese.txt"
    en_file = train_dir / "english.txt"
    if not zh_file.exists() or not en_file.exists():
        raise FileNotFoundError(
            f"找不到训练文件：{zh_file} 或 {en_file}\n"
            "请把 NiuTrans sample-data 解压到 --data_dir 指定目录下。"
        )
    if direction == "zh2en":
        return zh_file, en_file
    return en_file, zh_file


def build_counter(seqs: List[List[str]]):
    c = Counter()
    for s in seqs:
        c.update(s)
    return c


class TranslationDataset(Dataset):
    def __init__(self, pairs: List[Tuple[List[str], List[str]]], src_vocab: Vocab, tgt_vocab: Vocab, max_len=100):
        self.items = []
        for src, tgt in pairs:
            if len(src) <= max_len and len(tgt) <= max_len:
                self.items.append((src_vocab.encode(src), tgt_vocab.encode(tgt)))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        return self.items[idx]


def collate_fn(batch, src_pad_id, tgt_pad_id):
    srcs, tgts = zip(*batch)
    src_max = max(len(x) for x in srcs)
    tgt_max = max(len(x) for x in tgts)
    src = torch.full((len(batch), src_max), src_pad_id, dtype=torch.long)
    tgt = torch.full((len(batch), tgt_max), tgt_pad_id, dtype=torch.long)
    for i, x in enumerate(srcs):
        src[i, :len(x)] = torch.tensor(x)
    for i, y in enumerate(tgts):
        tgt[i, :len(y)] = torch.tensor(y)
    return src, tgt


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, dropout: float = 0.1, max_len: int = 5000):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))  # [1, max_len, d_model]

    def forward(self, x):
        return self.dropout(x + self.pe[:, : x.size(1)])


class TransformerNMT(nn.Module):
    def __init__(
        self,
        src_vocab_size,
        tgt_vocab_size,
        d_model=256,
        nhead=4,
        num_layers=3,
        dim_feedforward=1024,
        dropout=0.1,
        max_len=256,
        src_pad_id=0,
        tgt_pad_id=0,
    ):
        super().__init__()
        self.src_pad_id = src_pad_id
        self.tgt_pad_id = tgt_pad_id
        self.d_model = d_model

        self.src_emb = nn.Embedding(src_vocab_size, d_model, padding_idx=src_pad_id)
        self.tgt_emb = nn.Embedding(tgt_vocab_size, d_model, padding_idx=tgt_pad_id)
        self.pos = PositionalEncoding(d_model, dropout, max_len=max_len)

        self.transformer = nn.Transformer(
            d_model=d_model,
            nhead=nhead,
            num_encoder_layers=num_layers,
            num_decoder_layers=num_layers,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
        )
        self.fc_out = nn.Linear(d_model, tgt_vocab_size)

    def make_tgt_mask(self, tgt_len, device):
        # True 表示该位置被 mask 掉
        return torch.triu(torch.ones(tgt_len, tgt_len, dtype=torch.bool, device=device), diagonal=1)

    def forward(self, src, tgt_in):
        src_key_padding_mask = src.eq(self.src_pad_id)
        tgt_key_padding_mask = tgt_in.eq(self.tgt_pad_id)
        tgt_mask = self.make_tgt_mask(tgt_in.size(1), tgt_in.device)

        src_emb = self.pos(self.src_emb(src) * math.sqrt(self.d_model))
        tgt_emb = self.pos(self.tgt_emb(tgt_in) * math.sqrt(self.d_model))

        out = self.transformer(
            src_emb,
            tgt_emb,
            tgt_mask=tgt_mask,
            src_key_padding_mask=src_key_padding_mask,
            tgt_key_padding_mask=tgt_key_padding_mask,
            memory_key_padding_mask=src_key_padding_mask,
        )
        return self.fc_out(out)

    def encode(self, src):
        src_key_padding_mask = src.eq(self.src_pad_id)
        src_emb = self.pos(self.src_emb(src) * math.sqrt(self.d_model))
        memory = self.transformer.encoder(src_emb, src_key_padding_mask=src_key_padding_mask)
        return memory, src_key_padding_mask

    def decode_step(self, ys, memory, src_key_padding_mask):
        tgt_mask = self.make_tgt_mask(ys.size(1), ys.device)
        tgt_emb = self.pos(self.tgt_emb(ys) * math.sqrt(self.d_model))
        out = self.transformer.decoder(
            tgt_emb,
            memory,
            tgt_mask=tgt_mask,
            memory_key_padding_mask=src_key_padding_mask,
        )
        return self.fc_out(out[:, -1])


def train_one_epoch(model, loader, optimizer, criterion, device, clip=1.0):
    model.train()
    total_loss = 0.0
    for src, tgt in loader:
        src, tgt = src.to(device), tgt.to(device)
        tgt_in = tgt[:, :-1]
        tgt_out = tgt[:, 1:]

        optimizer.zero_grad()
        logits = model(src, tgt_in)
        loss = criterion(logits.reshape(-1, logits.size(-1)), tgt_out.reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
        optimizer.step()
        total_loss += loss.item()
    return total_loss / max(1, len(loader))


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    for src, tgt in loader:
        src, tgt = src.to(device), tgt.to(device)
        logits = model(src, tgt[:, :-1])
        loss = criterion(logits.reshape(-1, logits.size(-1)), tgt[:, 1:].reshape(-1))
        total_loss += loss.item()
    return total_loss / max(1, len(loader))


@torch.no_grad()
def greedy_translate(model, src_tokens, src_vocab, tgt_vocab, device, max_len=100):
    model.eval()
    src_ids = src_vocab.encode(src_tokens)
    src = torch.tensor(src_ids, dtype=torch.long, device=device).unsqueeze(0)
    memory, src_pad_mask = model.encode(src)

    ys = torch.tensor([[tgt_vocab.sos_id]], dtype=torch.long, device=device)
    for _ in range(max_len):
        logits = model.decode_step(ys, memory, src_pad_mask)
        next_id = int(logits.argmax(-1).item())
        ys = torch.cat([ys, torch.tensor([[next_id]], device=device)], dim=1)
        if next_id == tgt_vocab.eos_id:
            break
    return tgt_vocab.decode(ys.squeeze(0).tolist())


def bleu4_score(references: List[List[str]], hypotheses: List[List[str]]) -> float:
    """不依赖第三方库的 BLEU-4 简易实现，返回百分制分数。"""
    import math
    weights = [0.25, 0.25, 0.25, 0.25]
    clipped = [0, 0, 0, 0]
    total = [0, 0, 0, 0]
    ref_len = 0
    hyp_len = 0

    def ngrams(tokens, n):
        return Counter(tuple(tokens[i:i+n]) for i in range(max(0, len(tokens)-n+1)))

    for ref, hyp in zip(references, hypotheses):
        ref_len += len(ref)
        hyp_len += len(hyp)
        for n in range(1, 5):
            ref_ng = ngrams(ref, n)
            hyp_ng = ngrams(hyp, n)
            total[n-1] += max(0, len(hyp) - n + 1)
            for g, cnt in hyp_ng.items():
                clipped[n-1] += min(cnt, ref_ng.get(g, 0))

    precisions = [(clipped[i] + 1) / (total[i] + 1) for i in range(4)]  # 加1平滑
    bp = 1.0 if hyp_len > ref_len else math.exp(1 - ref_len / max(1, hyp_len))
    bleu = bp * math.exp(sum(w * math.log(p) for w, p in zip(weights, precisions)))
    return bleu * 100


def load_pairs(data_dir: Path, direction: str, max_samples=None):
    src_path, tgt_path = find_data_files(data_dir, direction)
    src_lines = read_lines(src_path)
    tgt_lines = read_lines(tgt_path)
    pairs = list(zip(src_lines, tgt_lines))
    if max_samples:
        pairs = pairs[:max_samples]
    return pairs


def save_checkpoint(path, model, src_vocab, tgt_vocab, args):
    torch.save({
        "model_state": model.state_dict(),
        "src_itos": src_vocab.itos,
        "tgt_itos": tgt_vocab.itos,
        "args": vars(args),
    }, path)


def load_checkpoint(path, device):
    ckpt = torch.load(path, map_location=device)
    def vocab_from_itos(itos):
        v = object.__new__(Vocab)
        v.itos = itos
        v.stoi = {w: i for i, w in enumerate(itos)}
        v.pad_id = v.stoi[PAD]
        v.sos_id = v.stoi[SOS]
        v.eos_id = v.stoi[EOS]
        v.unk_id = v.stoi[UNK]
        return v
    src_vocab = vocab_from_itos(ckpt["src_itos"])
    tgt_vocab = vocab_from_itos(ckpt["tgt_itos"])
    a = ckpt["args"]
    model = TransformerNMT(
        len(src_vocab), len(tgt_vocab),
        d_model=a["d_model"], nhead=a["nhead"], num_layers=a["num_layers"],
        dim_feedforward=a["ffn_dim"], dropout=a["dropout"], max_len=a["max_len"],
        src_pad_id=src_vocab.pad_id, tgt_pad_id=tgt_vocab.pad_id,
    ).to(device)
    model.load_state_dict(ckpt["model_state"])
    return model, src_vocab, tgt_vocab, a


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="data/sample-submission-version")
    parser.add_argument("--direction", choices=["zh2en", "en2zh"], default="zh2en")
    parser.add_argument("--mode", choices=["train", "translate", "test"], default="train")
    parser.add_argument("--sentence", type=str, default="我 是 学生 。")
    parser.add_argument("--checkpoint", type=str, default="best_transformer_nmt.pt")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--d_model", type=int, default=256)
    parser.add_argument("--nhead", type=int, default=4)
    parser.add_argument("--num_layers", type=int, default=3)
    parser.add_argument("--ffn_dim", type=int, default=1024)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--max_len", type=int, default=100)
    parser.add_argument("--min_freq", type=int, default=2)
    parser.add_argument("--max_vocab", type=int, default=30000)
    parser.add_argument("--max_samples", type=int, default=None, help="调试时可设为 5000")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device =", device)

    if args.mode in ("translate", "test") and Path(args.checkpoint).exists():
        model, src_vocab, tgt_vocab, old_args = load_checkpoint(args.checkpoint, device)
        if args.mode == "translate":
            src_tokens = args.sentence.strip().split()
            pred = greedy_translate(model, src_tokens, src_vocab, tgt_vocab, device, max_len=args.max_len)
            print("输入：", args.sentence)
            print("输出：", " ".join(pred))
            return
    elif args.mode in ("translate", "test"):
        raise FileNotFoundError(f"找不到模型文件 {args.checkpoint}，请先训练。")

    pairs = load_pairs(Path(args.data_dir), args.direction, args.max_samples)
    random.shuffle(pairs)
    valid_size = min(1000, max(1, len(pairs)//20))
    valid_pairs = pairs[:valid_size]
    train_pairs = pairs[valid_size:]

    src_counter = build_counter([p[0] for p in train_pairs])
    tgt_counter = build_counter([p[1] for p in train_pairs])
    src_vocab = Vocab(src_counter, min_freq=args.min_freq, max_size=args.max_vocab)
    tgt_vocab = Vocab(tgt_counter, min_freq=args.min_freq, max_size=args.max_vocab)

    print(f"训练样本：{len(train_pairs)}，验证样本：{len(valid_pairs)}")
    print(f"源语言词表：{len(src_vocab)}，目标语言词表：{len(tgt_vocab)}")

    train_ds = TranslationDataset(train_pairs, src_vocab, tgt_vocab, max_len=args.max_len)
    valid_ds = TranslationDataset(valid_pairs, src_vocab, tgt_vocab, max_len=args.max_len)
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        collate_fn=lambda b: collate_fn(b, src_vocab.pad_id, tgt_vocab.pad_id)
    )
    valid_loader = DataLoader(
        valid_ds, batch_size=args.batch_size, shuffle=False,
        collate_fn=lambda b: collate_fn(b, src_vocab.pad_id, tgt_vocab.pad_id)
    )

    model = TransformerNMT(
        len(src_vocab), len(tgt_vocab),
        d_model=args.d_model, nhead=args.nhead, num_layers=args.num_layers,
        dim_feedforward=args.ffn_dim, dropout=args.dropout, max_len=args.max_len + 5,
        src_pad_id=src_vocab.pad_id, tgt_pad_id=tgt_vocab.pad_id,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, betas=(0.9, 0.98), eps=1e-9)
    criterion = nn.CrossEntropyLoss(ignore_index=tgt_vocab.pad_id)

    best_val = float("inf")
    for epoch in range(1, args.epochs + 1):
        tr_loss = train_one_epoch(model, train_loader, optimizer, criterion, device)
        va_loss = evaluate(model, valid_loader, criterion, device)
        print(f"Epoch {epoch:02d} | train loss {tr_loss:.4f} | valid loss {va_loss:.4f}")

        src_example, tgt_example = valid_pairs[0]
        pred = greedy_translate(model, src_example, src_vocab, tgt_vocab, device, max_len=args.max_len)
        print("SRC :", " ".join(src_example))
        print("REF :", " ".join(tgt_example))
        print("PRED:", " ".join(pred))

        if va_loss < best_val:
            best_val = va_loss
            save_checkpoint(args.checkpoint, model, src_vocab, tgt_vocab, args)
            print(f"已保存最佳模型：{args.checkpoint}")

    # 训练后在验证集上估计 BLEU4
    model, src_vocab, tgt_vocab, _ = load_checkpoint(args.checkpoint, device)
    refs, hyps = [], []
    for src, tgt in valid_pairs[:200]:
        pred = greedy_translate(model, src, src_vocab, tgt_vocab, device, max_len=args.max_len)
        refs.append(tgt)
        hyps.append(pred)
    print(f"验证集 BLEU4(前200句估计) = {bleu4_score(refs, hyps):.2f}")


if __name__ == "__main__":
    main()
