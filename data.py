# data.py
import os, requests, torch

URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"

def get_data(path="data/tinyshakespeare.txt"):
    os.makedirs("data", exist_ok=True)
    if not os.path.exists(path):
        print("Downloading TinyShakespeare...")
        text = requests.get(URL).text
        with open(path, "w") as f:
            f.write(text)
    else:
        with open(path) as f:
            text = f.read()
    return text

def make_splits(text, vocab, block_size=256, train_frac=0.9):
    ids = torch.tensor(vocab.encode(text), dtype=torch.long)
    n = int(len(ids) * train_frac)
    return ids[:n], ids[n:]

def get_batch(data, block_size=256, batch_size=32, device="cpu"):
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([data[i : i + block_size] for i in ix])
    y = torch.stack([data[i + 1 : i + block_size + 1] for i in ix])
    
    return x.to(device), y.to(device)