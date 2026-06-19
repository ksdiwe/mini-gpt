class CharTokenizer:
    def __init__(self, text: str):
        chars = sorted(set(text))
        self.vocab_size = len(chars)
        self._stoi = {c: i for i, c in enumerate(chars)}
        self._itos = {i : c for i, c in enumerate(chars)}
        
    def encode(self, text: str) -> list[int]:
        return [self._stoi[c] for c in text]
    
    def decode(self, ids: list[int]) -> str:
        return "".join(self._itos[i] for i in ids)