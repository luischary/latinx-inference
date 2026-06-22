import json
from pathlib import Path
import re


class PhonTokenizer:
    def __init__(
        self,
        tokenizer_path: str | None = None,
    ):
        self.tokens = None
        self.inv_tokens = None
        self.special_tokens = None

        self.tokenizer_path = tokenizer_path or str(Path(__file__).with_name("tokenizer_v3.json"))

    def load(self):
        dados = json.loads(Path(self.tokenizer_path).read_text(encoding="utf8"))
        self.tokens = dados["tokens"]  # {0: "<PAD>"}
        self.special_tokens = dados["special_tokens"]  # {"<PAD>": 0}
        self.inv_tokens = dados["inv_tokens"]

        # precisa arrumar os tokens para serem numeros de fato
        self.tokens = {int(i): j for i, j in self.tokens.items()}

    def tokenize(self, text):
        tokenized = []
        # primeiro extrai a lang se tiver no texto
        lang = re.findall(r"<LANG_\w{2}>", text)
        if len(lang) > 0:
            tokenized.append(self.inv_tokens[lang[0]])
            text = text.replace(lang[0], "")
        # depois ja adiciona o begin of sentence
        tokenized.append(self.inv_tokens["<BOS>"])
        for c in text:
            if c in self.inv_tokens:
                tokenized.append(self.inv_tokens[c])
            else:
                tokenized.append(self.inv_tokens["<UNK>"])
        # por ultimo adiciona o end of sentence
        tokenized.append(self.inv_tokens["<EOS>"])
        return tokenized
