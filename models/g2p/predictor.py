import json
from typing import List
from pathlib import Path
import re
import copy

import numpy as np
import torch
from unidecode import unidecode

from models.g2p.model import EncDec, EncDecParams
from models.latinx.artifacts import G2P_TOKENIZE, G2P_UNTOKENIZE, resolve_artifact_path

lang_tokens = {"en": 1, "es": 2, "it": 3, "fr": 4, "pt": 5, "ro": 6}

other_tokens = {"pad": 0, "eos": 7}


class Charylu_G2P(torch.nn.Module):
    def __init__(self, params: EncDecParams, device):
        super().__init__()

        self.model = EncDec(params, inference=True)
        self.tokenize = None
        self.untokenize = None
        self.regex_split_tokenizer = None
        self.max_decoder_len = params.max_decoder_len
        self.max_encoder_len = params.max_encoder_len
        self.decoder_vocab = params.decoder_vocab

        self.device = device
        self.cache = {}

    def load(self, model_path: str | Path | None = None, load_model: bool = True):
        if load_model:
            checkpoint_path = (
                Path(model_path)
                if model_path is not None
                else resolve_artifact_path("g2p")
            )
            state_dict = torch.load(checkpoint_path, map_location="cpu")
            if isinstance(state_dict, dict) and "modelo" in state_dict:
                # Backwards compatibility with the previous training checkpoint format.
                state_dict = state_dict["modelo"]
            self.model.load_state_dict(state_dict)
            self.model.to(self.device)
            self.model.eval()

        self.tokenize = json.loads(G2P_TOKENIZE.read_text(encoding="utf8"))

        self.untokenize = json.loads(G2P_UNTOKENIZE.read_text(encoding="utf8"))
        # numeros ficam como strings
        self.untokenize = {int(n): v for n, v in self.untokenize.items()}

        # faz o regex para splitar baseado no tokenizer
        self.regex_split_tokenizer = rf"[{'|'.join([a for a in list(self.tokenize.keys()) if a not in (' ', '2', '3', '.', '?', '!')])}]+"

        self.vocab_size = len(self.tokenize)

    def tokenize_word(self, word: str):
        tokenized = []
        for c in word.lower():
            if c not in self.tokenize:
                c = unidecode(c)

            token = self.tokenize.get(c, None)
            if token is not None:
                tokenized.append(token)
            else:
                return None
        return tokenized

    def untokenize_word(self, tokens: List[int]):
        untokenized = []
        for t in tokens:
            if t <= 0:
                break
            un = self.untokenize[t]
            if len(untokenized) > 0:
                if un != untokenized[-1]:
                    untokenized.append(un)
            else:
                untokenized.append(un)
        return "".join(untokenized)

    @torch.no_grad()
    def predict_word(self, word: str, lang: str):
        # tokeniza
        tokenized_word = self.tokenize_word(word)
        tokenized_word = np.array(tokenized_word) + 8  # tokens extras
        tokenized_word = torch.tensor(tokenized_word).reshape((-1,))

        # adiciona SOS
        lang_token = lang_tokens[lang]
        tokenized_word = torch.concat([torch.ones((1,)) * lang_token, tokenized_word])

        # arruma tipo
        tokenized_word = tokenized_word.long()
        generated_tokens = torch.tensor(lang_token).reshape((-1,)).long()

        # coloca no device correto\
        generated_tokens = generated_tokens.to(self.device)
        tokenized_word = tokenized_word.to(self.device)
        # reseta cache do modelo
        self.model.reset_inference()
        for idx in range(self.max_decoder_len):
            logits = self.model.inference(
                tokenized_word.unsqueeze(0), generated_tokens.unsqueeze(0), pos=idx
            )
            probas = torch.nn.functional.softmax(logits[0, -1], dim=-1).squeeze()
            # new_token = torch.multinomial(probas, 1).reshape((-1,))
            new_token = torch.argmax(probas).reshape((-1,))
            if new_token.detach().cpu().item() in (0, 7):
                break
            else:
                generated_tokens = torch.concat([generated_tokens, new_token])

        # ja gerou agora vamos destokenizar a palavra preditada
        generated_tokens = (
            generated_tokens.detach().cpu().numpy().reshape((-1,)) - 8
        )  # tira os tokens extras
        generated_tokens = list(generated_tokens)

        generated_word = self.untokenize_word(
            generated_tokens[1:]
        )  # tirando o primeiro token que eh da lingua
        return generated_word

    def predict(self, text: str, lang: str):
        text = text.lower()
        palavras_texto = re.findall(r"[a-z]+", text)
        palavras_texto = list(set(palavras_texto))  # so para tirar duplicidades

        for p in palavras_texto:
            phonema = self.predict_word(p, lang=lang)
            text = text.replace(p, phonema)

        return text

    @torch.no_grad()
    def predict_batched_words(
        self, words: List[str], langs: List[str], max_tokens: int = 31
    ):
        words_t = None
        generated_tokens = (
            []
        )  # ja vai montando aqui pq precisa do lang token que eu ja vou usar
        predicted_words = []  # para ter o parzinho do que foi de fato preditado
        for word, lang in zip(words, langs):
            # tokeniza
            tokenized_word = self.tokenize_word(word)
            if tokenized_word is None:
                # eh lixo, nao deu para tokenizar
                continue
            tokenized_word = np.array(tokenized_word) + 8  # tokens extras
            tokenized_word = torch.tensor(tokenized_word).reshape((-1,))

            # ja adiciona o eos e o padding
            tokenized_word = torch.concat(
                [
                    torch.ones((1,)) * lang_tokens[lang],
                    tokenized_word,
                    torch.ones((1,)) * 7,  # eos token
                ]
            )
            if tokenized_word.shape[0] < self.max_encoder_len:
                diff = self.max_encoder_len - tokenized_word.shape[0]
                tokenized_word = torch.concat([tokenized_word, torch.zeros((diff,))])
            elif tokenized_word.shape[0] > self.max_encoder_len:
                continue  # nao vou processar lixo

            tokenized_word = tokenized_word.reshape((1, -1))

            if words_t is None:
                words_t = tokenized_word
            else:
                words_t = torch.concat([words_t, tokenized_word], dim=0)

            generated_tokens.append(lang_tokens[lang])
            predicted_words.append((word, lang))

        # chegando aqui pode ser que nao sobrou ninguem e o words_t eh nulo
        if words_t is None:
            return [], []

        # arruma tipo
        words_t = words_t.long()
        batch_size = words_t.shape[0]

        generated_tokens = torch.tensor(generated_tokens).reshape((batch_size, 1))
        generated_tokens = generated_tokens.long()

        # coloca no device correto\
        generated_tokens = generated_tokens.to(self.device)
        words_t = words_t.to(self.device)
        # zera os caches
        self.model.reset_inference()
        ja_finalizaram = {
            i: False for i in range(batch_size)
        }  # para saber quem do batch ja foi
        for idx in range(self.max_decoder_len):
            logits = self.model.inference(words_t, generated_tokens, pos=idx)
            probas = torch.nn.functional.softmax(logits[:, -1], dim=-1).reshape(
                (-1, 109)
            )  # vocab size
            # new_tokens = torch.multinomial(probas, 1)
            new_tokens = torch.argmax(probas, dim=-1).unsqueeze(1)
            # checa se alguem parou
            for b in range(batch_size):
                if ja_finalizaram[b]:
                    continue
                elif new_tokens[b, 0] == 7:
                    ja_finalizaram[b] = True

            if all(list(ja_finalizaram.values())):
                break
            else:
                generated_tokens = torch.concat([generated_tokens, new_tokens], dim=1)

        # ja gerou agora vamos destokenizar a palavra preditada
        generated_tokens = (
            generated_tokens.detach().cpu().numpy() - 8
        )  # tira os tokens extras
        palavras_geradas = []
        for b in range(batch_size):
            batch_gen_tokens = list(generated_tokens[b])

            generated_word = self.untokenize_word(
                batch_gen_tokens[1:]
            )  # tirando o primeiro token que eh da lingua
            palavras_geradas.append(generated_word)

        return predicted_words, palavras_geradas

    def predict_text_batch(self, text: str, lang: str):
        text = text.lower()
        palavras_texto = self.split_phrase_into_words(text)
        palavras_texto = list(set(palavras_texto))  # so para tirar duplicidades

        # verifica antes se ja nao tem os conjuntos no cache
        cached_phones = []
        cached_words = []
        for w in palavras_texto:
            if (w, lang) in self.cache:
                cached_phones.append(self.cache[(w, lang)])
                cached_words.append(w)

        if len(cached_phones) > 0:  # tinha coisa cacheada, agora precisa tirar do batch
            for w in cached_words:
                palavras_texto.remove(w)

        # agora predita
        if len(palavras_texto) > 0:
            original_pairs, phones = self.predict_batched_words(
                palavras_texto, [lang for _ in range(len(palavras_texto))]
            )
        else:
            phones = []
            original_pairs = []

        # readiciona o cache
        phones += cached_phones
        palavras_texto = [o[0] for o in original_pairs] + cached_words

        for p, pp in zip(palavras_texto, phones):
            text = text.replace(p, pp)
            # atualiza o cache na maldade
            self.cache[(p, lang)] = pp

        return text

    def predict_batch_of_texts(self, texts: list[str], langs: list[str]):
        todas_as_palavras = []
        for t, lang in zip(texts, langs):
            palavras = self.split_phrase_into_words(t.lower())
            palavras = list(set(palavras))

            todas_as_palavras += [(p, lang) for p in palavras]

        # verifica antes se ja nao tem os conjuntos no cache
        cached_phones = []
        cached_words = []
        for w, l in todas_as_palavras:
            if (w, l) in self.cache:
                cached_phones.append(self.cache[(w, l)])
                cached_words.append((w, l))

        palavras_para_predict = copy.copy(todas_as_palavras)
        if len(cached_phones) > 0:  # tinha coisa cacheada, agora precisa tirar do batch
            for w, l in cached_words:
                palavras_para_predict.remove((w, l))

        # agora predita a parada
        if len(palavras_para_predict) > 0:
            original_pairs, phones = self.predict_batched_words(
                [p[0] for p in palavras_para_predict],
                [p[1] for p in palavras_para_predict],
            )
        else:
            original_pairs = []
            phones = []

        # adiciona o cache
        change_pairs = cached_words + original_pairs
        change_phones = cached_phones + phones

        # Preserve original sentence order while applying the cached word-level predictions.
        for i in range(len(texts)):
            texts[i] = texts[i].lower()
            lang = langs[i]
            for pairs, phone in zip(change_pairs, change_phones):
                if pairs[1] == lang:
                    texts[i] = texts[i].replace(pairs[0], phone)
        return texts

    def split_phrase_into_words(self, text):
        # return re.findall(r"[a-z|á|à|é|ó|í|è|ì|ò|ç|ã|õ|â|ô|ê|î|ñ]+", text)
        # precisa limpar um artefato do whisper que tem em alguns
        text = re.sub(r"<\|[a-z]+\|>", "", text)
        words = re.findall(self.regex_split_tokenizer, text)
        # tira duplicidade rapidao
        return list(set(words))
