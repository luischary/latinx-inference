import re

from src.num_to_text.regras.pt import numero_por_extenso as num_pt
from src.num_to_text.regras.en import number_to_words as num_en
from src.num_to_text.regras.es import numero_a_palabras as num_es
from src.num_to_text.regras.it import numero_in_parole as num_it
from src.num_to_text.regras.fr import nombre_en_mots as num_fr
from src.num_to_text.regras.ro import numar_in_cuvinte as num_ro

from src.num_to_text.regras.moedas import moedas, conversoes

langs = ["pt", "en", "es", "it", "fr", "ro"]
funcs = {
    "pt": num_pt,
    "en": num_en,
    "es": num_es,
    "it": num_it,
    "fr": num_fr,
    "ro": num_ro,
}

juncoes = {"pt": " e ", "en": ", ", "es": ", ", "it": ", ", "fr": ", ", "ro": ", "}

percents = {
    "pt": "por cento",
    "en": "percent",
    "es": "por ciento",
    "it": "per cento",
    "fr": "pour cent",
    "ro": "la sută",
}


def percent_prep(text, lang):
    subs = percents[lang]
    text = text.replace("%", f" {subs}")
    return text


def expand_big_numbers(text, max_nums):
    numbers = re.findall(r"\d+", text)
    for n in numbers:
        if len(n) > max_nums:
            novo = ""
            for numero in n:
                novo += numero + " "
            text = text.replace(n, novo)
    return text


def remove_excessive_spaces(text):
    text = re.sub(r" +", " ", text)
    text = text.replace(" ,", ",")
    while text.startswith(" "):
        text = text[1:]
    while text.endswith(" "):
        text = text[:-1]
    return text


def separar_inteira_decimal(numero_str):
    # Remove quaisquer separadores de milhar (pontos ou vírgulas errantes)
    numero_limpo = re.sub(r"[.,](?=\d{3}(?:[.,]|$))", "", numero_str)

    # Troca vírgula por ponto caso seja separador decimal
    numero_limpo = numero_limpo.replace(",", ".")

    # Divide a parte inteira e a parte decimal
    if "." in numero_limpo:
        parte_inteira, parte_decimal = numero_limpo.split(".")
        return [int(parte_inteira), int(parte_decimal)]
    else:
        return [int(numero_limpo), 0]


def string_num_to_string(string_num, lang):
    """
    Converte um numero em string em sua versao escrita.

    Deixa um espaco no comeco e no final para casos em que o numero
    esta acompanhado de alguma coisa como K8 ou 4Ns

    O espaco deve ser removido no pos processamento caso necessario
    """
    numero, virgula = separar_inteira_decimal(string_num)
    # print(numero, virgula)
    rep_num = funcs[lang](numero)
    if virgula > 0:
        return f" {rep_num}{juncoes[lang]}{funcs[lang](virgula)} "
    return f" {rep_num} "


def converte_numeros_texto(text: str, lang: str, max_nums: int = 7) -> str:
    """
    Dada uma string, se tiver numeros 1298719
    substitui eles por suas respectivas transcrições
    """
    # preparacoes
    text = percent_prep(text, lang)
    text = expand_big_numbers(text, max_nums=max_nums)

    def substituir_valor(match):
        valor = match.group()
        # Verifica se é um valor monetário
        for simbolo, nome_moeda in conversoes[lang].items():
            if valor.startswith(simbolo):
                # Remove o símbolo e converte o valor numérico
                numero = valor.replace(simbolo, "").strip()
                extenso = string_num_to_string(numero, lang)
                return f"{extenso} {nome_moeda}"

        # Caso seja um número simples
        return string_num_to_string(valor, lang)

    # Regex aprimorado para capturar valores monetários e números
    # padrao = r"\b(?:R\$|C\$|A\$|\$|€|£|¥|CHF|MX\$|CLP)?\s?\d{1,3}(?:[.,]\d{3})*(?:[.,]\d{2})?\b"
    padrao = r"(?<!\w)(?:R\$|C\$|A\$|\$|€|£|¥|CHF|MX\$|CLP|RON)\s?\d{1,3}(?:[.,]\d{3})*(?:[.,]\d{2})?|(?<!\w)\d{1,3}(?:[.,]\d{3})*(?:[.,]\d{2})?(?!\w)|\d+"
    texto_com_substituicoes = re.sub(padrao, substituir_valor, text)

    # pos processamento
    texto_com_substituicoes = remove_excessive_spaces(texto_com_substituicoes)

    return texto_com_substituicoes


if __name__ == "__main__":
    textos = [
        "O evento custa R$ 120,00. Temos $150,00 disponíveis. O custo total é €50. Mas isso é só até o dia 5.",
        "The event costs R$ 120,00. We have $150,00 available. The total cost is €50. But only until day 5.",
        "K8",
        "46,000",
        "R$3,500 R$ 3,500",
        "1.000",
        "R$47,00 R$ 47,00",
        "1,5 1,43",
        "21-day",
        "87%",
        "anota ai o meu cpf: 37767917821",
        "voce deve ligar no numero (11)994885560",
        "4Ns",
    ]

    for texto in textos:
        print("*" * 50)
        print(texto)
        for lang in langs:
            texto_convertido = converte_numeros_texto(texto, lang)
            print(lang, " - ", texto_convertido)
        print()
