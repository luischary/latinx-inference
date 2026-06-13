def numar_in_cuvinte(numar):
    """
    Converte um número inteiro em sua forma escrita em romeno, de maneira simplificada.
    Ex.:  0 -> zero
         13 -> treisprezece
         45 -> patruzeci si cinci
       1000 -> o mie
       2000 -> doua mii
    etc.
    """

    # Palavras básicas
    # Observação: aqui utilizamos 'si' sem acento (em vez de 'și') por simplicidade.
    # Se desejar usar diacríticos romenos, substitua por 'și', 'ș', 'ț', etc.
    unitati = [
        "",  # 0 (tratado separadamente)
        "unu",  # 1
        "doi",  # 2
        "trei",  # 3
        "patru",  # 4
        "cinci",  # 5
        "sase",  # 6
        "sapte",  # 7
        "opt",  # 8
        "noua",  # 9
    ]

    # De 10 a 19 (formas especiais)
    speciale = [
        "zece",  # 10
        "unsprezece",  # 11
        "doisprezece",  # 12
        "treisprezece",  # 13
        "paisprezece",  # 14
        "cincisprezece",  # 15
        "saisprezece",  # 16
        "saptesprezece",  # 17
        "optsprezece",  # 18
        "nouasprezece",  # 19
    ]

    # Dezenas (20, 30, 40, ... 90)
    zeci = [
        "",  # 0..9 (uso interno)
        "",  # 10..19 (uso interno)
        "douazeci",  # 20
        "treizeci",  # 30
        "patruzeci",  # 40
        "cincizeci",  # 50
        "saizeci",  # 60
        "saptezeci",  # 70
        "optzeci",  # 80
        "nouazeci",  # 90
    ]

    # Centenas (100, 200, 300, ... 900)
    sute = [
        "",
        "o suta",  # 100
        "doua sute",  # 200
        "trei sute",  # 300
        "patru sute",  # 400
        "cinci sute",  # 500
        "sase sute",  # 600
        "sapte sute",  # 700
        "opt sute",  # 800
        "noua sute",  # 900
    ]

    # Para grandes números, usaremos (singular, plural, forma_1_unico)
    # onde forma_1_unico é o que usamos se a parcela for exatamente 1.
    # Ex.: 1 mie -> "o mie",   1 milion -> "un milion"
    #      2 mii -> "doua mii", etc.
    #      Nota: esta abordagem é simples e não lida com todos os casos de flexão.
    mari = [
        ("", "", ""),  # 10^0  (sem sufixo)
        ("mie", "mii", "o mie"),  # 10^3
        ("milion", "milioane", "un milion"),  # 10^6
        ("miliard", "miliarde", "un miliard"),  # 10^9
        ("trilion", "trilioane", "un trilion"),  # 10^12
        # etc. Adicione mais se precisar.
    ]

    def parte_mica_in_cuvinte(n):
        """
        Converte um número até 999 em romeno (sem sufixo de 'mii', 'milioane', etc.),
        de forma simplificada.
        """
        if n == 0:
            return ""

        parti = []

        # Centenas
        if n >= 100:
            c = n // 100
            rest = n % 100
            parti.append(sute[c])
            n = rest

        # Dezenas e unidades
        if 10 <= n <= 19:
            parti.append(speciale[n - 10])
        elif n >= 20:
            d = n // 10
            u = n % 10
            if zeci[d]:
                parti.append(zeci[d])
            if u > 0:
                # Em romeno, normalmente se usa "si" entre a dezena e a unidade:
                # ex.: "douazeci si unu"
                parti[-1] += f" si {unitati[u]}"  # concatenamos na mesma "dezena"
        elif n > 0:
            # Unidades simples (1..9)
            parti.append(unitati[n])

        # Juntamos tudo com espaço simples (ou poderíamos usar " si " em alguns casos)
        return " ".join([p for p in parti if p])

    # Caso especial para 0
    if numar == 0:
        return "zero"

    # Caso negativo
    if numar < 0:
        return "minus " + numar_in_cuvinte(-numar)

    # Agora separamos o número em blocos de até 3 dígitos (milhares, milhões, etc.)
    # semelhante à lógica do código em português.
    parti_text = []
    i = 0
    while numar > 0 and i < len(mari):
        bloc = numar % 1000  # pega os últimos 3 dígitos
        numar = numar // 1000

        if bloc > 0:
            # Convertemos este bloco em romeno
            text_bloc = parte_mica_in_cuvinte(bloc).strip()
            singular, plural, form_1 = mari[i]

            if i == 0:
                # Não há sufixo aqui (é a parte "simples", até 999)
                parti_text.append(text_bloc)
            else:
                # Temos um sufixo (mie, milion, etc.)
                if bloc == 1:
                    # Se a parte for exatamente 1, usamos a forma especial, ex.: "o mie", "un milion"
                    parti_text.append(form_1)
                else:
                    # bloc > 1
                    # Em romeno correto, haveria casos de "doua mii", "douazeci si doua de mii" etc.
                    # Mas aqui simplificamos e apenas combinamos:
                    # <text_bloc> <plural>
                    parti_text.append(f"{text_bloc} {plural}")

        i += 1

    # Reverte a ordem pois o último bloco processado é o mais significativo
    return ", ".join(reversed(parti_text)).strip()


# Testando a função
# print(numar_in_cuvinte(1000))  # mil
# print(numar_in_cuvinte(1250))  # mil duzentos e cinquenta
# print(numar_in_cuvinte(1800))  # mil e oitocentos
# print(numar_in_cuvinte(2000000))  # dois milhões
# print(numar_in_cuvinte(3000000000))  # três bilhões
