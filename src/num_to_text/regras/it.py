def numero_in_parole(numero):
    unita = [
        "",
        "uno",
        "due",
        "tre",
        "quattro",
        "cinque",
        "sei",
        "sette",
        "otto",
        "nove",
    ]
    speciali = [
        "dieci",
        "undici",
        "dodici",
        "tredici",
        "quattordici",
        "quindici",
        "sedici",
        "diciassette",
        "diciotto",
        "diciannove",
    ]
    decine = [
        "",
        "",
        "venti",
        "trenta",
        "quaranta",
        "cinquanta",
        "sessanta",
        "settanta",
        "ottanta",
        "novanta",
    ]
    centinaia = [
        "",
        "cento",
        "duecento",
        "trecento",
        "quattrocento",
        "cinquecento",
        "seicento",
        "settecento",
        "ottocento",
        "novecento",
    ]
    grandi_numeri = ["", "mille", "milione", "miliardo", "bilione"]
    grandi_plurali = ["", "mila", "milioni", "miliardi", "bilioni"]

    def parziale_in_parole(n):
        if n == 0:
            return ""
        parti = []
        if n >= 100:
            centinaia_indice = n // 100
            resto = n % 100
            parti.append(centinaia[centinaia_indice])
            n = resto
        if 10 <= n <= 19:
            parti.append(speciali[n - 10])
        elif n >= 20:
            decina = n // 10
            unita_numero = n % 10
            parte_decina = decine[decina]
            if unita_numero in [1, 8]:  # Troncamento di "i" in "venti", "trenta", ecc.
                parte_decina = parte_decina[:-1]
            parti.append(parte_decina)
            if unita_numero > 0:
                parti.append(unita[unita_numero])
        elif n > 0:
            parti.append(unita[n])
        return "".join(parti)

    if numero == 0:
        return "zero"

    if numero < 0:
        return "meno " + numero_in_parole(-numero)

    parti = []
    divisore = 1_000
    i = 0

    while numero > 0:
        parte = numero % divisore
        numero = numero // divisore

        if parte > 0:
            parole = parziale_in_parole(parte)
            if i > 0:
                if i == 1:  # Caso speciale per "mille"
                    if parte == 1:
                        parole = grandi_numeri[i]
                    else:
                        parole += f" {grandi_plurali[i]}"
                else:
                    parole += (
                        f" {grandi_plurali[i]}" if parte > 1 else f" {grandi_numeri[i]}"
                    )
            parti.append(parole)

        i += 1

    return ", ".join(reversed(parti))


# # Test della funzione
# print(numero_in_parole(0))  # zero
# print(numero_in_parole(7))  # sette
# print(numero_in_parole(15))  # quindici
# print(numero_in_parole(123))  # centoventitré
# print(numero_in_parole(1000))  # mille
# print(numero_in_parole(1250))  # mille duecentocinquanta
# print(numero_in_parole(1800))  # milleottocento
# print(numero_in_parole(1000000))  # un milione
# print(
#     numero_in_parole(123456789)
# )  # centoventitré milioni, quattrocentocinquantaseimila, settecentottantanove
# print(numero_in_parole(1_000_000_000_000))  # un bilione
# print(
#     numero_in_parole(-9876543210)
# )  # meno nove miliardi, ottocentosettantasei milioni, cinquecentoquarantatremila, duecentodieci
