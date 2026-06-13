def numero_por_extenso(numero):
    unidades = [
        "",
        "um",
        "dois",
        "três",
        "quatro",
        "cinco",
        "seis",
        "sete",
        "oito",
        "nove",
    ]
    especiais = [
        "dez",
        "onze",
        "doze",
        "treze",
        "quatorze",
        "quinze",
        "dezesseis",
        "dezessete",
        "dezoito",
        "dezenove",
    ]
    dezenas = [
        "",
        "",
        "vinte",
        "trinta",
        "quarenta",
        "cinquenta",
        "sessenta",
        "setenta",
        "oitenta",
        "noventa",
    ]
    centenas = [
        "",
        "cento",
        "duzentos",
        "trezentos",
        "quatrocentos",
        "quinhentos",
        "seiscentos",
        "setecentos",
        "oitocentos",
        "novecentos",
    ]
    grandes_numeros = ["", "mil", "milhão", "bilhão", "trilhão"]
    grandes_plural = ["", "mil", "milhões", "bilhões", "trilhões"]

    def extenso_parcial(n):
        if n == 0:
            return ""
        partes = []
        if n >= 100:
            centena = n // 100
            resto = n % 100
            if centena == 1 and resto == 0:
                partes.append("cem")
            else:
                partes.append(centenas[centena])
            n = resto
        if 10 <= n <= 19:
            partes.append(especiais[n - 10])
        elif n >= 20:
            dezena = n // 10
            unidade = n % 10
            partes.append(dezenas[dezena])
            if unidade > 0:
                partes.append(unidades[unidade])
        elif n > 0:
            partes.append(unidades[n])
        return " e ".join(partes)

    if numero == 0:
        return "zero"

    if numero < 0:
        return "menos " + numero_por_extenso(-numero)

    partes = []
    divisor = 1_000
    i = 0

    while numero > 0:
        parte = numero % divisor
        numero = numero // divisor

        if parte > 0:
            por_extenso = extenso_parcial(parte)
            if i > 0:
                if i == 1:  # Caso específico para "mil"
                    if parte > 1:
                        por_extenso += f" {grandes_plural[i]}"
                    else:
                        por_extenso = grandes_numeros[i]
                else:
                    if parte == 1:
                        por_extenso += f" {grandes_numeros[i]}"
                    else:
                        por_extenso += f" {grandes_plural[i]}"
            partes.append(por_extenso)

        i += 1

    return ", ".join(reversed(partes))


# Testando a função
# print(numero_por_extenso(1000))  # mil
# print(numero_por_extenso(1250))  # mil duzentos e cinquenta
# print(numero_por_extenso(1800))  # mil e oitocentos
# print(numero_por_extenso(2000000))  # dois milhões
# print(numero_por_extenso(3000000000))  # três bilhões
