def numero_a_palabras(numero):
    unidades = [
        "",
        "uno",
        "dos",
        "tres",
        "cuatro",
        "cinco",
        "seis",
        "siete",
        "ocho",
        "nueve",
    ]
    especiales = [
        "diez",
        "once",
        "doce",
        "trece",
        "catorce",
        "quince",
        "dieciséis",
        "diecisiete",
        "dieciocho",
        "diecinueve",
    ]
    decenas = [
        "",
        "",
        "veinte",
        "treinta",
        "cuarenta",
        "cincuenta",
        "sesenta",
        "setenta",
        "ochenta",
        "noventa",
    ]
    centenas = [
        "",
        "ciento",
        "doscientos",
        "trescientos",
        "cuatrocientos",
        "quinientos",
        "seiscientos",
        "setecientos",
        "ochocientos",
        "novecientos",
    ]
    grandes_numeros = ["", "mil", "millón", "mil millones", "billón"]
    grandes_plural = ["", "mil", "millones", "mil millones", "billones"]

    def parcial_a_palabras(n):
        if n == 0:
            return ""
        partes = []
        if n >= 100:
            centena = n // 100
            resto = n % 100
            if centena == 1 and resto == 0:
                partes.append("cien")
            else:
                partes.append(centenas[centena])
            n = resto
        if 10 <= n <= 19:
            partes.append(especiales[n - 10])
        elif n >= 20:
            decena = n // 10
            unidad = n % 10
            partes.append(decenas[decena])
            if unidad > 0:
                partes.append(unidades[unidad])
        elif n > 0:
            partes.append(unidades[n])
        return " y ".join(partes)

    if numero == 0:
        return "cero"

    if numero < 0:
        return "menos " + numero_a_palabras(-numero)

    partes = []
    divisor = 1_000
    i = 0

    while numero > 0:
        parte = numero % divisor
        numero = numero // divisor

        if parte > 0:
            palabras = parcial_a_palabras(parte)
            if i > 0:
                if i == 1 and parte == 1:  # Caso específico para "mil"
                    palabras = grandes_numeros[i]
                else:
                    palabras += (
                        f" {grandes_plural[i]}"
                        if parte > 1
                        else f" {grandes_numeros[i]}"
                    )
            partes.append(palabras)

        i += 1

    return ", ".join(reversed(partes))


# Pruebas de la función
# print(numero_a_palabras(0))  # cero
# print(numero_a_palabras(7))  # siete
# print(numero_a_palabras(15))  # quince
# print(numero_a_palabras(123))  # ciento veintitrés
# print(numero_a_palabras(1000))  # mil
# print(numero_a_palabras(1250))  # mil doscientos cincuenta
# print(numero_a_palabras(1800))  # mil ochocientos
# print(numero_a_palabras(1000000))  # un millón
# print(
#     numero_a_palabras(123456789)
# )  # ciento veintitrés millones, cuatrocientos cincuenta y seis mil, setecientos ochenta y nueve
# print(numero_a_palabras(1_000_000_000_000))  # un billón
# print(
#     numero_a_palabras(-9876543210)
# )  # menos nueve mil ochocientos setenta y seis millones, quinientos cuarenta y tres mil, doscientos diez
