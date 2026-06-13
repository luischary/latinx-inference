def nombre_en_mots(nombre):
    unites = [
        "",
        "un",
        "deux",
        "trois",
        "quatre",
        "cinq",
        "six",
        "sept",
        "huit",
        "neuf",
    ]
    speciales = [
        "dix",
        "onze",
        "douze",
        "treize",
        "quatorze",
        "quinze",
        "seize",
        "dix-sept",
        "dix-huit",
        "dix-neuf",
    ]
    dizaines = [
        "",
        "",
        "vingt",
        "trente",
        "quarante",
        "cinquante",
        "soixante",
        "soixante",
        "quatre-vingt",
        "quatre-vingt",
    ]
    grandes_nombres = ["", "mille", "million", "milliard", "billion"]
    grandes_pluriels = ["", "mille", "millions", "milliards", "billions"]

    def partiel_en_mots(n):
        if n == 0:
            return ""
        parties = []
        if n >= 100:
            centaine = n // 100
            reste = n % 100
            if centaine > 1:
                parties.append(unites[centaine] + " cent")
            else:
                parties.append("cent")
            n = reste
        if 10 <= n <= 19:
            parties.append(speciales[n - 10])
        elif n >= 20:
            dizaine = n // 10
            unite = n % 10
            partie_dizaine = dizaines[dizaine]
            if dizaine == 7 or dizaine == 9:
                partie_dizaine += "-" + speciales[unite] if unite > 0 else speciales[0]
            else:
                if unite == 1:
                    partie_dizaine += "-et-" + unites[unite]
                elif unite > 0:
                    partie_dizaine += "-" + unites[unite]
            parties.append(partie_dizaine)
        elif n > 0:
            parties.append(unites[n])
        return " ".join(parties)

    if nombre == 0:
        return "zéro"

    if nombre < 0:
        return "moins " + nombre_en_mots(-nombre)

    parties = []
    diviseur = 1_000
    i = 0

    while nombre > 0:
        partie = nombre % diviseur
        nombre = nombre // diviseur

        if partie > 0:
            mots = partiel_en_mots(partie)
            if i > 0:
                if i == 1 and partie == 1:  # Cas particulier pour "mille"
                    mots = grandes_nombres[i]
                else:
                    mots += (
                        f" {grandes_pluriels[i]}"
                        if partie > 1
                        else f" {grandes_nombres[i]}"
                    )
            parties.append(mots)

        i += 1

    return ", ".join(reversed(parties))


# Tests de la fonction
# print(nombre_en_mots(0))  # zéro
# print(nombre_en_mots(7))  # sept
# print(nombre_en_mots(15))  # quinze
# print(nombre_en_mots(123))  # cent vingt-trois
# print(nombre_en_mots(1000))  # mille
# print(nombre_en_mots(1250))  # mille deux cent cinquante
# print(nombre_en_mots(1800))  # mille huit cents
# print(nombre_en_mots(1000000))  # un million
# print(
#     nombre_en_mots(123456789)
# )  # cent vingt-trois millions, quatre cent cinquante-six mille, sept cent quatre-vingt-neuf
# print(nombre_en_mots(1_000_000_000_000))  # un billion
# print(
#     nombre_en_mots(-9876543210)
# )  # moins neuf milliards, huit cent soixante-seize millions, cinq cent quarante-trois mille, deux cent dix
