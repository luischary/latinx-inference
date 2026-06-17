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
