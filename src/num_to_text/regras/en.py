def number_to_words(number):
    units = ["", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]
    teens = [
        "ten",
        "eleven",
        "twelve",
        "thirteen",
        "fourteen",
        "fifteen",
        "sixteen",
        "seventeen",
        "eighteen",
        "nineteen",
    ]
    tens = [
        "",
        "",
        "twenty",
        "thirty",
        "forty",
        "fifty",
        "sixty",
        "seventy",
        "eighty",
        "ninety",
    ]
    hundreds = [
        "",
        "one hundred",
        "two hundred",
        "three hundred",
        "four hundred",
        "five hundred",
        "six hundred",
        "seven hundred",
        "eight hundred",
        "nine hundred",
    ]
    large_numbers = ["", "thousand", "million", "billion", "trillion"]

    def partial_to_words(n):
        if n == 0:
            return ""
        parts = []
        if n >= 100:
            hundred = n // 100
            remainder = n % 100
            parts.append(hundreds[hundred])
            n = remainder
        if 10 <= n <= 19:
            parts.append(teens[n - 10])
        elif n >= 20:
            ten = n // 10
            unit = n % 10
            parts.append(tens[ten])
            if unit > 0:
                parts.append(units[unit])
        elif n > 0:
            parts.append(units[n])
        return " ".join(parts)

    if number == 0:
        return "zero"

    if number < 0:
        return "minus " + number_to_words(-number)

    parts = []
    divisor = 1_000
    i = 0

    while number > 0:
        part = number % divisor
        number = number // divisor

        if part > 0:
            words = partial_to_words(part)
            if i > 0:
                if part > 1:
                    words += f" {large_numbers[i]}"
                else:
                    words += f" {large_numbers[i]}"
            parts.append(words)

        i += 1

    return ", ".join(reversed(parts))
