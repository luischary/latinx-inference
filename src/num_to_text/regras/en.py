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


# Testing the function
# print(number_to_words(0))  # zero
# print(number_to_words(7))  # seven
# print(number_to_words(15))  # fifteen
# print(number_to_words(123))  # one hundred twenty-three
# print(number_to_words(1000))  # one thousand
# print(number_to_words(1250))  # one thousand two hundred fifty
# print(number_to_words(1800))  # one thousand eight hundred
# print(number_to_words(1000000))  # one million
# print(
#     number_to_words(123456789)
# )  # one hundred twenty-three million, four hundred fifty-six thousand, seven hundred eighty-nine
# print(number_to_words(1_000_000_000_000))  # one trillion
# print(
#     number_to_words(-9876543210)
# )  # minus nine billion, eight hundred seventy-six million, five hundred forty-three thousand, two hundred ten
