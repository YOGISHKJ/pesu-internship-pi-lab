import random
import string

print("===== Strong Password Generator =====")

length = int(input("Enter password length (minimum 4): "))

if length < 4:
    print("Password length must be at least 4.")
else:
    password = [
        random.choice(string.ascii_uppercase),
        random.choice(string.ascii_lowercase),
        random.choice(string.digits),
        random.choice(string.punctuation)
    ]

    remaining = length - 4
    all_characters = string.ascii_letters + string.digits + string.punctuation

    for _ in range(remaining):
        password.append(random.choice(all_characters))

    random.shuffle(password)

    print("\nGenerated Password:", "".join(password))