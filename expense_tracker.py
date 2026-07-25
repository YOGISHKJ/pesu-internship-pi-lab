# Expense Tracker with Error Handling

total = 0

print("===== Expense Tracker =====")
print("Enter your expenses one by one.")
print("Type 'done' to finish.\n")

while True:
    expense = input("Enter expense: ")

    if expense.lower() == "done":
        break

    try:
        total += float(expense)
    except ValueError:
        print("Invalid input! Please enter a valid number.")

print("\n===== Expense Summary =====")
print(f"Total Spent: ₹{total:.2f}")