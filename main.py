import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline

# -------------------------------
# Load existing tasks
# -------------------------------
try:
    tasks = pd.read_csv("tasks.csv")
except FileNotFoundError:
    tasks = pd.DataFrame(columns=["description", "priority"])


# -------------------------------
# Save tasks
# -------------------------------
def save_tasks():
    tasks.to_csv("tasks.csv", index=False)


# -------------------------------
# Train Machine Learning Model
# -------------------------------
def train_model():
    global model

    if len(tasks) >= 2:
        model = make_pipeline(
            CountVectorizer(),
            MultinomialNB()
        )

        model.fit(tasks["description"], tasks["priority"])
    else:
        model = None


train_model()


# -------------------------------
# Add Task
# -------------------------------
def add_task(description, priority):
    global tasks

    priority = priority.capitalize()

    if priority not in ["Low", "Medium", "High"]:
        print("Invalid Priority!")
        return

    new_task = pd.DataFrame({
        "description": [description],
        "priority": [priority]
    })

    tasks = pd.concat([tasks, new_task], ignore_index=True)

    save_tasks()
    train_model()

    print("Task Added Successfully!")


# -------------------------------
# Remove Task
# -------------------------------
def remove_task(description):
    global tasks

    if description in tasks["description"].values:

        tasks = tasks[tasks["description"] != description]

        save_tasks()
        train_model()

        print("Task Removed Successfully!")

    else:
        print("Task Not Found.")


# -------------------------------
# List Tasks
# -------------------------------
def list_tasks():

    if tasks.empty:
        print("\nNo Tasks Available.")
        return

    print("\n----------- Task List -----------")
    print(tasks.to_string(index=False))


# -------------------------------
# Recommend Priority using ML
# -------------------------------
def recommend_priority():

    if model is None:
        print("\nNot enough data to train the model.")
        return

    task = input("Enter a new task description: ")

    prediction = model.predict([task])[0]

    print("\nRecommended Priority:", prediction)


# -------------------------------
# Show Tasks Sorted by Priority
# -------------------------------
def prioritize_tasks():

    if tasks.empty:
        print("No Tasks Available.")
        return

    priority_order = {
        "High": 1,
        "Medium": 2,
        "Low": 3
    }

    sorted_tasks = tasks.copy()

    sorted_tasks["Order"] = sorted_tasks["priority"].map(priority_order)

    sorted_tasks = sorted_tasks.sort_values("Order")

    sorted_tasks = sorted_tasks.drop(columns=["Order"])

    print("\n------ Prioritized Tasks ------")
    print(sorted_tasks.to_string(index=False))


# -------------------------------
# Update Priority
# -------------------------------
def update_priority():

    global tasks

    if tasks.empty:
        print("No Tasks Available.")
        return

    description = input("Enter task description: ")

    if description not in tasks["description"].values:
        print("Task Not Found.")
        return

    new_priority = input("Enter new priority (Low/Medium/High): ").capitalize()

    if new_priority not in ["Low", "Medium", "High"]:
        print("Invalid Priority.")
        return

    tasks.loc[tasks["description"] == description, "priority"] = new_priority

    save_tasks()
    train_model()

    print("Priority Updated Successfully!")


# -------------------------------
# Search Task
# -------------------------------
def search_task():

    if tasks.empty:
        print("No Tasks Available.")
        return

    keyword = input("Enter keyword to search: ").lower()

    result = tasks[tasks["description"].str.lower().str.contains(keyword)]

    if result.empty:
        print("No Matching Tasks Found.")
    else:
        print(result.to_string(index=False))


# -------------------------------
# Main Menu
# -------------------------------
while True:

    print("\n========== TASK MANAGEMENT APP ==========")
    print("1. Add Task")
    print("2. Remove Task")
    print("3. List Tasks")
    print("4. Recommend Priority (ML)")
    print("5. Show Prioritized Tasks")
    print("6. Update Priority")
    print("7. Search Task")
    print("8. Exit")

    choice = input("\nEnter your choice: ")

    if choice == "1":
        description = input("Enter Task Description: ")
        priority = input("Enter Priority (Low/Medium/High): ")
        add_task(description, priority)

    elif choice == "2":
        description = input("Enter Task Description to Remove: ")
        remove_task(description)

    elif choice == "3":
        list_tasks()

    elif choice == "4":
        recommend_priority()

    elif choice == "5":
        prioritize_tasks()

    elif choice == "6":
        update_priority()

    elif choice == "7":
        search_task()

    elif choice == "8":
        print("Thank you for using Task Management App!")
        break

    else:
        print("Invalid Choice! Please Try Again.")