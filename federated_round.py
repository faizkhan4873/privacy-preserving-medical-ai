import subprocess
from pathlib import Path
from server.evaluator import evaluate_global_model

NUM_ROUNDS = 3

LOG_DIR = Path("logs")
LOG_DIR.mkdir(exist_ok=True)

LOG_FILE = LOG_DIR / "federated_training.log"

for round_num in range(1, NUM_ROUNDS + 1):

    print("\n" + "=" * 50)
    print(f"FEDERATED ROUND {round_num}")
    print("=" * 50)

    
    # Train hospitals
    
    subprocess.run(
        ["python", "-m", "clients.local_trainer", "hospital_A"]
    )

    subprocess.run(
        ["python", "-m", "clients.local_trainer", "hospital_B"]
    )

    subprocess.run(
        ["python", "-m", "clients.local_trainer", "hospital_C"]
    )

    
    # FedAvg
    
    subprocess.run(
        ["python", "-m", "server.fedavg"]
    )
    
    
    accuracy, loss = evaluate_global_model()

with open(LOG_FILE, "a") as f:

    f.write(
        f"Round {round_num}\n"
    )

    f.write(
        f"Accuracy: {accuracy:.4f}\n"
    )

    f.write(
        f"Loss: {loss:.4f}\n\n"
    )

print(
    f"Round {round_num} "
    f"Accuracy: {accuracy:.4f}"
)

print(
    f"Round {round_num} "
    f"Loss: {loss:.4f}"
)

print("\nFederated Training Complete!")