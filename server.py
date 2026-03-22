import torch
from flwr.app import ArrayRecord, ConfigRecord, Context, MetricRecord
from flwr.serverapp import Grid, ServerApp
from flwr.serverapp.strategy import FedAvg

from config import FRACTION_EVALUATE, LR, NUM_ROUNDS, create_run_plot_output_dir
from draw import plot_client_distribution, plot_round_accuracy
from task import Net, load_centralized_dataset, test_fn


server_app = ServerApp()

@server_app.main()
def main(grid: Grid, context: Context) -> None:
    """Main entry point for the ServerApp."""
    # 初始化模型
    global_model = Net()
    arrays = ArrayRecord(global_model.state_dict())

    # 初始化聚合策略
    strategy = FedAvg(fraction_evaluate=FRACTION_EVALUATE)

    # 開始執行策略 跑 num_rounds 次
    result = strategy.start(
        grid=grid,
        initial_arrays=arrays,
        train_config=ConfigRecord({"lr": LR}),
        num_rounds=NUM_ROUNDS,
        evaluate_fn=global_evaluate,
    )

    run_plot_dir = create_run_plot_output_dir()
    rounds, accuracies = _extract_round_accuracies(result)
    if rounds and accuracies:
        plot_round_accuracy(
            rounds=rounds,
            accuracies=accuracies,
            save_dir=run_plot_dir,
            save_name="round_accuracy.png",
            show_plot=False,
        )
    else:
        print("No round accuracy data found, skip round accuracy plot.")

    plot_client_distribution(
        save_dir=run_plot_dir,
        save_name="client_distribution.png",
        show_plot=False,
        add_timestamp=False,
    )
    print(f"Saved plots directory: {run_plot_dir.resolve()}")

    # 將最終模型存進硬碟
    print("\nSaving final model to disk...")
    state_dict = result.arrays.to_torch_state_dict()
    torch.save(state_dict, "final_model.pt")


def global_evaluate(server_round: int, arrays: ArrayRecord) -> MetricRecord:
    """Evaluate model on central data."""

    # Load the model and initialize it with the received weights
    model = Net()
    model.load_state_dict(arrays.to_torch_state_dict())
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model.to(device)

    # Load entire test set
    test_dataloader = load_centralized_dataset()

    # Evaluate the global model on the test set
    test_loss, test_acc = test_fn(model, test_dataloader, device)

    # Return the evaluation metrics
    return MetricRecord({"accuracy": test_acc, "loss": test_loss})


def _extract_round_accuracies(result) -> tuple[list[int], list[float]]:
    """Extract centralized/global accuracy metrics from Flower result object."""
    metrics_centralized = getattr(result, "evaluate_metrics_serverapp", None)
    if metrics_centralized is None:
        metrics_centralized = getattr(result, "metrics_centralized", None)
    if metrics_centralized is None:
        return [], []

    rounds: list[int] = []
    accuracies: list[float] = []

    if isinstance(metrics_centralized, dict):
        items = sorted(metrics_centralized.items(), key=lambda item: int(item[0]))
        for round_idx, metrics in items:
            accuracy = _extract_accuracy(metrics)
            if accuracy is None:
                continue
            rounds.append(int(round_idx))
            accuracies.append(float(accuracy))

    elif isinstance(metrics_centralized, list):
        for idx, metrics in enumerate(metrics_centralized):
            accuracy = _extract_accuracy(metrics)
            if accuracy is None:
                continue
            rounds.append(idx)
            accuracies.append(float(accuracy))

    return rounds, accuracies


def _extract_accuracy(metrics) -> float | None:
    if isinstance(metrics, dict):
        value = metrics.get("accuracy")
        return float(value) if value is not None else None

    if hasattr(metrics, "get"):
        value = metrics.get("accuracy")
        return float(value) if value is not None else None

    if hasattr(metrics, "items"):
        maybe_dict = dict(metrics.items())
        value = maybe_dict.get("accuracy")
        return float(value) if value is not None else None

    return None