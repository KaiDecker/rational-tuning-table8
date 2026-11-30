"""Exercise the deployed Gradio API with synthetic and uploaded inputs."""

import csv
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from gradio_client import Client, handle_file

from engine import OBJECTIVES, OPTIMIZERS, example_data


def check_policy(result, methods, models, n_test):
    figure, table, status, downloaded = result
    config = json.loads(Path(downloaded).read_text(encoding="utf-8"))
    assert config["test_rows"] == n_test
    assert sorted(item["name"] for item in config["models"]) == sorted(models)
    assert len(table["data"]) == len(methods)
    assert config["recommended_method"] in methods
    assert all(len(item["thresholds"]) == len(models) - 1 for item in config["policies"])
    assert all(0 <= item["test_error"] <= 1 for item in config["policies"])
    assert "Thresholds" in status and figure["type"] == "plotly"
    return config


def main():
    client = Client(sys.argv[1], verbose=False)
    assert len(client.predict("MMLU", "Fixed endpoints", api_name="/statistics")["data"]) == 4
    assert len(client.predict("GSM8K", api_name="/inspect")) == 26
    names, train, train_labels, test, test_labels = example_data()
    result = client.predict("Synthetic example", None, list(names), "1, 4, 16", 30, 2026, .5,
                            list(OPTIMIZERS), OBJECTIVES[0], 4., True, False, api_name="/optimize")
    config = check_policy(result, OPTIMIZERS, names, len(test))
    assert config["training_target_met"]
    assert all("wall_seconds" in item for item in config["policies"])
    with TemporaryDirectory() as folder:
        path = Path(folder) / "example.csv"
        with path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["split", *[f"confidence_{name}" for name in names], *[f"correct_{name}" for name in names]])
            writer.writerows(["train", *scores, *map(int, labels)] for scores, labels in zip(train[:34], train_labels[:34]))
            writer.writerows(["test", *scores, *map(int, labels)] for scores, labels in zip(test[:32], test_labels[:32]))
        selected = ["Expert", "Swift"]
        methods = ["Grid Search"]
        result = client.predict("Upload CSV", handle_file(path), selected, "2, 1", 25, 2028, .5, methods,
                                OBJECTIVES[1], 0., False, True, api_name="/optimize")
        config = check_policy(result, methods, selected, 32)
        assert [item["name"] for item in config["models"]] == selected
        assert all(item["calibration"] is not None for item in config["models"])
        assert not config["training_target_met"]
    print("Verified all optimizers, budget, unattainable error target, calibration, upload, export and evidence.")


if __name__ == "__main__":
    main()
