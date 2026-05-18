import argparse
from pathlib import Path

from manisoft.utils import load_json, save_json


def dict_mean(dicts: list[dict[str, float]]) -> dict[str, float]:
    if not dicts:
        return {}
    all_keys = set().union(*dicts)
    mean_dict = {}
    for key in all_keys:
        values = [d[key] for d in dicts if key in d and d[key] != -1]
        mean_dict[key] = sum(values) / len(values)
    return mean_dict


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-dir", type=Path, required=True)
    args = parser.parse_args()

    eval_dir = args.eval_dir
    all_metrics = []
    for category_dir in eval_dir.iterdir():
        success_num = 0
        success_step = 0
        if not category_dir.is_dir():
            continue
        for case_dir in category_dir.iterdir():
            if not case_dir.is_dir():
                continue
            metrics_file = case_dir / "metrics.json"
            if not metrics_file.exists():
                print(f"Metrics file not found: {metrics_file}")
                continue
            metrics = load_json(metrics_file)
            success_num += int(metrics["success"])
            success_step += max(0, metrics["success_step"])
        total_cases = len([i for i in category_dir.iterdir() if i.is_dir()])
        success_rate = success_num / total_cases
        avg_success_step = success_step / success_num if success_num > 0 else -1
        avg_metrics = {
            "success_rate": success_rate,
            "avg_success_step": avg_success_step,
        }
        print(f"Category: {category_dir.name}, Metrics: {avg_metrics}")
        all_metrics.append(avg_metrics)
        save_json(avg_metrics, category_dir / "summary_metrics.json")
    total_metrics = dict_mean(all_metrics)
    print("Total", total_metrics)
    save_json(total_metrics, eval_dir / "metrics.json")


if __name__ == "__main__":
    main()
