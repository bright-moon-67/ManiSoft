import argparse
import os
from pathlib import Path

import matplotlib.pyplot as plt
from stable_baselines3 import SAC
from stable_baselines3.common import results_plotter
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.results_plotter import plot_results
from stable_baselines3.common.vec_env import SubprocVecEnv
from stable_baselines3.sac import MlpPolicy
from tqdm import tqdm

from manisoft.envs import (
    BaseEnvironment,
    RLTrainEvalEnvironment,
    SB3TrainWrappedEnvironment,
)
from manisoft.utils import (
    dict_average,
    load_pickle,
    load_yaml,
    save_jsonl,
    save_pickle,
    save_yaml,
    set_seed,
)


class ProgressBarCallback:

    def __init__(
        self,
        total_timesteps: int,
        work_dir: Path,
        save_step: int = 1e4,
    ):
        self.tracker = 0
        self.save_step = save_step
        self.pbar = tqdm(
            total=total_timesteps,
            desc="Training Progress",
            leave=False,
        )
        self.work_dir = work_dir

    def __call__(self, locals_, globals_):
        self.pbar.update(1)
        self.tracker += 1
        if self.tracker % self.save_step == 0:
            locals_["self"].save(
                self.work_dir / f"policy_step_{self.tracker}.zip"
            )
            ckpts = list_checkpoints(self.work_dir)
            if len(ckpts) > 2:
                os.remove(self.work_dir / ckpts[0])
        return True

    def close(self):
        self.pbar.close()


def list_checkpoints(work_dir: Path) -> list[str]:
    return sorted(
        [
            f for f in os.listdir(work_dir)
            if f.startswith("policy_") and f.endswith(".zip")
        ],
        key=lambda x: int(x.split("_step_")[-1].split(".")[0]),
    )


def make_env(index: int, config_path: Path, work_dir: Path):

    def _init():
        env = SB3TrainWrappedEnvironment.from_yaml(config_path)
        return Monitor(env, str(work_dir / f"monitor_{index}.csv"))

    return _init


def process_metrics(metrics: list[dict[str, float]]):
    avg_metric = {
        k: round(v, 3)
        for k, v in dict_average(metrics, exclude=["info"]).items()
    }
    if "finished_index" in metrics[0]:
        finished_indices = [
            index for m in metrics if (index := m["finished_index"]) != -1
        ]
        if len(finished_indices) == 0:
            avg_metric["success_rate"] = 0
            avg_metric["finished_index"] = -1
        else:
            avg_metric["success_rate"] = round(
                100 * len(finished_indices) / len(metrics), 3
            )
            avg_metric["finished_index"] = round(
                sum(finished_indices) / len(finished_indices), 3
            )
    metrics.append(avg_metric)
    return metrics


def overwrite_config(config: dict, overwrite_str: str) -> dict:
    if overwrite_str == "":
        return config
    for item in overwrite_str.split(","):
        key, value = item.split("=")
        keys = key.split(".")
        sub_config = config
        for k in keys[:-1]:
            sub_config = sub_config[k]
            value = eval(value)
        sub_config[keys[-1]] = value
    return config


def train(args: argparse.Namespace, config_path: Path, work_dir: Path) -> SAC:
    env = SubprocVecEnv([
        make_env(i, config_path, work_dir)
        for i in range(args.env_parallel_num)
    ])
    model = SAC(
        env=env,
        verbose=1,
        seed=args.seed,
        policy=MlpPolicy,
        buffer_size=2000000,
    )
    model.set_env(env)

    ckpts = list_checkpoints(work_dir)
    if ckpts:
        print(f"Resuming from checkpoint: {ckpts[-1]}")
        model = SAC.load(
            str(work_dir / ckpts[-1]),
            env=env,
            verbose=1,
            policy=MlpPolicy,
            seed=args.seed,
            buffer_size=2000000,
        )
        model.set_env(env)
        resume_step = int(ckpts[-1].split("_step_")[-1].split(".")[0])
        args.total_timesteps -= resume_step
    elif args.pretrained:
        print(f"Pretrained model: {args.pretrained}")
        model = SAC.load(
            args.pretrained,
            env=env,
            verbose=1,
            policy=MlpPolicy,
            seed=args.seed,
            buffer_size=2000000,
        )
        model.set_env(env)

    callback = ProgressBarCallback(
        args.total_timesteps // args.env_parallel_num,
        work_dir=work_dir,
    )
    model.learn(
        total_timesteps=int(args.total_timesteps),
        callback=callback,
    )
    model.save(work_dir / "policy.zip")
    plot_results(
        [str(work_dir)],
        int(args.total_timesteps),
        results_plotter.X_TIMESTEPS,
        "SAC",
    )
    plt.savefig(work_dir / "convergence_plot.png")
    return model


def evaluate(
    args: argparse.Namespace,
    config_path: Path,
    work_dir: Path,
    eval_dir: Path,
) -> None:
    if args.checkpoint:
        ckpt_path = Path(args.checkpoint)
    else:
        ckpt_path = work_dir / "policy.zip"
    if not ckpt_path.exists():
        ckpts = list_checkpoints(work_dir)
        if ckpts:
            print(f"load from checkpoint: {ckpts[-1]}")
            ckpt_path = work_dir / ckpts[-1]

    model = SAC.load(str(ckpt_path))
    visual_dir = eval_dir / "visual"
    history_dir = eval_dir / "history"
    visual_dir.mkdir(parents=True, exist_ok=True)
    history_dir.mkdir(parents=True, exist_ok=True)

    metrics = []
    for i in tqdm(range(args.eval_num), leave=False):
        env: RLTrainEvalEnvironment
        env = BaseEnvironment.from_yaml(config_path)
        env.set_thresholds(tuple(map(float, args.eval_thresholds.split(","))))
        if (loc_his := history_dir / f"{i}.pkl").exists():
            env.history = load_pickle(loc_his)
        else:
            for step in range(2000):
                state = env.get_patched_state()
                action, _ = model.predict(state, deterministic=True)
                torque = env.action_to_torque(action)
                with env.record_mode():
                    env.step(torque)
            save_pickle(env.history, loc_his)
        if not (loc_vis := visual_dir / f"visual_{i}.mp4").exists():
            env.visualize(loc_vis)
        metrics.append(env.compute_metrics())

    metrics = process_metrics(metrics)
    save_jsonl(
        metrics, eval_dir / f"metrics_{args.eval_thresholds}.json", "all"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train RL Model")
    parser.add_argument("--work-dir", type=str, default="")
    parser.add_argument("--eval-sub-dir", type=str, default="eval")
    parser.add_argument("--config", type=str, default="")
    parser.add_argument("--overwrite_configs", type=str, default="")
    parser.add_argument("--pretrained", type=str, default="")
    parser.add_argument("--checkpoint", type=str, default="")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--total-timesteps", type=int, default=10000000)
    parser.add_argument("--env-parallel-num", type=int, default=1)
    parser.add_argument("--eval", action="store_true")
    parser.add_argument("--eval-num", type=int, default=1)
    parser.add_argument("--eval-thresholds", type=str, default="0.03,0.3")
    args = parser.parse_args()
    set_seed(args.seed)

    work_dir = Path(args.work_dir)
    eval_dir = work_dir / args.eval_sub_dir
    work_dir_config = work_dir / "config.yaml"
    assert args.config or work_dir_config.exists()
    if not args.config or (not args.eval and work_dir_config.exists()):
        # Prefer work_dir config during training; prefer args.config during eval
        args.config = work_dir_config
    work_dir.mkdir(parents=True, exist_ok=True)
    eval_dir.mkdir(parents=True, exist_ok=True)
    config = load_yaml(args.config)
    config = overwrite_config(config, args.overwrite_configs)
    save_path = (
        work_dir / "config.yaml" if not args.eval else eval_dir / "config.yaml"
    )
    save_yaml(config, save_path)
    config_path = save_path

    if not args.eval:
        train(args, config_path, work_dir)

    evaluate(args, config_path, work_dir, eval_dir)
