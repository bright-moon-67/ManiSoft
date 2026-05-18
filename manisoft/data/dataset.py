import re
from pathlib import Path
from typing import TypedDict

import einops
import numpy as np
import torch
import tqdm
from PIL import Image

from manisoft.utils import load_pickle


class Data(TypedDict):
    instruction: str
    action: torch.Tensor
    gripper: torch.Tensor
    images: torch.Tensor


class ManiSoftDataset(torch.utils.data.Dataset):

    def __init__(
        self,
        data_path: Path,
        image_size: tuple[int, int] = (96, 96),
        horizon: int = 1,
        pad_before: int = 0,
        pad_after: int = 0,
        is_torque: bool = False,
    ):
        if horizon < 1:
            raise ValueError("horizon must be at least 1")

        (
            self.image_path_list,
            self.instruction_list,
            self.actions,
            self.grippers,
            self.episode_ends,
        ) = self._load_dataset(data_path, is_torque)

        self.frame_indices = np.arange(
            len(self.image_path_list), dtype=np.int64
        )
        self.indices = self._create_indices(
            episode_ends=self.episode_ends,
            sequence_length=horizon,
            pad_before=pad_before,
            pad_after=pad_after,
        )
        self.horizon = horizon
        self.pad_before = pad_before
        self.pad_after = pad_after
        self.image_size = image_size

    @staticmethod
    def _create_indices(
        episode_ends: np.ndarray,
        sequence_length: int,
        pad_before: int,
        pad_after: int,
    ) -> np.ndarray:
        pad_before = min(max(pad_before, 0), sequence_length - 1)
        pad_after = min(max(pad_after, 0), sequence_length - 1)

        indices = []
        for episode_idx, end_idx in enumerate(episode_ends):
            start_idx = 0 if episode_idx == 0 else int(
                episode_ends[episode_idx - 1]
            )
            episode_length = int(end_idx - start_idx)

            min_start = -pad_before
            max_start = episode_length - sequence_length + pad_after
            for idx in range(min_start, max_start + 1):
                buffer_start_idx = max(idx, 0) + start_idx
                buffer_end_idx = min(
                    idx + sequence_length, episode_length
                ) + start_idx
                start_offset = buffer_start_idx - (idx + start_idx)
                end_offset = (
                    idx + sequence_length + start_idx
                ) - buffer_end_idx
                sample_start_idx = start_offset
                sample_end_idx = sequence_length - end_offset
                indices.append((
                    buffer_start_idx,
                    buffer_end_idx,
                    sample_start_idx,
                    sample_end_idx,
                ))
        if not indices:
            return np.zeros((0, 4), dtype=np.int64)
        return np.asarray(indices, dtype=np.int64)

    @staticmethod
    def _pad_sequence(
        array: np.ndarray,
        buffer_start_idx: int,
        buffer_end_idx: int,
        sample_start_idx: int,
        sample_end_idx: int,
        sequence_length: int,
    ) -> np.ndarray:
        sample = array[buffer_start_idx:buffer_end_idx]
        if sample_start_idx == 0 and sample_end_idx == sequence_length:
            return sample

        data = np.zeros((sequence_length, ) + array.shape[1:],
                        dtype=array.dtype)
        if sample_start_idx > 0:
            data[:sample_start_idx] = sample[0]
        if sample_end_idx < sequence_length:
            data[sample_end_idx:] = sample[-1]
        data[sample_start_idx:sample_end_idx] = sample
        return data

    def _load_dataset(self, path: Path, is_torque: bool):
        print("Processing dataset ... ")
        image_path_list = []
        instruction_list = []
        episode_ends = []
        action_list = []
        gripper_sequence_list = []
        categories = sorted(i.name for i in path.iterdir() if i.is_dir())
        print(f"Found categories: {categories}")
        root = path
        for category in categories:
            print(f"Processing category: {category}")
            category_path = root / category
            for trajectory_path in tqdm.tqdm(sorted(category_path.iterdir())):
                if (not trajectory_path.is_dir()
                    ) or not list(trajectory_path.iterdir()):
                    continue
                trajectory_file = trajectory_path / "trajectory.pkl"
                instruction_file = trajectory_path / "instructions.txt"
                if not trajectory_file.exists() or not instruction_file.exists(
                ):
                    continue
                state_actions = load_pickle(trajectory_file)
                if is_torque:
                    episode_actions = np.array(state_actions["torques"])
                else:
                    episode_actions = np.array(
                        state_actions["softrobot_actions"]
                    )
                episode_actions = episode_actions.reshape(
                    episode_actions.shape[0], -1
                )
                visual_path = trajectory_path / "visual/third"
                episode_image_list = sorted(
                    visual_path.glob("*.png"),
                    key=lambda x:
                    int(re.search(r"step_(\d+)\.png", str(x)).group(1)),
                )
                gripper_sequence = np.array(state_actions["gripper_actions"])
                episode_length = min(
                    len(episode_actions),
                    len(episode_image_list),
                    len(gripper_sequence),
                )
                if episode_length == 0:
                    continue

                instruction = str(instruction_file)

                episode_instruction_list = [instruction] * episode_length
                image_path_list.extend(episode_image_list[:episode_length])
                instruction_list.extend(episode_instruction_list)
                action_list.append(episode_actions[:episode_length])
                episode_ends.append(len(image_path_list))
                gripper_sequence_list.append(gripper_sequence[:episode_length])
        if not action_list:
            raise ValueError(f"No valid trajectories found under {root}")
        return (
            image_path_list,
            instruction_list,
            np.concatenate(action_list),
            np.concatenate(gripper_sequence_list),
            np.asarray(episode_ends, dtype=np.int64),
        )

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int) -> Data:
        (
            buffer_start_idx,
            buffer_end_idx,
            sample_start_idx,
            sample_end_idx,
        ) = self.indices[idx]
        action_sample = self._pad_sequence(
            self.actions,
            buffer_start_idx,
            buffer_end_idx,
            sample_start_idx,
            sample_end_idx,
            self.horizon,
        )
        gripper_sample = self._pad_sequence(
            self.grippers,
            buffer_start_idx,
            buffer_end_idx,
            sample_start_idx,
            sample_end_idx,
            self.horizon,
        )
        index_sample = self._pad_sequence(
            self.frame_indices,
            buffer_start_idx,
            buffer_end_idx,
            sample_start_idx,
            sample_end_idx,
            self.horizon,
        )

        anno_path = self.instruction_list[int(index_sample[0])]
        with open(anno_path, "r", encoding="utf-8") as f:
            instructions = [line.strip() for line in f if line.strip()]
        if not instructions:
            raise ValueError(f"No valid instruction found in {anno_path}")
        instruction = instructions[torch.randint(0, len(instructions),
                                                 ()).item()]

        action = torch.as_tensor(action_sample)
        images = torch.stack([
            torch.as_tensor(
                np.array(
                    Image.open(str(self.image_path_list[int(i)])
                               ).convert("RGB").resize(self.image_size)
                )
            ) for i in index_sample
        ])
        images = einops.rearrange(images, "b h w c -> b c h w")
        gripper = torch.as_tensor(gripper_sample)
        return Data(
            images=images,
            instruction=instruction,
            action=action,
            gripper=gripper,
        )


if __name__ == "__main__":
    dataset = ManiSoftDataset(
        data_path=Path("work_dirs/Datasets/ManiSoft/clean/STK/eval"),
        image_size=(128, 128),
        horizon=8,
    )
    print(dataset[0])
