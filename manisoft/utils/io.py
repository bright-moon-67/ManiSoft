import json
import pickle
from pathlib import Path
from typing import Literal

import yaml


def load_yaml(file_path: Path):
    with open(file_path, "r") as f:
        data = yaml.safe_load(f)
    return data


class DeepestLevelFlowDumper(yaml.Dumper):
    """
    A YAML Dumper that applies flow_style=True ONLY to the deepest level sequences.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # A stack to keep track of the current nesting depth of sequences.
        # Each time we enter a sequence, we push a marker, and pop it when we exit.
        self._sequence_depth = 0
        # A set to keep track of the maximum depth encountered.
        self._max_depth = 0

    def represent_sequence(self, tag, sequence, flow_style=None):
        # 1. Increment the depth counter when entering a sequence.
        self._sequence_depth += 1

        # 2. If this is the first pass, we need to discover the maximum depth.
        # We do this by forcing a recursive representation of all children.
        # This will populate self._max_depth correctly.
        if self._max_depth == 0:
            # We temporarily disable our custom representer to avoid infinite recursion.
            # Save the original method.
            original_represent_sequence = self.represent_sequence
            # Replace it with the default one for the discovery phase.
            self.represent_sequence = super(
                DeepestLevelFlowDumper, self
            ).represent_sequence

            # Trigger the discovery by representing all items in the sequence.
            for item in sequence:
                self.represent_data(item)

            # Restore our custom method.
            self.represent_sequence = original_represent_sequence

        # 3. Determine if the current sequence is at the maximum depth.
        # If yes, use flow_style=True; otherwise, use the default (block style).
        is_deepest_level = self._sequence_depth == self._max_depth
        node = super().represent_sequence(
            tag, sequence, flow_style=is_deepest_level
        )

        # 4. Decrement the depth counter when exiting the sequence.
        self._sequence_depth -= 1

        # Update the max_depth if necessary (this will be accurate after the first pass).
        if self._sequence_depth > self._max_depth:
            self._max_depth = self._sequence_depth

        return node


def save_yaml(data, file_path: str):
    """
    Save data to a YAML file, with only the deepest level lists in compact (flow) style.
    """
    with open(file_path, "w") as f:
        yaml.dump(
            data,
            f,
            Dumper=DeepestLevelFlowDumper,
            sort_keys=False,
            allow_unicode=True,
        )


def save_json(data, file_path: str, **kwargs):
    with open(file_path, "w") as f:
        json.dump(data, f, **kwargs)


def save_jsonl(data, file_path: str, mode: Literal["one", "all"], **kwargs):
    if mode == "one":
        with open(file_path, "a") as f:
            json.dump(data, f)
            f.write("\n")
    if mode == "all":
        f = open(file_path, "w")
        for d in data:
            json.dump(d, f)
            f.write("\n")
        f.close()


def load_json(file_path: str):
    with open(file_path, "r") as f:
        data = json.load(f)
    return data


def load_jsonl(file_path: str):
    with open(file_path, "r") as f:
        return [json.loads(line) for line in f]


def load_pickle(file_path: Path):
    with open(str(file_path), "rb") as f:
        data = pickle.load(f)
    return data


def save_pickle(data, file_path: Path):
    with open(str(file_path), "wb") as f:
        pickle.dump(data, f)
