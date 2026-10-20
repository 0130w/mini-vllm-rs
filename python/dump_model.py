import inspect
from pathlib import Path

import torch
from transformers import AutoConfig, Qwen3_5ForConditionalGeneration


def main():
    model_dir_path = Path("../models/qwen-3.5-0.8B/")
    config = AutoConfig.from_pretrained(model_dir_path, local_files_only=True)
    with torch.device("meta"):
        # see config.json
        model = Qwen3_5ForConditionalGeneration(config)

    model_structure_path = Path("../models/qwen-3.5-0.8B/model_structure.txt")

    if model_structure_path.exists() == False:
        model_structure_path.write_text(str(model), encoding="utf-8")

    print(inspect.getsource(type(model).forward))


if __name__ == "__main__":
    main()
