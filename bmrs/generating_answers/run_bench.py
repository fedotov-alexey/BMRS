import argparse

import os
from pathlib import Path

from .benchmark import BenchmarkConfig, BenchmarkResult, BMRS
from ..definitions import CONFIG_DIR


MODEL_PATHS = {
    "qwen": "Qwen/Qwen3-VL-32B-Instruct",
    "qwen_t": "Qwen/Qwen3-VL-30B-A3B-Thinking",
    "internvl": "OpenGVLab/InternVL3_5-38B-HF",
    "llava-1.5": "llava-hf/llava-1.5-7b-hf",
    "llava-1.6": "llava-hf/llava-v1.6-34b-hf",
    "llava-next": "llava-hf/llava-v1.6-vicuna-7b-hf",
    "llava": "llava-hf/llava-1.5-13b-hf"
}

SYS_PROMPT = """You are a vision understanding module designed to provide short, clear and accurate answers. Your goal is to solve Bongard problem, consinting of a collage with six images on the left side and six on the right side. All left images share a common concept that none of the right images have, and all right images share a different common concept that none of the left images have. Your task is to identify both concepts. Answer is exactly two plain sentences: the first sentence describes the concept of the left side, the second sentence describes the concept of the right side. Do not use markdown, bullet points, or any formatting. Keep each sentence short and clear."""


def save_png(tensor, mean, std, folder="dump"):
    import torch
    from PIL import Image

    x = tensor.detach().float().cpu()
    if x.ndim == 3:        
        x = x.unsqueeze(0)
    elif x.ndim == 5:      
        x = x.flatten(0, 1)
    elif x.ndim != 4:
        raise ValueError(f"Unexpected tensor shape: {tuple(x.shape)}")

    mean = torch.as_tensor(mean, dtype=x.dtype).reshape(1, -1, 1, 1)
    std = torch.as_tensor(std, dtype=x.dtype).reshape(1, -1, 1, 1)

    x = x * std + mean
    pixels = (
        x.clamp(0, 1)
        .permute(0, 2, 3, 1)
        .mul(255)
        .round()
        .byte()
        .numpy()
    )

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for i, tile in enumerate(pixels):
        Image.fromarray(tile).save(folder / f"tile_{i:02d}.png")

def pad_to_square(image, fill_color=(122, 116, 104)):
    from PIL import ImageOps

    width, height = image.size
    max_side = max(width, height)
    pad_left = (max_side - width) // 2
    pad_top = (max_side - height) // 2
    pad_right = max_side - width - pad_left
    pad_bottom = max_side - height - pad_top
    return ImageOps.expand(image, border=(pad_left, pad_top, pad_right, pad_bottom), fill=fill_color)

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=MODEL_PATHS.keys(), default="qwen")
    parser.add_argument("--config", default=CONFIG_DIR / "bongard-rwr.json")
    parser.add_argument("--checkpoint-dir", default="./checkpoints")
    parser.add_argument("--output", default=None)
    return parser.parse_args()


def load_model_and_processor(model_name):
    import torch
    from accelerate import Accelerator
    from transformers import AutoModelForImageTextToText, AutoProcessor

    path = MODEL_PATHS[model_name]

    processor = AutoProcessor.from_pretrained(path, trust_remote_code=True)

    # Динамически читаем маппинг из Slurm (cuda:0 сохранит RAM хоста, auto распределит 34B модель)
    target_device = os.environ.get("HF_DEVICE_MAP", "cuda:0")
    print(f"--- Инициализация девайс-маппинга: {target_device} ---")


    device = Accelerator().device
    model = AutoModelForImageTextToText.from_pretrained(
        path,
        dtype=torch.bfloat16,
        trust_remote_code=True,
        device_map = "auto",
        attn_implementation="sdpa" 
    ).eval()

    return model, processor


def make_ask_model(model, processor, model_name):
    import torch
    from PIL import Image

    def ask_model(prompt, image):
        if not image.exists():
            return "no image there :("

        image = Image.open(image).convert("RGB")

        if "llava" in model_name.lower():
            image = pad_to_square(image) 
            processor.image_processor.do_center_crop = False

        # Формируем валидную структуру Chat Template
        messages = [
            {
                "role": "system",
                "content": [{"type": "text", "text": SYS_PROMPT}]
            },
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": prompt},
                ],
            },
        ]

        inputs = processor.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        ).to(model.device)

        eos_id = processor.tokenizer.eos_token_id
        input_len = len(inputs.input_ids[0])

        with torch.inference_mode():
            generated_ids = model.generate(
                **inputs,
                max_new_tokens=2048, # 2048 токенов гарантированно хватит на 2 предложения
                do_sample=False,
                use_cache=True
            )

        decoded_output = processor.decode(generated_ids[0, inputs["input_ids"].shape[1] :], skip_special_tokens=True)
        return decoded_output
    return ask_model

def reload_model():
    pass

if __name__ == "__main__":
    args = parse_args()
    model, processor = load_model_and_processor(args.model)
    ask_model = make_ask_model(model, processor, args.model)

    output_path = args.output
    if output_path is None:
        output_path = f"results_{args.model}.json"

    setup = BenchmarkConfig.load(args.config)
    benchmark = BMRS(setup)

    results = benchmark.run(ask_model, reload_model, checkpoint_dir=args.checkpoint_dir)
    results.save_as_json(output_path)
    
    results_from_json = BenchmarkResult.load_from_json_file(output_path)
    results_from_json.print_stats()
