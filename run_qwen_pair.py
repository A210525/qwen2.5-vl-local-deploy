import os, torch
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor, BitsAndBytesConfig
from qwen_vl_utils import process_vision_info

MODEL = os.path.expanduser("~/models/Qwen2.5-VL-3B-Instruct")
A = os.path.expanduser("~/qwen-vl-demo/assets/before.jpg")
B = os.path.expanduser("~/qwen-vl-demo/assets/after.jpg")

bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                         bnb_4bit_compute_dtype=torch.bfloat16)
model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    MODEL, quantization_config=bnb, device_map="auto")
processor = AutoProcessor.from_pretrained(MODEL, max_pixels=1024 * 1024)

messages = [{"role": "user", "content": [
    {"type": "image", "image": f"file://{A}"},
    {"type": "image", "image": f"file://{B}"},
    {"type": "text", "text": "第一张图的桌面上有哪些物体？第二张图的桌面上有哪些物体？分别列出来，每行一个。"},
]}]

text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
images, videos = process_vision_info(messages)
inputs = processor(text=[text], images=images, videos=videos, return_tensors="pt").to("cuda")

out = model.generate(**inputs, max_new_tokens=96)
out = out[:, inputs.input_ids.shape[1]:]
print(processor.batch_decode(out, skip_special_tokens=True)[0])
print(f"峰值显存 {torch.cuda.max_memory_allocated()/1024**3:.2f} GB")
