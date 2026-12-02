import os, time, torch
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor, BitsAndBytesConfig
from qwen_vl_utils import process_vision_info

MODEL = os.path.expanduser("~/models/Qwen2.5-VL-3B-Instruct")
IMG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "test.jpg")

bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                         bnb_4bit_compute_dtype=torch.bfloat16)

model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    MODEL, quantization_config=bnb, device_map="auto")
processor = AutoProcessor.from_pretrained(MODEL, max_pixels=512 * 512)

messages = [{"role": "user", "content": [
    {"type": "image", "image": f"file://{IMG}"},
    {"type": "text", "text": "用中文描述这张图里有什么。"},
]}]

text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
images, videos = process_vision_info(messages)
inputs = processor(text=[text], images=images, videos=videos, return_tensors="pt").to("cuda")

torch.cuda.reset_peak_memory_stats()
t0 = time.time()
out = model.generate(**inputs, max_new_tokens=128)
dt = time.time() - t0

out = out[:, inputs.input_ids.shape[1]:]
print("输出：", processor.batch_decode(out, skip_special_tokens=True)[0])
print(f"耗时 {dt:.2f}s  峰值显存 {torch.cuda.max_memory_allocated()/1024**3:.2f} GB")
print("设备能力", torch.cuda.get_device_capability())
