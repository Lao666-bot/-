import sys
sys.stdout.reconfigure(encoding='utf-8')
from transformers import AutoTokenizer
p = 'C:/Users/k/Desktop/模型优化训练/llm_qwen0.8微调/smart_home_lora/merged_model'
tok = AutoTokenizer.from_pretrained(p, trust_remote_code=True)
msgs = [
    {'role': 'system', 'content': 'test'},
    {'role': 'user', 'content': 'hello'},
]
t = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
tail = t[-80:]
for i, c in enumerate(tail):
    code = ord(c)
    if code > 127:
        print(f'  pos={i} U+{code:04X}')
print()
print('Tail repr:', repr(tail))
