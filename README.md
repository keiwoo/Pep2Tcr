This repository contains relevant information of our research article *'Leveraging contrastive learning for conditional and robust TCR sequence generation'*.

## Reproduce quickly

### 1. Setup running environment
Though the main Python packages we use are
```
python=3.14.5
transformers=5.10.2
torch=2.12.0
numpy=2.4.6
pandas=3.0.3
cuda=13.0
```
There is no feature or function needing specific version of package, you can run in your existing Python environment conveniently. 

### 2. Run the generation
```
from transformers import EncoderDecoderModel, AutoTokenizer  
import torch

torch.cuda.manual_seed_all(42)
device = torch.device('cuda:1')

model_name = 'model/VDJdb'
model = T5ForConditionalGeneration.from_pretrained(
    model_name, 
    dtype=torch.float16,    # If your device does not support `BF16` precision mode
                            # (GPU based on NVIDIA's Ampere and its subsequent architectures), you should comment this line.
    local_files_only=True
    ).to(device)
model.eval()
tokenizer = AutoTokenizer.from_pretrained("keiwoo/RoBERTpep", do_lower_case=False)

sample_kwargs = {
    'do_sample': True,
    'top_k': 9,
    'top_p': 0.93,
    'temperature': 0.9,
    'num_return_sequences': 16,
}
beam_kwargs = {
    'num_beams': 16,
    'num_return_sequences': 16,
}
inputs = "AAGIGILTV"
tokenized = tokenizer(" ".join(inputs), return_tensors="pt", ).to(device)
# outputs = model.generate(**tokenized, **sample_kwargs) # If you want different sequences every generation, uncomment this line. 
outputs = model.generate(**tokenized, **beam_kwargs) # If you want same sequences every generation (most possible sequence the model think), uncomment this line.

tcr = tokenizer.batch_decode(outputs, skip_special_tokens=True)
tcr = [i.replace(' ', '') for i in tcr]
print(tcr)
# ['CAISESNFGNEKLTF', 'CAISESGLGQPQHF', 'CAISESGGGADGLTF', ...]
```

### 3. Reproduce the model
