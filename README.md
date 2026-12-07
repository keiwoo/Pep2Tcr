This repository contains relevant information of our research article [Leveraging contrastive learning for conditional and robust TCR sequence generation](https://doi.org/10.1021/acs.jcim.6c02823).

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
The pre-trained models are at [Hugging Face](https://huggingface.co/keiwoo) and will automatically download. If your machine is offline, please download them manually and replace `model_name` with download or path.
```
from transformers import EncoderDecoderModel, AutoTokenizer  
import torch

torch.cuda.manual_seed_all(42) # If you want different sequences every generation using sample, uncomment this line. 
device = torch.device('cuda:1')

model_name = 'keiwoo/Pep2Tcr-GRATCR'
# model_name = 'keiwoo/Pep2Tcr-TCRGen'
# model_name = 'keiwoo/Pep2Tcr-TCRT5'
model = EncoderDecoderModel.from_pretrained(
    model_name, 
    dtype=torch.float16,    # If your device does not support `BF16` precision mode
                            # (GPU based on NVIDIA's Ampere and its subsequent architectures), you should comment this line.
    ).to(device)
model.eval()
tokenizer = AutoTokenizer.from_pretrained(model_name, do_lower_case=False)

sample_kwargs = {
    'do_sample': True,
    'top_k': 9,
    'top_p': 0.93,
    'temperature': 0.9,
    'num_return_sequences': 16,
    'repetition_penalty': 1.1,
    'no_repeat_ngram_size': 3,
    'max_new_tokens': 24,
}
beam_kwargs = {
    'num_beams': 16,
    'num_return_sequences': 16,
    'repetition_penalty': 1.1,
    'no_repeat_ngram_size': 3,
    'max_new_tokens': 24,
}
inputs = "AAGIGILTV"
tokenized = tokenizer(" ".join(inputs), return_tensors="pt", ).to(device)
outputs = model.generate(**tokenized, **sample_kwargs) # If you want different sequences every generation, uncomment this line. 
# outputs = model.generate(**tokenized, **beam_kwargs) # If you want same sequences every generation (most possible sequence the model think), uncomment this line.

tcr = tokenizer.batch_decode(outputs, skip_special_tokens=True)
tcr = [i.replace(' ', '') for i in tcr]
print(tcr)
# ['CASSQEGLAGGTDTQYF', 'CASSQEGLAGGYNEQFF', 'CASSQDPGLAGGYNEQFF', ...]
```

### 3. Reproduce the model
Change the dataset and save path at [line 17](./train.py#L17) and [line 18](./train.py#L18). Simply run `CUDA_VISIBLE_DEVICES=1 python train.py` (edit CUDA_VISIBLE_DEVICES according to your machine and make sure it only has a **single** number to train on single GPU).

If you want to use different dataset, make sure it is saved in the same JSON line format as we provide. After that, you can replace `model_name` with model path to test and generate using code above.

> If your device does not support `BF16` precision mode (GPU based on NVIDIA's Ampere and its subsequent architectures), you should set `bf16=False` at [line 187](./train.py#L187) which will cost 4x time more than at most.

## Acknowledgment
We express our thanks to these researches.

>Zhou Z, Chen J, Lin S et al. GRATCR: epitope-specific T cell receptor sequence generation with data-efficient pre-trained models. IEEE J Biomed Health Inform 2025;29:2271–83.
>
>Zhang P, Prabhu S, Grama G et al. Self-contemplating in-context learning enhances T cell receptor generation for novel epitopes. Proceedings of the 20th Machine Learning in Computational Biology meeting 2025;311:251–69.
>
>Karthikeyan D, Bennett SN, Reynolds AG et al. Conditional generation of real antigen-specific T cell receptor sequences. Nat Mach Intell 2025;7:1494–509.
