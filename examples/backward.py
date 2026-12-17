import torch
from open_neon import NeonConfig, OpenNeon

torch.manual_seed(42)

config = NeonConfig.small()
config.use_multimodal = True
model = OpenNeon(config)

batch_size, seq_len = 2, 32
input_ids = torch.randint(0, config.vocab_size, (batch_size, seq_len))
targets = torch.randint(0, config.vocab_size, (batch_size, seq_len))
images = torch.randn(batch_size, 3, 64, 64)
audio = torch.randn(batch_size, 3200)

out = model(input_ids, targets=targets, images=images, audio=audio)
out.loss.backward()

grad_params = sum(p.grad is not None for p in model.parameters())
print(f"Total loss:    {out.loss.item():.4f}")
print(f"Backward pass: OK ({grad_params} parameter tensors received gradients)")
