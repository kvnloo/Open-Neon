import torch
from open_neon import NeonConfig, OpenNeon

torch.manual_seed(42)

config = NeonConfig.small()
config.use_multimodal = True
model = OpenNeon(config)

batch_size, seq_len = 2, 32
input_ids = torch.randint(0, config.vocab_size, (batch_size, seq_len))
targets = torch.randint(0, config.vocab_size, (batch_size, seq_len))
images = torch.randn(batch_size, 3, 64, 64)  # 64x64 / 16 patch -> 16 image tokens
audio = torch.randn(batch_size, 3200)  # 200ms @ 16kHz / 40ms frames -> 5 audio tokens

out = model(input_ids, targets=targets, images=images, audio=audio)
print(f"Logits shape: {tuple(out.logits.shape)} (16 img + 5 aud + 32 txt = 53)")
print(f"Total loss:   {out.loss.item():.4f}")
