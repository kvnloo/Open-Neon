import torch
from open_neon import NeonConfig, OpenNeon

torch.manual_seed(42)

config = NeonConfig.small()
config.mtp_use_clustered_head = True
config.use_multimodal = True
model = OpenNeon(config).eval()

batch_size, seq_len = 2, 32
input_ids = torch.randint(0, config.vocab_size, (batch_size, seq_len))
images = torch.randn(batch_size, 3, 64, 64)
audio = torch.randn(batch_size, 3200)

first_token, draft_tokens = model.speculative_draft(
    input_ids, draft_len=5, images=images, audio=audio
)
print(f"Main next token:   {first_token.squeeze(-1).tolist()}")
print(f"MTP drafted (k=5): {draft_tokens.tolist()}")
