import torch
from open_neon import NeonConfig, OpenNeon

torch.manual_seed(42)

config = NeonConfig.small()
model = OpenNeon(config)

total_params = sum(p.numel() for p in model.parameters())
print(f"Open-Neon initialized | parameters: {total_params:,}")

batch_size, seq_len = 2, 32
input_ids = torch.randint(0, config.vocab_size, (batch_size, seq_len))
targets = torch.randint(0, config.vocab_size, (batch_size, seq_len))

out = model(input_ids, targets=targets)
print(f"Logits shape:     {tuple(out.logits.shape)}")
print(f"MTP logits shape: {tuple(out.mtp_logits.shape)}")
print(
    f"Losses -> total: {out.loss.item():.4f} | "
    f"lm: {out.lm_loss.item():.4f} | "
    f"moe_aux: {out.aux_loss.item():.4f} | "
    f"mtp: {out.mtp_loss.item():.4f}"
)
