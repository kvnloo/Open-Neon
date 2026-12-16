"""Simple forward pass, multimodal (image + audio), training loss, and MTP drafting example for Open-Neon."""

import torch
from open_neon import NeonConfig, OpenNeon


def main() -> None:
    torch.manual_seed(42)

    # 1. Build a compact Open-Neon model (use NeonConfig() for full 26B-A4B scale)
    config = NeonConfig.small()
    config.mtp_use_clustered_head = True  # Enable Gemma 4 efficient clustered top-k MTP decoding
    config.use_multimodal = True          # Optional encoder-free vision + audio projections
    model = OpenNeon(config)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"Open-Neon initialized | parameters: {total_params:,}")

    # 2. Text-only forward pass with targets (LM loss + MoE aux loss + MTP loss)
    batch_size, seq_len = 2, 32
    input_ids = torch.randint(0, config.vocab_size, (batch_size, seq_len))
    targets = torch.randint(0, config.vocab_size, (batch_size, seq_len))

    out = model(input_ids, targets=targets)
    print(f"[Text] Logits shape:      {tuple(out.logits.shape)}")
    print(f"[Text] MTP logits shape:  {tuple(out.mtp_logits.shape)}")
    print(
        f"[Text] Losses -> total: {out.loss.item():.4f} | "
        f"lm: {out.lm_loss.item():.4f} | "
        f"moe_aux: {out.aux_loss.item():.4f} | "
        f"mtp: {out.mtp_loss.item():.4f}"
    )

    # 3. Optional encoder-free multimodal pass: raw RGB image patches + raw 16kHz audio waveform
    images = torch.randn(batch_size, 3, 64, 64)   # 64x64 / 16x16 patch_size -> 16 image tokens
    audio = torch.randn(batch_size, 3200)          # 200ms @ 16kHz / 40ms frames -> 5 audio tokens

    mm_out = model(input_ids, targets=targets, images=images, audio=audio)
    print(f"[MM]   Logits shape:      {tuple(mm_out.logits.shape)} (16 img + 5 aud + 32 txt = 53)")
    print(f"[MM]   Total loss:        {mm_out.loss.item():.4f}")

    # 4. Verify backward pass through both multimodal projections and transformer backbone
    mm_out.loss.backward()
    print("Backward pass:            OK")

    # 5. Speculative decoding draft with Gemma 4 MTP head (zero MTP prefill, any draft length)
    model.eval()
    first_token, draft_tokens = model.speculative_draft(
        input_ids, draft_len=5, images=images, audio=audio
    )
    print(f"Main next token:          {first_token.squeeze(-1).tolist()}")
    print(f"MTP drafted (k=5):        {draft_tokens.tolist()}")


if __name__ == "__main__":
    main()
