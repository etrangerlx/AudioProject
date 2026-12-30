#!/usr/bin/env python3
"""Export whisper-tiny (HF transformers) into encoder/decoder ONNX for MNN.

Encoder: mel [1,80,3000] -> cross_k, cross_v [n_layer,1,n_heads,1500,head_dim]
Decoder (static shapes for MNN): tokens [1,1], self_k/self_v [n_layer,1,n_heads,448,head_dim],
         cross_k/cross_v [n_layer,1,n_heads,1500,head_dim],
         attn_mask [1,1,1,449], pos_emb [1,1,d_model]
         -> logits [1,1,vocab], self_k_new/self_v_new [n_layer,1,n_heads,449,head_dim]
Also writes whisper_mel_filters.bin (float32 [80,201]), whisper_pos_emb.bin
(float32 [448,384]) and whisper_vocab.txt (id-ordered token strings) for C++.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import WhisperForConditionalGeneration, WhisperProcessor

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SRC = Path("/media/leixian/Ventoy/models/whisper-tiny")
DEFAULT_OUT = ROOT / "models"


class WhisperEncoderExport(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, mel):
        enc = self.model.model.encoder(input_features=mel).last_hidden_state  # [1,1500,384]
        ks, vs = [], []
        for layer in self.model.model.decoder.layers:
            k = layer.encoder_attn.k_proj(enc).view(1, 1500, 6, 64).transpose(1, 2)
            v = layer.encoder_attn.v_proj(enc).view(1, 1500, 6, 64).transpose(1, 2)
            ks.append(k)
            vs.append(v)
        return torch.stack(ks, dim=0), torch.stack(vs, dim=0)


class WhisperDecoderExport(nn.Module):
    """Explicit KV-cache decoder; no DynamicCache / If / dynamic arange ops."""

    def __init__(self, model):
        super().__init__()
        self.model = model
        self.dec = model.model.decoder
        self.n_heads = self.dec.config.decoder_attention_heads
        self.head_dim = self.dec.config.d_model // self.n_heads
        self.n_layers = len(self.dec.layers)

    def forward(self, tokens, self_k, self_v, cross_k, cross_v, attn_mask, pos_emb):
        # self_k/self_v: [L,1,H,S,D]; cross_k/cross_v: [L,1,H,1500,D]
        # attn_mask: [1,1,1,S+1]; pos_emb: [1,1,d_model]
        hidden = self.dec.embed_tokens(tokens.to(torch.int32)) + pos_emb
        scaling = self.dec.layers[0].self_attn.scaling
        new_ks, new_vs = [], []
        for i, layer in enumerate(self.dec.layers):
            # ---- self attention ----
            residual = hidden
            h = layer.self_attn_layer_norm(hidden)
            q = (layer.self_attn.q_proj(h) * scaling).view(1, 1, self.n_heads, self.head_dim).transpose(1, 2)
            k = layer.self_attn.k_proj(h).view(1, 1, self.n_heads, self.head_dim).transpose(1, 2)
            v = layer.self_attn.v_proj(h).view(1, 1, self.n_heads, self.head_dim).transpose(1, 2)
            k_all = torch.cat([self_k[i], k], dim=2)  # [1,H,S+1,D]
            v_all = torch.cat([self_v[i], v], dim=2)
            new_ks.append(k_all)
            new_vs.append(v_all)
            attn = torch.matmul(q, k_all.transpose(-1, -2)) + attn_mask
            attn = F.softmax(attn, dim=-1)
            out = torch.matmul(attn, v_all).transpose(1, 2).reshape(1, 1, -1)
            hidden = residual + layer.self_attn.out_proj(out)

            # ---- cross attention ----
            residual = hidden
            h = layer.encoder_attn_layer_norm(hidden)
            q = (layer.encoder_attn.q_proj(h) * scaling).view(1, 1, self.n_heads, self.head_dim).transpose(1, 2)
            ck, cv = cross_k[i], cross_v[i]  # [1,H,1500,D]
            attn = F.softmax(torch.matmul(q, ck.transpose(-1, -2)), dim=-1)
            out = torch.matmul(attn, cv).transpose(1, 2).reshape(1, 1, -1)
            hidden = residual + layer.encoder_attn.out_proj(out)

            # ---- ffn ----
            residual = hidden
            h = layer.final_layer_norm(hidden)
            h = layer.activation_fn(layer.fc1(h))
            hidden = residual + layer.fc2(h)

        hidden = self.dec.layer_norm(hidden)
        logits = self.model.proj_out(hidden)
        return logits, torch.stack(new_ks, dim=0), torch.stack(new_vs, dim=0)


def export():
    p = argparse.ArgumentParser()
    p.add_argument("--src", default=str(DEFAULT_SRC))
    p.add_argument("--out", default=str(DEFAULT_OUT))
    args = p.parse_args()
    src, out = Path(args.src), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    model = WhisperForConditionalGeneration.from_pretrained(src, local_files_only=True).eval()
    processor = WhisperProcessor.from_pretrained(src, local_files_only=True)

    enc = WhisperEncoderExport(model)
    dec = WhisperDecoderExport(model)
    dummy_mel = torch.zeros(1, 80, 3000)
    ck, cv = enc(dummy_mel)
    kCache = 448
    dummy_sk = torch.zeros(dec.n_layers, 1, dec.n_heads, kCache, dec.head_dim)
    dummy_sv = torch.zeros(dec.n_layers, 1, dec.n_heads, kCache, dec.head_dim)
    dummy_mask = torch.zeros(1, 1, 1, kCache + 1)
    dummy_pos = torch.zeros(1, 1, model.config.d_model)
    dummy_tok = torch.tensor([[50258]], dtype=torch.long)
    logits, nk, nv = dec(dummy_tok, dummy_sk, dummy_sv, ck, cv, dummy_mask, dummy_pos)
    print("encoder cross_k/v:", ck.shape, cv.shape)
    print("decoder logits/self_k:", logits.shape, nk.shape, nv.shape)

    torch.onnx.export(
        enc, (dummy_mel,), str(out / "whisper_encoder.onnx"),
        input_names=["mel"], output_names=["cross_k", "cross_v"],
        opset_version=17, do_constant_folding=True, external_data=False,
    )
    torch.onnx.export(
        dec, (dummy_tok, dummy_sk, dummy_sv, ck, cv, dummy_mask, dummy_pos),
        str(out / "whisper_decoder.onnx"),
        input_names=["tokens", "self_k", "self_v", "cross_k", "cross_v", "attn_mask", "pos_emb"],
        output_names=["logits", "self_k_new", "self_v_new"],
        opset_version=17, do_constant_folding=True, external_data=False,
    )

    # runtime assets
    mel_filters = np.asarray(processor.feature_extractor.mel_filters, dtype=np.float32).T  # [80,201]
    mel_filters.tofile(out / "whisper_mel_filters.bin")
    dec.dec.embed_positions.weight.detach().numpy().astype(np.float32).tofile(out / "whisper_pos_emb.bin")
    vocab = json.loads((src / "vocab.json").read_text(encoding="utf-8"))
    added = json.loads((src / "added_tokens.json").read_text(encoding="utf-8"))
    n_vocab = model.config.vocab_size
    id2token = [""] * n_vocab
    for tok, tid in vocab.items():
        id2token[tid] = tok
    for tok, tid in added.items():
        if tid < n_vocab:
            id2token[tid] = tok
    (out / "whisper_vocab.txt").write_text("\n".join(id2token) + "\n", encoding="utf-8")
    print("assets: mel_filters", mel_filters.shape, "pos_emb",
          tuple(dec.dec.embed_positions.weight.shape), "vocab", len(id2token))
    for name in ("whisper_encoder.onnx", "whisper_decoder.onnx"):
        print(name, (out / name).stat().st_size)


if __name__ == "__main__":
    export()
