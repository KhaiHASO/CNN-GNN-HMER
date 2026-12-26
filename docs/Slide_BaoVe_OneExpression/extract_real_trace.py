# -*- coding: utf-8 -*-
"""
Trich xuat 100% du lieu chay THAT tu checkpoint M4_CoordAware_GAT_1L4H_Bias
tren dung mau tap train MfrDB0643 ('y = x ^ { 2 }', 79 x 149)
+ Tong hop so lieu that M1-M5 tu 2014.txt / 2016.txt / 2019.txt & best_model.ckpt
"""
import json
import os
import sys
import numpy as np
import torch
import torch.nn.functional as F

SRC_ROOT = "/Users/macbookprom1max/Desktop/BaoVe_ThacSi_CNN_GNN_HMER/02_MaNguon_MoHinh"
sys.path.insert(0, SRC_ROOT)

from tamer.datamodule import vocab
from tamer.model.tamer import TAMER
from tamer.utils.utils import ce_loss, to_bi_tgt_out, to_struct_output

BASE_DIR = "/Users/macbookprom1max/Desktop/BaoVe_ThacSi_CNN_GNN_HMER/Slide_BaoVe_OneExpression"
ASSETS = os.path.join(BASE_DIR, "assets")
DICT_PATH = "/Users/macbookprom1max/Projects/CNN-GNN-HMER/chuyende_tamer_temp/1-cnn-gnn/data/crohme/dictionary.txt"
CKPT_ROOT = "/Users/macbookprom1max/Desktop/BaoVe_ThacSi_CNN_GNN_HMER/03_Checkpoints_Va_KetQua_M1_M5"


def levenshtein(a, b):
    n, m = len(a), len(b)
    dp = list(range(m + 1))
    for i in range(1, n + 1):
        prev, dp[0] = dp[0], i
        for j in range(1, m + 1):
            cur = dp[j]
            cost = 0 if a[i - 1] == b[j - 1] else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = cur
    return dp[m]


def collect_m1_m5_stats():
    folders = [
        ("M1", "M1_Baseline", "Baseline (không GAT)"),
        ("M2", "M2_Naive_GAT_PE_Before", "GAT 2L8H, PE trước"),
        ("M3", "M3_Corrected_GAT_PE_After", "GAT 2L8H, PE sau"),
        ("M4", "M4_CoordAware_GAT_1L4H_Bias", "GAT 1L4H + Rel.Bias"),
        ("M5", "M5_CoordAware_GAT_2L8H_Bias", "GAT 2L8H + Rel.Bias"),
    ]
    rows = []
    for code, fname, desc in folders:
        mdir = os.path.join(CKPT_ROOT, fname)
        ck = torch.load(os.path.join(mdir, "best_model.ckpt"), map_location="cpu", weights_only=False)
        sd = ck["state_dict"]
        total_p = int(sum(v.numel() for v in sd.values()))
        gat_p = int(sum(v.numel() for k, v in sd.items() if ".gat." in k))
        best_ep = int(ck.get("epoch", -1))

        years = {}
        for y in ["2014", "2016", "2019"]:
            txt = open(os.path.join(mdir, f"{y}.txt")).read()
            d = {}
            for line in txt.splitlines():
                if ":" in line:
                    k, v = line.split(":", 1)
                    try:
                        d[k.strip()] = float(v.strip())
                    except ValueError:
                        pass
            # Compute MED from pred_*.json if available
            pjson = os.path.join(mdir, f"pred_{y}.json")
            med = None
            if os.path.exists(pjson):
                pd = json.load(open(pjson))
                eds = []
                for rec in pd.values():
                    if isinstance(rec, dict) and "pred" in rec and "gt" in rec:
                        p_toks = rec["pred"].split() if isinstance(rec["pred"], str) else rec["pred"]
                        g_toks = rec["gt"].split() if isinstance(rec["gt"], str) else rec["gt"]
                        eds.append(levenshtein(p_toks, g_toks))
                if eds:
                    med = float(np.mean(eds))
            d["med"] = med
            years[y] = d
        rows.append({
            "code": code,
            "folder": fname,
            "desc": desc,
            "total_params": total_p,
            "gat_params": gat_p,
            "best_epoch": best_ep,
            "years": years,
        })
    return rows


def main():
    vocab.init(DICT_PATH)
    m4_ckpt = os.path.join(CKPT_ROOT, "M4_CoordAware_GAT_1L4H_Bias", "best_model.ckpt")
    ck = torch.load(m4_ckpt, map_location="cpu", weights_only=False)
    sd = {k.replace("tamer_model.", ""): v for k, v in ck["state_dict"].items() if k.startswith("tamer_model.")}

    model = TAMER(
        d_model=256, growth_rate=24, num_layers=16,
        nhead=8, num_decoder_layers=3, dim_feedforward=1024,
        dropout=0.3, dc=32, cross_coverage=True, self_coverage=True,
        vocab_size=113, use_gat=True, gat_num_layers=1, gat_num_heads=4,
        gat_hidden_dim=None, gat_dropout=0.2, gat_use_relative_bias=True,
    )
    model.load_state_dict(sd, strict=True)
    model.eval()

    arr = np.load(os.path.join(ASSETS, "_cand_MfrDB0643.npy"))  # (79, 149) uint8
    img_t = torch.from_numpy(arr.astype(np.float32) / 255.0).unsqueeze(0).unsqueeze(0)
    mask_t = torch.zeros((1, arr.shape[0], arr.shape[1]), dtype=torch.bool)

    tokens = ["y", "=", "x", "^", "{", "2", "}"]
    ids = vocab.words2indices(tokens)
    tgt, out = to_bi_tgt_out([ids], torch.device("cpu"))
    struct_out, _ = to_struct_output([ids], torch.device("cpu"))

    # Capture real decoder cross-attention per layer
    cross_attns = []
    def hook_mha(mod, inp, output):
        # output is (attn_output, attn_weights) where attn_weights is [(b*nhead), t, l]
        cross_attns.append(output[1].detach().cpu().numpy())

    hooks = []
    for layer in model.decoder.model.layers:
        hooks.append(layer.multihead_attn.register_forward_hook(hook_mha))

    with torch.no_grad():
        # Step-by-step encoder trace
        feat_cnn, fmask = model.encoder.model(img_t, mask_t)       # [1, 684, 5, 10]
        feat_proj = model.encoder.feature_proj(feat_cnn)           # [1, 256, 5, 10]
        feat_hw = feat_proj.permute(0, 2, 3, 1).contiguous()       # [1, 5, 10, 256]
        b, h, w, d = feat_hw.shape
        feat_flat = feat_hw.view(b, h * w, d)                      # [1, 50, 256]
        adj = model.encoder._build_grid_adjacency(fmask)           # [1, 50, 50]

        # Exact manual GATLayer forward to capture real attention matrix [4, 50, 50]
        gl = model.encoder.gat.layers[0]
        Wh = gl.W(feat_flat).view(b, h * w, gl.num_heads, gl.head_dim)
        Wh1 = Wh.transpose(1, 2)  # [1, 4, 50, 64]
        e = gl._compute_attention_scores(Wh1, Wh1)
        yy = torch.arange(h).view(h, 1).expand(h, w).flatten()
        xx = torch.arange(w).view(1, w).expand(h, w).flatten()
        dy = torch.clamp(yy.unsqueeze(0) - yy.unsqueeze(1), -1, 1)
        dx = torch.clamp(xx.unsqueeze(0) - xx.unsqueeze(1), -1, 1)
        rel_idx = (dy + 1) * 3 + (dx + 1)
        bias = gl.rel_bias[:, rel_idx]
        e = e + bias.unsqueeze(0)
        e = gl.leaky_relu(e)
        e = e.masked_fill(adj.unsqueeze(1) == 0, float("-inf"))
        gat_attn = F.softmax(e, dim=-1)[0].numpy()                 # [4, 50, 50]
        rel_bias = gl.rel_bias.detach().numpy()                    # [4, 9]

        # Verify GAT output matches module call
        out_gat = model.encoder.gat(feat_flat, adj, h, w)
        feat_after_gat = model.encoder.norm((feat_flat + out_gat).view(b, h, w, d))
        feat_pe = model.encoder.pos_enc_2d(feat_after_gat, fmask)
        feat_final = model.encoder.norm(feat_pe)

        # Full TAMER forward (triggers hooks on decoder cross-attention)
        out_hat, sim = model(img_t, mask_t, tgt)
        loss_tok = ce_loss(out_hat, out).item()
        loss_struct = ce_loss(sim, struct_out, ignore_idx=-1).item()
        probs_l2r = torch.softmax(out_hat[0], dim=-1).numpy()      # [8, 113]
        sim_l2r = sim[0].numpy()                                   # [8, 8]

    for hk in hooks:
        hk.remove()

    # cross_attns has 3 entries (layers 0, 1, 2); each has shape [2*8, 8, 50] (L2R is first 8 heads)
    print("Captured cross_attns layers:", len(cross_attns), [a.shape for a in cross_attns])
    # Average over 8 L2R heads of layer 2 (final decoder layer) -> [8 steps, 50]
    dec_attn_l2_l2r = cross_attns[2][:8].mean(axis=0).reshape(8, h, w)  # [8, 5, 10]
    dec_attn_l1_l2r = cross_attns[1][:8].mean(axis=0).reshape(8, h, w)  # [8, 5, 10]

    # Node (2, 7) index = 2*10 + 7 = 27
    node_x = 2 * w + 7
    node_2 = 1 * w + 8
    print("GAT attn at node x(2,7) -> node 2(1,8) per head:", np.round(gat_attn[:, node_x, node_2], 4))
    print("GAT attn at node x(2,7) -> mean over 4 heads:")
    mean_gat_x = gat_attn[:, node_x, :].mean(axis=0).reshape(h, w)
    print(np.round(mean_gat_x[1:4, 6:9], 3))

    feat_cnn_norm = np.linalg.norm(feat_proj[0].numpy(), axis=0)   # [5, 10]
    h_x_256 = feat_hw[0, 2, 7].numpy()                             # [256]

    print(f"Real loss_tok={loss_tok:.5f}, loss_struct={loss_struct:.5f}, total={loss_tok+loss_struct:.5f}")
    print("struct_out L2R:", struct_out[0].tolist())
    print("struct_out R2L:", struct_out[1].tolist())

    # Save NPZ
    npz_path = os.path.join(ASSETS, "real_trace_MfrDB0643.npz")
    np.savez(
        npz_path,
        img_raw=arr,
        feat_cnn_norm=feat_cnn_norm,
        h_x_256=h_x_256,
        rel_bias=rel_bias,
        gat_attn=gat_attn,
        dec_attn_l2_l2r=dec_attn_l2_l2r,
        dec_attn_l1_l2r=dec_attn_l1_l2r,
        probs_l2r=probs_l2r,
        sim_l2r=sim_l2r,
        adj=adj[0].numpy(),
    )

    # Build step summary
    steps = []
    for s_idx, (in_id, gt_id) in enumerate(zip(tgt[0].tolist(), out[0].tolist())):
        top_id = int(np.argmax(probs_l2r[s_idx]))
        steps.append({
            "step": s_idx,
            "in_tok": vocab.idx2word[in_id],
            "in_id": in_id,
            "gt_tok": vocab.idx2word[gt_id],
            "gt_id": gt_id,
            "p_gt": float(probs_l2r[s_idx, gt_id]),
            "pred_tok": vocab.idx2word[top_id],
            "p_pred": float(probs_l2r[s_idx, top_id]),
            "struct_parent": int(struct_out[0, s_idx].item()),
        })

    m_stats = collect_m1_m5_stats()
    for ms in m_stats:
        e14 = ms["years"]["2014"].get("ExpRate", 0) * 100
        e16 = ms["years"]["2016"].get("ExpRate", 0) * 100
        e19 = ms["years"]["2019"].get("ExpRate", 0) * 100
        m14 = ms["years"]["2014"].get("med")
        m16 = ms["years"]["2016"].get("med")
        m19 = ms["years"]["2019"].get("med")
        print(f"  {ms['code']}: params={ms['total_params']/1e6:.2f}M (GAT {ms['gat_params']/1e3:.1f}K) ep={ms['best_epoch']} | 14={e14:.2f}% 16={e16:.2f}% 19={e19:.2f}% avg={(e14+e16+e19)/3:.2f}% | MED={m14},{m16},{m19}")

    json_path = os.path.join(ASSETS, "real_trace_MfrDB0643.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump({
            "sample_id": "MfrDB0643",
            "caption": "y = x ^ { 2 }",
            "img_shape": [int(arr.shape[0]), int(arr.shape[1])],
            "feat_cnn_shape": list(feat_cnn.shape),
            "feat_proj_shape": list(feat_proj.shape),
            "feat_final_shape": list(feat_final.shape),
            "vocab_size": len(vocab),
            "l2r_tgt": tgt[0].tolist(),
            "l2r_out": out[0].tolist(),
            "r2l_tgt": tgt[1].tolist(),
            "r2l_out": out[1].tolist(),
            "l2r_struct_out": struct_out[0].tolist(),
            "r2l_struct_out": struct_out[1].tolist(),
            "loss_tok": loss_tok,
            "loss_struct": loss_struct,
            "steps": steps,
            "m1_m5": m_stats,
        }, f, ensure_ascii=False, indent=2)

    print("Saved:", npz_path, "and", json_path)


if __name__ == "__main__":
    main()
