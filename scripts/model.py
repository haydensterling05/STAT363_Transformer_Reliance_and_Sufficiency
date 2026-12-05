"""
Shared model code for this project.
Contents: data loading, the Transformer, make_model with parameter matching, evaluation and prediction with sublayer bypass, the training loop, the list of ablations, and checkpoints.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
import math 
import os 
import time
import copy
import json 
import itertools

# Models were trained on Apple M3 CPU, but this is here in case others have a gpu
device = 'cuda' if torch.cuda.is_available() else 'cpu'
torch.set_default_device(device)

DATA_DIR = "data"
EPOCHS = 60
BATCH_SIZE = 128

# Default hyperparameters for the full model: 2 layers (se the model_and_depth_sweep for justification)
FULL = dict(n_layer=2, n_embd=128, n_head=8, head_dim=16, mlp_hidden=512)
 
# ---- Functions to load the data ----

def load_task(name):
    """
    Loads one dataset's four splits (token ids, true lengths, labels, per-example metadata) and its vocabulary json
    """
    vocab = json.load(open(f"{DATA_DIR}/{name}_vocab.json"))
    data = {}
    for s in ("train", "val", "test", "test_ood"):
        z = np.load(f"{DATA_DIR}/{name}_{s}.npz")
        data[s] = dict(ids=torch.tensor(z["input_ids"]), lengths=torch.tensor(z["lengths"]), labels=torch.tensor(z["labels"]),
                       meta=pd.read_csv(f"{DATA_DIR}/{name}_{s}_meta.csv"))
    return data, vocab

def batches(split, batch_size, shuffle=False):
    """
    Yield (ids, lengths, labels)
    Each batch is trimmed to its longest sequence.
    Right-padding never matters since the attention used here is always causal and readout uses only the real tokens.
    """

    n = len(split["labels"])
    order = torch.randperm(n) if shuffle else torch.arange(n)

    # Yield the batches,
    for i in range(0, n, batch_size):
        idx = order[i:i + batch_size]
        lengths = split["lengths"][idx]
        yield split["ids"][idx, :lengths.max().item()], lengths, split["labels"][idx]

# ---- Model utilities -----

def rmsnorm(x):
    """
    RMSNorm, parameter-free (no learned scale shift).
    """
    # Same rmsnorm code from Homework 3
    ms = (x * x).mean(dim=-1, keepdim=True)
    return x * (ms + 1e-5) ** -0.5

def rope(x):
    """
    Rotary position embedding.
    x: (B, n_head, T, head_dim).
    Rotates each channel pair by (t * theta_i).
    """
    # Same RoPE code from Homework 3
    B, H, T, D = x.shape
    half = D // 2
    freqs = 10000.0 ** (-torch.arange(0, half) / half)     # theta_i, fast to slow
    angles = torch.arange(T)[:, None] * freqs[None, :]     # (T, half): t * theta_i
    cos, sin = angles.cos(), angles.sin()
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)

@torch.no_grad()
def evaluate(model, split, batch_size=500, skip_attn=(), skip_mlp=()):
    """
    Returns mean loss, accuracy, per-example correctness (for stratified evaluation) as a numpy array
    skip_attn / skip_mlp bypass those layers' branches for the post-training ablations.
    """
    model.eval()
    model.skip_attn, model.skip_mlp = set(skip_attn), set(skip_mlp)
    loss_sum, correct = 0.0, []

    try:
        for ids, lengths, labels in batches(split, batch_size):
            logits = model(ids, lengths)
            loss_sum += F.cross_entropy(logits, labels, reduction="sum").item()
            correct.append(logits.argmax(-1) == labels)

    finally:
        model.skip_attn, model.skip_mlp = set(), set()
        model.train()

    correct = torch.cat(correct)
    return loss_sum / len(correct), correct.float().mean().item(), correct.cpu().numpy()

@torch.no_grad()
def predict(model, split, batch_size=500, skip_attn=(), skip_mlp=()):
    """
    Returns the predicted class for every example in the split.
    skip_attn / skip_mlp bypass those layers' branches for the post-training ablations.
    Uses the same loop as evaluate.
    """
    model.eval()
    model.skip_attn, model.skip_mlp = set(skip_attn), set(skip_mlp)
    preds = []

    try:
        for ids, lengths, labels in batches(split, batch_size):
            preds.append(model(ids, lengths).argmax(-1))

    finally:
        model.skip_attn, model.skip_mlp = set(), set()
        model.train()

    return torch.cat(preds).cpu().numpy()

def train_model(model, data, epochs=EPOCHS, batch_size=BATCH_SIZE, lr=1e-3, weight_decay=0.1, warmup=200, log_every=10):
    """
    AdamW, linear warmup then linear decay to 10% of the peak, gradient clipping, but epoch-based.
    Loss is the cross-entropy of the classification output only (last token loss).
    Validation is recorded every epoch and printed every `log_every`.
    Returns the per-epoch history of losses.
    """

    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.99), eps=1e-8, weight_decay=weight_decay)
    n = len(data["train"]["labels"])
    total = epochs * math.ceil(n / batch_size) # total number of steps across all epochs
    step, history, t0 = 0, [], time.perf_counter() # steps counter, a list to store history, and timer

    for epoch in range(1, epochs + 1):
        # Train model and initalize loss
        model.train()
        loss_sum = 0.0

        # Calculating the loss across all batches examples 
        for ids, lengths, labels in batches(data["train"], batch_size, shuffle=True):
            loss = F.cross_entropy(model(ids, lengths), labels)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            # Learning rate decay, same as Homework 3's transformer class
            for g in opt.param_groups: 
                g['lr'] = lr * min(1.0, (step + 1) / warmup) * max(0.1, 1 - step / total)
            opt.step()
            step += 1
            loss_sum += loss.item() * len(labels) # calculating total cross entropy loss (not average)

        val_loss, val_acc, _ = evaluate(model, data["val"])
        history.append(dict(epoch=epoch, train_loss=loss_sum / n, val_loss=val_loss, val_acc=val_acc, seconds=time.perf_counter() - t0))
        if epoch == 1 or epoch % log_every == 0:
            print(f"epoch {epoch:3d}/{epochs} | train loss {loss_sum / n:.4f} | val loss {val_loss:.4f} | val acc {val_acc:.3f} | {time.perf_counter() - t0:.0f}s")

    return history

def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

# --- Transformer model ------

class Transformer(nn.Module):
    """
    Transformer, similar to the microgpt architecture (RMSNorm, no biases, ReLU MLP, causal attention), but uses RoPE.
    Initialization arguments & attributes:
      use_attn / use_mlp: whether every block has an attention / an MLP sublayer.
      readout: 'last' = classify from the last real token; 'mean' = average the final vectors of the real tokens.
      skip_attn/skip_mlp: sets of layer indices whose branch is bypassed (output not added; the residual stream passes through unchanged).
    """

    def __init__(self, vocab_size, n_classes, n_layer=2, n_embd=128, n_head=8, head_dim=16, mlp_hidden=512,
                 use_attn=True, use_mlp=True, readout='last'):
        super().__init__()
        self.n_layer, self.n_head, self.head_dim, self.readout = n_layer, n_head, head_dim, readout
        self.skip_attn, self.skip_mlp = set(), set()
        m = lambda nout, nin: nn.Parameter(torch.randn(nout, nin) * nin ** -0.5) # Initializing to N(0, ~1/fan_in);
        self.wte, self.head = m(vocab_size, n_embd), m(n_classes, n_embd)
        inner = n_head * head_dim

        # Defining which sublayers to use within an individual transformer block - helps to build the attention-only and MLP-only models.
        def block():
            p = {}
            if use_attn:
                p.update(wq=m(inner, n_embd), wk=m(inner, n_embd), wv=m(inner, n_embd), wo=m(n_embd, inner))
            if use_mlp:
                p.update(fc1=m(mlp_hidden, n_embd), fc2=m(n_embd, mlp_hidden))
            return nn.ParameterDict(p)
        self.layers = nn.ModuleList(block() for _ in range(n_layer))

    def forward(self, idx, lengths):
        B, T = idx.shape
        x = rmsnorm(self.wte[idx])
        mask = torch.tril(torch.ones(T, T, dtype=torch.bool))

        for li, L in enumerate(self.layers):
            # Only using the sublayers that are present in the current model
            if 'wq' in L and li not in self.skip_attn: # if model has attention layer and we aren't skipping attention
                h = rmsnorm(x)
                q = (h @ L['wq'].T).view(B, T, self.n_head, self.head_dim).transpose(1, 2) # (B, n_head, T, head_dim)
                k = (h @ L['wk'].T).view(B, T, self.n_head, self.head_dim).transpose(1, 2) # (B, n_head, T, head_dim)
                v = (h @ L['wv'].T).view(B, T, self.n_head, self.head_dim).transpose(1, 2) # (B, n_head, T, head_dim)
                q, k = rope(q), rope(k) # applying RoPE positional embedding before dot product
                att = F.softmax(((q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)).masked_fill(~mask, float('-inf')), dim=-1)
                x = x + (att @ v).transpose(1, 2).reshape(B, T, -1) @ L['wo'].T
            if 'fc1' in L and li not in self.skip_mlp: # if model has MLP and we aren't skipping MLP 
                x = x + F.relu(rmsnorm(x) @ L['fc1'].T) @ L['fc2'].T

        # Last token readout or mean pooling readout before the head output layer
        if self.readout == 'last': # last-token readout for the models that include attention
            pooled = x[torch.arange(B), lengths - 1] # no average is used
        else: # mean pooling readout method to get the MLP-only model to learn from all tokens, not just last one
            keep = (torch.arange(T)[None, :] < lengths[:, None]).unsqueeze(-1)
            pooled = (x * keep).sum(1) / lengths[:, None] # averaging the tokens before 

        return pooled @ self.head.T  # (B, n_classes)

def make_model(arch, vocab_size, n_classes, ref_layers=None, **overrides):
    """
    arch = architecture type: 'full', 'attn_only', 'mlp_only', or 'mlp_only_mean'.
    The single-sublayer models widen what remains so that every model has the full model's parameter count
    attention-only keeps the number of heads and widens each head, MLP-only widens the hidden layer.
    ref_layers = the number of layers of the full model whose parameter count a single-sublayer model should match (default: its own n_layer).
    If n_layer > ref_layers the blocks get thinner so the total parameter count stays fixed (d_model, embeddings and head are unchanged),
    For example, ref_layers=2, n_layer=4: attention head_dim 24, MLP hidden 384 to keep parameter count fixed.
    """
    c = {**FULL, **overrides}
    L, d, H, Dh, hid = c["n_layer"], c["n_embd"], c["n_head"], c["head_dim"], c["mlp_hidden"]
    kw = dict(use_attn=True, use_mlp=True, readout="last")

    if arch == "full":
        assert ref_layers in (None, L), "ref_layers only applies to single-sublayer models"

    # For experiment 2 when we train partial models 
    elif arch in ("attn_only", "mlp_only", "mlp_only_mean"):
        total = (ref_layers or L) * (4 * d * H * Dh + 2 * d * hid) # weights in the reference full model's blocks: attention (q,k,v,o) + MLP (fc1,fc2)
        assert total % L == 0, f"{L} layers cannot split a budget of {total} evenly"
        budget = total // L # weights per block of the model being built

        # for attention only models 
        if arch == "attn_only": 
            assert budget % (4 * d * H) == 0, "budget does not give an integer head_dim"
            Dh, kw["use_mlp"] = budget // (4 * d * H), False
            assert Dh % 2 == 0, "RoPE needs an even head_dim"

        # for MLP-only models 
        else: 
            assert budget % (2 * d) == 0, "budget does not give an integer MLP width"
            hid, kw["use_attn"] = budget // (2 * d), False
            # Differentiate between mean-pooling and last-token for the readout
            kw["readout"] = "mean" if arch == "mlp_only_mean" else "last" 

    else:
        raise ValueError(arch)

    return Transformer(vocab_size, n_classes, L, d, H, Dh, hid, **kw)

# ---- Post-training ablations for experiment 1 -----

def all_ablations(n_layer, mixed=True):
    """
    Every non-empty set of sublayers to bypass, as dicts (name, skip_attn, skip_mlp), ordered by how many sublayers are removed.
    Names use 1-indexed layers: '-A1' = attention of layer 1, '-M2' = MLP of layer 2, '-A1-M2' = both.
    There are 2 * n_layer sublayers, so 2^(2*n_layer)- 1 ablations (15 for 2 layers), but "mixed=False" allows to skip ones of form -A-M. 
    The last one removes every sublayer.
    """
    sublayers = [(kind, i) for i in range(n_layer) for kind in ("A", "M")]
    out = []

    for r in range(1, len(sublayers) + 1):
        for combo in itertools.combinations(sublayers, r):

            # Skip the mixed-sublayer-type ablations (don't ablate M1 and A1 at the same time, only want to ablate one sublayer-type at a time)
            if not mixed and len({k for k, i in combo}) > 1:
                continue 
            out.append(dict(name="".join(f"-{k}{i + 1}" for k, i in combo),
                            skip_attn=tuple(i for k, i in combo if k == "A"),
                            skip_mlp=tuple(i for k, i in combo if k == "M")))
            
    return out

# ---- Training runs and checkpoints ----

def train_run(task, data, vocab, arch, n_layer=FULL["n_layer"], seed=0, epochs=EPOCHS, ref_layers=None, lr=1e-3,
              out_dir="checkpoints", reuse=True, **make_kw):
    """
    Trains one model, or loads it if a checkpoint with the same name already exists and reuse=True.
    Saves {out_dir}/{name}.pt (weights) and {out_dir}/{name}_history.csv (per-epoch losses and accuracy), where name = task_arch_L{n_layer} (e.g. sv_full_L2). To keep two runs that differ in something not in the name (for example, learning rate), use a different out_dir.
    Returns (model, row, history); `row` is one line of the results table (train / val / test / test_ood accuracy of the final model).
    """
    name = f"{task}_{arch}_L{n_layer}"
    ckpt, hist_csv = f"{out_dir}/{name}.pt", f"{out_dir}/{name}_history.csv"
    torch.manual_seed(seed)
    model = make_model(arch, len(vocab["vocab"]), len(vocab["answers"]), ref_layers=ref_layers, n_layer=n_layer, **make_kw)

    # Reloading a previous model's checkpoint in case training halts in the middle 
    if reuse and os.path.exists(ckpt) and os.path.exists(hist_csv):
        model.load_state_dict(torch.load(ckpt, map_location=device))
        history = pd.read_csv(hist_csv).to_dict("records")
        print(f"loaded existing checkpoint {ckpt}")

    # Training the model 
    else:
        print(f"\n=== {name} | {count_params(model):,} parameters ===")
        history = train_model(model, data, epochs=epochs, lr=lr)
        os.makedirs(out_dir, exist_ok=True)
        torch.save(model.state_dict(), ckpt)
        pd.DataFrame(history).to_csv(hist_csv, index=False)

    train_eval = {k: data["train"][k][:5000] for k in ("ids", "lengths", "labels")}
    row = dict(task=task, arch=arch, n_layer=n_layer, seed=seed, lr=lr, params=count_params(model), epochs=len(history),
               train_acc=evaluate(model, train_eval)[1], **{f"{s}_acc": evaluate(model, data[s])[1] for s in ("val", "test", "test_ood")},
               minutes=history[-1]["seconds"] / 60)
    
    return model, row, history


