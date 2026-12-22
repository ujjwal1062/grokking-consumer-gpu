import numpy as np
import torch

P = 97              # modulus
EQ_TOKEN = 97       # equals token
VOCAB_SIZE = 98     # 0..96 plus "="


def build_dataset(train_frac=0.3, seed=0):
    """Build (a+b) mod 97 dataset. Returns ((x_tr, y_tr), (x_va, y_va))."""
    pairs = [(a, b) for a in range(P) for b in range(P)]
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(pairs))

    n_train = int(len(pairs) * train_frac)  # floor
    train_pairs = [pairs[i] for i in idx[:n_train]]
    val_pairs   = [pairs[i] for i in idx[n_train:]]

    def to_tensors(plist):
        x = torch.tensor([[a, b, EQ_TOKEN] for a, b in plist], dtype=torch.long)
        y = torch.tensor([(a + b) % P        for a, b in plist], dtype=torch.long)
        return x, y

    return to_tensors(train_pairs), to_tensors(val_pairs)


def check(train_frac, seed=0):
    (x_tr, y_tr), (x_va, y_va) = build_dataset(train_frac, seed)

    # disjoint
    tr = set((int(a), int(b)) for a, b, _ in x_tr.tolist())
    va = set((int(a), int(b)) for a, b, _ in x_va.tolist())
    assert tr.isdisjoint(va), "pair appears in both splits"

    # labels in range and correct
    for x, y in zip(x_tr, y_tr):
        a, b = int(x[0]), int(x[1])
        assert int(y) == (a + b) % P
    assert y_tr.min() >= 0 and y_tr.max() <= 96
    assert y_va.min() >= 0 and y_va.max() <= 96

    # vocab range
    for x in (x_tr, x_va):
        assert x.min() >= 0 and x.max() <= EQ_TOKEN

    # determinism: same seed → same split
    (x_tr2, _), _ = build_dataset(train_frac, seed)
    assert torch.equal(x_tr, x_tr2), "same seed gave different split"

    # seed matters
    (x_tr3, _), _ = build_dataset(train_frac, seed + 1)
    assert not torch.equal(x_tr, x_tr3), "seed has no effect"

    print(f"  checks passed (frac={train_frac}, seed={seed})")


if __name__ == "__main__":
    total = P * P
    for frac in (0.3, 0.5):
        (x_tr, y_tr), (x_va, y_va) = build_dataset(frac, seed=0)
        print(f"frac={frac}: train={len(x_tr)}  val={len(x_va)}  total={len(x_tr)+len(x_va)} "
              f"(of {total})")
        check(frac, seed=0)