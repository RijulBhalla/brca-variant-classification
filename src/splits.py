"""Step 3: grouped splits. Random splits leak information between correlated variants."""

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

def logo_splits(df):
    """Leave-one-gene-out: yields (held_out_gene, train_idx, test_idx) as positional indices."""
    genes = df["gene"].to_numpy()
    for g in sorted(set(genes)):
        yield g, np.where(genes != g)[0], np.where(genes == g)[0]

def region_groups(df, bin_size=50):
    """Group = gene + protein-position bin, so neighboring residues stay together."""
    return (df["gene"] + ":" + (df["pos"].astype(int) // bin_size).astype(str)).to_numpy()

def region_block_splits(df, n_splits=5, bin_size=50, seed=0):
    """Within-gene generalization to unseen protein regions. Yields (fold, train_idx, test_idx)."""
    groups = region_groups(df, bin_size)
    sgfk = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for k, (tr, te) in enumerate(sgfk.split(df, df["label"], groups)):
        yield f"fold{k}", tr, te

def holdout_groups(train_idx, groups, frac=0.2, seed=0):
    """Carve a validation set out of the training data BY GROUP (for calibration / tuning).
    Returns (fit_idx, val_idx)."""
    rng = np.random.default_rng(seed)
    g = groups[train_idx]
    ug = np.unique(g)
    val_groups = set(rng.choice(ug, size=max(1, int(len(ug) * frac)), replace=False))
    mask = np.array([x in val_groups for x in g])
    return train_idx[~mask], train_idx[mask]