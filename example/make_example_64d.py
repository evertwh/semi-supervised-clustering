#!/usr/bin/env python3
"""
Write a model specification (JSON) for a 64-d latent space with two labels.

Labelled cases   : per class, 3 tight clusters (80 % of the class) plus one
                   dispersed component centred on the origin (20 %).
Unlabelled cases : a broad N(0, I)-like component (55 %) plus one component on top of every
                   labelled cluster, slightly wider (45 % in total), so unlabelled points
                   fall inside and around the labelled clusters.

All covariances are scalar (sigma^2 * I), which keeps the file small.

    python make_example_64d.py [output.json]
"""
import json
import sys

import numpy as np

SEED = 7
LATENT_DIM = 64
CENTRE_SD = 0.9            # spread of the cluster centres, per dimension
CLUSTER_SIGMA = (1.0, 1.35, 1.40, 1, 0.4, 0.9)
OVERLAP_WIDENING = 3.25     # unlabelled component on a labelled cluster: sigma times this
DISPERSED_SIGMA = 2.0       # dispersed labelled points / broad unlabelled component
DISPERSED_SHARE = 0.20      # share of each class that is dispersed
BROAD_SHARE = 0.55          # share of the unlabelled data in the broad component
CLASSES = {                 # name: (class proportion, relative sizes of its 3 clusters)
    "A": (0.6, (0.50, 0.35, 0.25, 0.2, 0.9)),
    "B": (0.4, (0.45, 0.50, 0.25, 0.6)),
    "C": (0.1, (0.05, 1.50, 1.25, 0.6)),
}


def component(name, weight, mean, sigma):
    return {"name": name, "weight": round(float(weight), 4),
            "mean": np.round(mean, 3).tolist(),
            "covariance": {"type": "scalar", "variance": round(float(sigma) ** 2, 4)}}


def build(seed=SEED):
    rng = np.random.default_rng(seed)
    zero = np.zeros(LATENT_DIM)
    classes, overlaps = [], []

    for name, (proportion, sizes) in CLASSES.items():
        comps = []
        for k, (size, sigma) in enumerate(zip(sizes, CLUSTER_SIGMA)):
            centre = rng.normal(0.0, CENTRE_SD, LATENT_DIM)
            share = (1 - DISPERSED_SHARE) * size
            comps.append(component(f"{name}{k}", share, centre, sigma))
            overlaps.append((f"on_{name}{k}", share * proportion, centre, sigma * OVERLAP_WIDENING))
        comps.append(component(f"{name}_dispersed", DISPERSED_SHARE, zero, DISPERSED_SIGMA))
        classes.append({"name": name, "proportion": proportion, "components": comps})

    total_overlap = sum(w for _, w, _, _ in overlaps)
    unlabelled = [component("broad", BROAD_SHARE, zero, DISPERSED_SIGMA)]
    unlabelled += [component(n, (1 - BROAD_SHARE) * w / total_overlap, c, sg) for n, w, c, sg in overlaps]

    return {"latent_dim": LATENT_DIM, "unlabelled": {"components": unlabelled}, "classes": classes}


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "example_64d.json"
    with open(out, "w") as f:
        json.dump(build(), f, indent=1)
    print(f"Wrote {out}")
