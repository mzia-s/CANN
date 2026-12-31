#!/usr/bin/env python3
"""
Persistent facet features of k-mer occurrence positions.

A genome is a string over A, C, G, T. For a fixed k, every k-mer x has
sorted start positions p_1 < ... < p_m (overlapping occurrences count).
The Vietoris-Rips complex at scale r joins two positions when
|p_a - p_b| <= r. On a line a face is a set of positions whose spread
(max - min) is at most r, and a facet is a face that no further
position can join.

Dimension-0 facets at scale r are the positions whose nearest other
copy is more than r away. Their number F0(r) is therefore the number
of copies with nearest-neighbour gap > r; at r = 0 it equals the
occurrence count m, and a k-mer with a single copy gives 1 at every r.

A facet of size s (dimension s - 1) at scale r is a maximal window of
s consecutive positions with spread <= r. On a line every face is such
a window, so the facets by size are found with one pass.

These closed forms give exactly the facet numbers of the persistent
Stanley-Reisner construction (psrt.PH with edges allowed and a large
enough maximum edge length) and are about 100 times faster.

Feature layout (one row per k-mer in lexicographic order, 11 columns):

    0  F0(0)               occurrence count m
    1  F0(4^(k-1))
    2  F0(4^k)
    3  F0(4^(k+1))
    4  F0(0.5 * gap)       gap = mean distance between consecutive copies
    5  F0(1.0 * gap)
    6  F0(2.0 * gap)
    7  F1(4^k)             facets of size 2 at scale 4^k
    8  F2+(4^k)            facets of size 3 or more at scale 4^k
    9  F1(4^(k+1))
    10 F2+(4^(k+1))

CANN uses columns 0 and 2 (filtration values 0 and 4^k).
VARIANTS maps each experiment to its columns.
"""

import numpy as np

ALPHABET = "ACGT"
BASE_CODE = {"A": 0, "C": 1, "G": 2, "T": 3}

DENSITY_FACTORS = (0.5, 1.0, 2.0)

NUMBER_OF_COLUMNS = 11

VARIANTS = {
    "main": [0, 2],            # the paper's two filtration values
    "scale4": [0, 1, 2, 3],    # two further fixed scales
    "density": [0, 4, 5, 6],   # scales relative to the mean gap
    "hidim": [0, 2, 7, 8],     # facet sizes at 4^k
}


def column_names(k):
    return [
        "F0(0)",
        f"F0(4^{k - 1})",
        f"F0(4^{k})",
        f"F0(4^{k + 1})",
        "F0(0.5*gap)",
        "F0(1.0*gap)",
        "F0(2.0*gap)",
        f"F1(4^{k})",
        f"F2+(4^{k})",
        f"F1(4^{k + 1})",
        f"F2+(4^{k + 1})",
    ]


def fixed_scales(k):
    """The four fixed filtration values for k-mers of length k."""
    return [0.0, 4.0 ** (k - 1), 4.0 ** k, 4.0 ** (k + 1)]


# ----------------------------------------------------------------------
# Sequence encoding and k-mer positions
# ----------------------------------------------------------------------

def encode_sequence(dna):
    """
    Map a cleaned sequence (A, C, G, T only) to an int8 array of codes.
    Any other character raises, because the worker is expected to have
    removed it already.
    """
    table = np.full(256, -1, dtype=np.int8)
    for base, code in BASE_CODE.items():
        table[ord(base)] = code
    codes = table[np.frombuffer(dna.encode("ascii"), dtype=np.uint8)]
    if codes.size and codes.min() < 0:
        bad = sorted(set(dna) - set(ALPHABET))
        raise ValueError(f"Sequence contains non-ACGT characters: {bad}")
    return codes


def kmer_positions(codes, k):
    """
    Return (kmer_code, start) pairs for every k-mer occurrence, sorted
    by k-mer code and then by start position.

    kmer_code is the lexicographic index of the k-mer (A=0 ... T=3,
    most significant letter first), so it matches the ordering used by
    generate_all_kmers(ALPHABET, k).
    """
    n = codes.size - k + 1
    if n <= 0:
        empty = np.zeros(0, dtype=np.int64)
        return empty, empty
    kmer_code = np.zeros(n, dtype=np.int64)
    for j in range(k):
        kmer_code = kmer_code * 4 + codes[j:j + n]
    order = np.argsort(kmer_code, kind="stable")   # stable: positions stay ascending
    return kmer_code[order], order.astype(np.int64)


# ----------------------------------------------------------------------
# Facet numbers for one k-mer
# ----------------------------------------------------------------------

def nearest_neighbour_gaps(positions):
    """Distance from each copy to its nearest other copy (inf if alone)."""
    p = np.asarray(positions, dtype=np.int64)
    if p.size == 1:
        return np.array([np.inf])
    gaps = np.diff(p).astype(float)
    return np.minimum(np.r_[np.inf, gaps], np.r_[gaps, np.inf])


def facet0_numbers(positions, scales):
    """
    Number of dimension-0 facets at each scale r: copies whose nearest
    other copy is more than r away.
    """
    nn = nearest_neighbour_gaps(positions)
    return np.array([int((nn > r).sum()) for r in scales], dtype=np.int64)


def facet_sizes(positions, r):
    """
    Sizes of all facets (maximal windows) of the Vietoris-Rips complex
    at scale r for sorted positions on a line.

    For each left end i, j(i) is the last position within r of p_i, and
    the window i..j(i) is a facet exactly when it cannot be extended to
    the left, that is when i == 0 or p_{j(i)} - p_{i-1} > r.
    """
    p = np.asarray(positions, dtype=np.int64)
    m = p.size
    if m == 0:
        return np.zeros(0, dtype=np.int64)
    j = np.searchsorted(p, p + r, side="right") - 1
    maximal = np.ones(m, dtype=bool)
    if m > 1:
        maximal[1:] = (p[j[1:]] - p[:-1]) > r
    return (j - np.arange(m) + 1)[maximal]


def mean_gap(positions):
    """Mean distance between consecutive copies (None if fewer than two)."""
    p = np.asarray(positions, dtype=np.int64)
    if p.size < 2:
        return None
    return (p[-1] - p[0]) / (p.size - 1)


def facet_row(positions, k):
    """The 11 feature values for one k-mer with the given sorted positions."""
    p = np.asarray(positions, dtype=np.int64)
    row = np.zeros(NUMBER_OF_COLUMNS, dtype=float)
    if p.size == 0:
        return row
    nn = nearest_neighbour_gaps(p)
    for col, r in enumerate(fixed_scales(k)):
        row[col] = (nn > r).sum()
    gap = mean_gap(p)
    if gap is None:
        row[4:7] = 1.0                      # a single copy is always isolated
    else:
        for col, factor in zip((4, 5, 6), DENSITY_FACTORS):
            row[col] = (nn > factor * gap).sum()
    for col, r in ((7, 4.0 ** k), (9, 4.0 ** (k + 1))):
        sizes = facet_sizes(p, r)
        row[col] = (sizes == 2).sum()
        row[col + 1] = (sizes >= 3).sum()
    return row


# ----------------------------------------------------------------------
# Whole genome
# ----------------------------------------------------------------------

def facet_features(dna, k, codes=None):
    """
    (4^k, 11) array of facet features for one genome. Rows follow the
    lexicographic k-mer order; a k-mer that does not occur is a row of
    zeros.
    """
    if codes is None:
        codes = encode_sequence(dna)
    kmer_code, starts = kmer_positions(codes, k)
    number_of_kmers = 4 ** k
    counts = np.bincount(kmer_code, minlength=number_of_kmers)
    bounds = np.concatenate([[0], np.cumsum(counts)])
    features = np.zeros((number_of_kmers, NUMBER_OF_COLUMNS), dtype=float)
    for x in np.nonzero(counts)[0]:
        features[x] = facet_row(starts[bounds[x]:bounds[x + 1]], k)
    return features


def facet_features_all(dna, ks=(3, 4, 5)):
    """Dictionary k -> (4^k, 11) array, encoding the sequence once."""
    codes = encode_sequence(dna)
    return {k: facet_features(dna, k, codes=codes) for k in ks}


def select_variant(features, variant):
    """Columns of one variant, shape (4^k, len(VARIANTS[variant]))."""
    return features[:, VARIANTS[variant]]
