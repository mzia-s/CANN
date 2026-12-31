#!/usr/bin/env python3
"""
cann_features.py -- feature generation for CANN.

The main output tree has exactly the files and shapes that the model scripts read (5CV.py through data.py, the Test 1-3 scripts,
train_NCBI2024models.py, cann_k_ablation.py). The facet numbers come
from facets.py, which gives the facet counts of the persistent
Stanley-Reisner construction in closed form (checked against psrt.PH by test_facets.py).

Trees under --out_root, one per collection name (for example
NCBI2024_features):

  full/<collection>/genomes/<accession>.npz
      facets_k3 (64, 11), facets_k4 (256, 11), facets_k5 (1024, 11)  int32
      counts_k3 ... counts_k7 (4^k,)                                int64
      length, seconds_facets, seconds_counts, accession, code_version
  full/<collection>/accessions.txt, logs/, and the launcher's reports
  main/<collection>/output_psrt/all_features/k{3,4,5}/<accession>_facet0.npy  (4^k, 2) float64
  main/<collection>/output_kmer/kmer_counts/{6,7}/<accession>.npy             (4^k,)  float64
  scale4|density|hidim/<collection>/output_psrt/all_features/k{k}/...       (4^k, 4) float64
  scale4|density|hidim/<collection>/output_kmer  -> main/<collection>/output_kmer
  frequency/<collection>/output_kmer/kmer_counts/{3,4,5}/<accession>.npy     (4^k,)  float64
  frequency/<collection>/output_kmer/kmer_counts/{6,7} -> main/.../kmer_counts/{6,7}

The facet columns of the npz follow facets.column_names(k). The main
tree holds columns 0 and 2 (filtration values 0 and 4^k), the paper's
setting; the other trees hold the columns in facets.VARIANTS.

Modes
  count     clean the FASTA, print the preprocessing summary and
            USABLE_GENOMES=N, write full/<collection>/accessions.txt
  worker    process genomes task_id, task_id + worker_count, ... in one
            process (the FASTA is read once per Slurm array task)
  validate  check that every usable genome has complete and consistent
            full and main files, summarise the timing, exit 1 on problems
  slice     write the variant trees from full/ and the symlinks
"""

import argparse
import os
import re
import sys
import time
import traceback
from collections import Counter
from pathlib import Path

import numpy as np
from Bio import SeqIO

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import facets  # noqa: E402


CODE_VERSION = "cann_features 2026-12-21"

PSRT_K_VALUES = (3, 4, 5)
KMER_COUNT_K_VALUES = (6, 7)            # counts written to the main tree
ALL_COUNT_K_VALUES = (3, 4, 5, 6, 7)    # counts kept in the npz

FACET_FEATURE_NAME = "facet0"
MAIN_VARIANT = "main"
MAIN_COLUMNS = facets.VARIANTS[MAIN_VARIANT]
NUMBER_OF_FILTRATION_POSITIONS = len(MAIN_COLUMNS)   # 2, as in config.py

FACET_VARIANTS = ("scale4", "density", "hidim")
FREQUENCY_VARIANT = "frequency"
FREQUENCY_K_VALUES = (3, 4, 5)
DEFAULT_SLICE_VARIANTS = FACET_VARIANTS + (FREQUENCY_VARIANT,)

VALID_DNA_CHARACTERS = frozenset("ACGT")
NON_ACGT = re.compile(r"[^ACGT]")


# =============================================================================
# ARGUMENTS
# =============================================================================

def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate, validate or slice the CANN features."
    )
    parser.add_argument("--mode", required=True,
                        choices=["count", "worker", "validate", "slice"])
    parser.add_argument("--fasta", required=True, help="input FASTA file")
    parser.add_argument("--out_root", required=True,
                        help="features root (holds full/, main/, scale4/, ...)")
    parser.add_argument("--collection", required=True,
                        help="collection name, e.g. NCBI2024_features")
    parser.add_argument("--task_id", type=int, default=0,
                        help="worker index (0 .. worker_count-1)")
    parser.add_argument("--worker_count", type=int, default=1,
                        help="number of workers sharing the genomes")
    parser.add_argument("--limit", type=int, default=None,
                        help="process at most this many genomes (testing)")
    parser.add_argument("--accessions", default=None,
                        help="comma-separated accessions to process (testing)")
    parser.add_argument("--overwrite", action="store_true",
                        help="recompute genomes whose files already exist")
    parser.add_argument("--variants", default=None,
                        help="comma-separated variant trees for slice "
                             "(default scale4,density,hidim,frequency) or "
                             "to check in validate (default: main only)")
    return parser.parse_args()


# =============================================================================
# FASTA CLEANING AND DEDUPLICATION
# =============================================================================

def extract_accession(text):
    """PZ251736.1, NC_007373.1, GCA_052313375.1 and the like."""
    match = re.search(r"([A-Z]{1,5}_?\d+\.\d+)", str(text))
    return match.group(1) if match else None


def get_record_accession(record):
    accession = extract_accession(record.id) or extract_accession(record.description)
    return accession if accession is not None else record.id.strip()


def clean_dna_sequence(raw_sequence):
    """
    Upper-case, U -> T, drop every other non-ACGT character one by one.
    Returns the cleaned sequence, the number of U converted and a
    Counter of the removed characters.
    """
    sequence = str(raw_sequence).upper()
    u_count = sequence.count("U")
    if u_count:
        sequence = sequence.replace("U", "T")
    removed_characters = Counter(NON_ACGT.findall(sequence))
    cleaned_sequence = NON_ACGT.sub("", sequence)
    return cleaned_sequence, u_count, removed_characters


def load_sequences(fasta_path, print_summary=False):
    """
    Read, clean and deduplicate the FASTA.

    * empty-after-cleaning records are skipped
    * same accession + same cleaned sequence: keep one
    * same accession + different cleaned sequence: error
    * different accessions with the same sequence: both kept (data.py
      removes same-family duplicates later, with the family labels)
    """
    records = list(SeqIO.parse(str(fasta_path), "fasta"))
    if len(records) == 0:
        raise ValueError(f"No sequences found in FASTA: {fasta_path}")

    sequence_by_accession = {}
    accession_order = []
    sequence_to_first_accession = {}
    duplicate_same_accession = []
    duplicate_different_accession = []
    conflicting_accessions = []
    empty_after_cleaning = []
    sequences_with_u = 0
    total_u_converted = 0
    sequences_cleaned = 0
    total_removed = 0
    removed_character_counts = Counter()
    cleaned_examples = []

    for record in records:
        accession = get_record_accession(record)
        cleaned, u_count, removed = clean_dna_sequence(record.seq)

        if u_count > 0:
            sequences_with_u += 1
            total_u_converted += u_count

        if removed:
            sequences_cleaned += 1
            removed_count = sum(removed.values())
            total_removed += removed_count
            removed_character_counts.update(removed)
            if len(cleaned_examples) < 20:
                cleaned_examples.append(
                    (accession, "".join(sorted(removed.keys())), removed_count,
                     len(str(record.seq)), len(cleaned))
                )

        if len(cleaned) == 0:
            empty_after_cleaning.append(accession)
            continue

        if accession in sequence_by_accession:
            if sequence_by_accession[accession] == cleaned:
                duplicate_same_accession.append(accession)
            else:
                conflicting_accessions.append(accession)
            continue

        if cleaned in sequence_to_first_accession:
            duplicate_different_accession.append(
                (accession, sequence_to_first_accession[cleaned])
            )
        else:
            sequence_to_first_accession[cleaned] = accession

        sequence_by_accession[accession] = cleaned
        accession_order.append(accession)

    if conflicting_accessions:
        conflicts = list(dict.fromkeys(conflicting_accessions))
        raise ValueError(
            "The same accession occurs in the FASTA with different "
            "cleaned nucleotide sequences.\n"
            "The pipeline will not choose one arbitrarily.\n"
            f"Examples: {conflicts[:20]}"
        )

    accessions = accession_order
    sequences = [sequence_by_accession[accession] for accession in accessions]
    if len(accessions) != len(set(accessions)):
        raise RuntimeError("Internal FASTA preprocessing error: duplicate accessions remain.")

    stats = {
        "raw_fasta_records": len(records),
        "usable_unique_genomes": len(accessions),
        "same_accession_same_sequence_duplicates_removed": len(duplicate_same_accession),
        "same_accession_same_sequence_examples": duplicate_same_accession[:20],
        "different_accession_same_sequence_duplicates_detected": len(duplicate_different_accession),
        "different_accession_same_sequence_examples": duplicate_different_accession[:20],
        "empty_after_cleaning_skipped": len(empty_after_cleaning),
        "empty_after_cleaning_examples": empty_after_cleaning[:20],
        "sequences_with_u": sequences_with_u,
        "total_u_converted": total_u_converted,
        "sequences_cleaned_nonstandard": sequences_cleaned,
        "total_nonstandard_characters_removed": total_removed,
        "removed_character_counts": dict(sorted(removed_character_counts.items())),
        "cleaned_examples": cleaned_examples,
    }
    if print_summary:
        print_fasta_preprocessing_summary(stats)
    return accessions, sequences, stats


def print_fasta_preprocessing_summary(stats):
    print("=" * 100)
    print("FASTA PREPROCESSING")
    print("=" * 100)
    print(f"Raw FASTA records                         : {stats['raw_fasta_records']}")
    print(f"Usable unique genomes                     : {stats['usable_unique_genomes']}")
    print(f"Same-accession duplicate records removed  : "
          f"{stats['same_accession_same_sequence_duplicates_removed']}")
    print(f"Different-accession duplicate seqs detected: "
          f"{stats['different_accession_same_sequence_duplicates_detected']}")
    print(f"Sequences cleaned for nonstandard letters : {stats['sequences_cleaned_nonstandard']}")
    print(f"Nonstandard letters removed               : {stats['total_nonstandard_characters_removed']}")
    print(f"Empty sequences skipped after cleaning    : {stats['empty_after_cleaning_skipped']}")
    print(f"Sequences containing U converted to T     : {stats['sequences_with_u']}")
    print(f"Total U letters converted to T            : {stats['total_u_converted']}")
    if stats["removed_character_counts"]:
        print()
        print("Removed nonstandard characters:")
        for character, count in stats["removed_character_counts"].items():
            print(f"  {character!r} : {count} occurrence(s)")
    if stats["cleaned_examples"]:
        print()
        print("Examples of cleaned genomes (accession | removed | count | old_len -> new_len):")
        for accession, characters, count, old_length, new_length in stats["cleaned_examples"]:
            print(f"  {accession} | {characters!r} | {count} | {old_length} -> {new_length}")
    if stats["same_accession_same_sequence_examples"]:
        print()
        print("Same-accession exact duplicate records removed:")
        for accession in stats["same_accession_same_sequence_examples"]:
            print(f"  {accession}")
    if stats["different_accession_same_sequence_examples"]:
        print()
        print("Different-accession exact sequence duplicates detected and retained "
              "(accession -> first matching accession):")
        for removed_accession, kept_accession in stats["different_accession_same_sequence_examples"]:
            print(f"  {removed_accession} -> {kept_accession}")
    if stats["empty_after_cleaning_examples"]:
        print()
        print("Empty-after-cleaning genomes skipped:")
        for accession in stats["empty_after_cleaning_examples"]:
            print(f"  {accession}")
    print("=" * 100)


# =============================================================================
# OUTPUT LAYOUT
# =============================================================================

class Layout:
    def __init__(self, out_root, collection):
        self.out_root = Path(out_root)
        self.collection = collection
        self.full = self.out_root / "full" / collection
        self.genomes = self.full / "genomes"
        self.logs = self.full / "logs"

    def tree(self, variant):
        return self.out_root / variant / self.collection

    def npz(self, accession):
        return self.genomes / f"{accession}.npz"

    def facet_dir(self, variant, k):
        return self.tree(variant) / "output_psrt" / "all_features" / f"k{k}"

    def count_dir(self, variant, k):
        return self.tree(variant) / "output_kmer" / "kmer_counts" / str(k)

    def facet_file(self, variant, k, accession):
        return self.facet_dir(variant, k) / f"{accession}_{FACET_FEATURE_NAME}.npy"

    def count_file(self, variant, k, accession):
        return self.count_dir(variant, k) / f"{accession}.npy"

    def main_files(self, accession):
        return ([self.facet_file(MAIN_VARIANT, k, accession) for k in PSRT_K_VALUES]
                + [self.count_file(MAIN_VARIANT, k, accession) for k in KMER_COUNT_K_VALUES])

    def variant_files(self, variant, accession):
        if variant == MAIN_VARIANT:
            return self.main_files(accession)
        if variant == FREQUENCY_VARIANT:
            return [self.count_file(variant, k, accession) for k in FREQUENCY_K_VALUES]
        return [self.facet_file(variant, k, accession) for k in PSRT_K_VALUES]


def atomic_save_npy(path, array):
    """Write to a temporary name, then rename: no half-written files."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with open(temporary, "wb") as handle:
        np.save(handle, array)
    os.replace(temporary, path)


def atomic_save_npz(path, **arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with open(temporary, "wb") as handle:
        np.savez(handle, **arrays)
    os.replace(temporary, path)


def load_npz(path):
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def ensure_symlink(link, target):
    """Relative symlink link -> target; replaces a wrong symlink."""
    link = Path(link)
    target = Path(target)
    link.parent.mkdir(parents=True, exist_ok=True)
    relative = os.path.relpath(target, link.parent)
    if link.is_symlink():
        if os.readlink(link) == relative:
            return "kept"
        link.unlink()
    elif link.exists():
        raise FileExistsError(f"{link} exists and is not a symlink")
    os.symlink(relative, link)
    return "created"


def parse_variants(text, default):
    if text is None:
        return list(default)
    variants = [item.strip() for item in text.split(",") if item.strip()]
    allowed = set(facets.VARIANTS) | {FREQUENCY_VARIANT}
    unknown = [variant for variant in variants if variant not in allowed]
    if unknown:
        raise ValueError(f"Unknown variants {unknown}; allowed: {sorted(allowed)}")
    return variants


# =============================================================================
# PER-GENOME FEATURES
# =============================================================================

def kmer_counts(codes, k):
    """Occurrence count of every k-mer in lexicographic order (4^k,)."""
    n = codes.size - k + 1
    if n <= 0:
        return np.zeros(4 ** k, dtype=np.int64)
    kmer_code = np.zeros(n, dtype=np.int64)
    for j in range(k):
        kmer_code = kmer_code * 4 + codes[j:j + n]
    return np.bincount(kmer_code, minlength=4 ** k).astype(np.int64)


def compute_genome(dna):
    start = time.perf_counter()
    codes = facets.encode_sequence(dna)
    facet_arrays = {k: facets.facet_features(dna, k, codes=codes) for k in PSRT_K_VALUES}
    middle = time.perf_counter()
    counts = {k: kmer_counts(codes, k) for k in ALL_COUNT_K_VALUES}
    end = time.perf_counter()

    for k in PSRT_K_VALUES:
        expected = (4 ** k, facets.NUMBER_OF_COLUMNS)
        if facet_arrays[k].shape != expected:
            raise RuntimeError(f"k={k}: facet shape {facet_arrays[k].shape}, expected {expected}")
        if not np.array_equal(facet_arrays[k][:, 0], counts[k]):
            raise RuntimeError(f"k={k}: facet column F0(0) differs from the k-mer counts")
    for k in ALL_COUNT_K_VALUES:
        if counts[k].shape != (4 ** k,):
            raise RuntimeError(f"k={k}: count shape {counts[k].shape}")
    return facet_arrays, counts, middle - start, end - middle


def write_genome(layout, accession, dna):
    facet_arrays, counts, seconds_facets, seconds_counts = compute_genome(dna)
    arrays = {f"facets_k{k}": facet_arrays[k].astype(np.int32) for k in PSRT_K_VALUES}
    arrays.update({f"counts_k{k}": counts[k] for k in ALL_COUNT_K_VALUES})
    arrays.update(
        length=np.int64(len(dna)),
        seconds_facets=np.float64(seconds_facets),
        seconds_counts=np.float64(seconds_counts),
        accession=np.str_(accession),
        code_version=np.str_(CODE_VERSION),
    )
    atomic_save_npz(layout.npz(accession), **arrays)
    for k in PSRT_K_VALUES:
        atomic_save_npy(layout.facet_file(MAIN_VARIANT, k, accession),
                        facet_arrays[k][:, MAIN_COLUMNS].astype(float))
    for k in KMER_COUNT_K_VALUES:
        atomic_save_npy(layout.count_file(MAIN_VARIANT, k, accession),
                        counts[k].astype(float))
    return len(dna), seconds_facets, seconds_counts


def write_variant(layout, variant, accession, data):
    """Write one genome's files of one variant tree from its npz content."""
    if variant == MAIN_VARIANT:
        for k in PSRT_K_VALUES:
            atomic_save_npy(layout.facet_file(variant, k, accession),
                            data[f"facets_k{k}"][:, MAIN_COLUMNS].astype(float))
        for k in KMER_COUNT_K_VALUES:
            atomic_save_npy(layout.count_file(variant, k, accession),
                            data[f"counts_k{k}"].astype(float))
    elif variant == FREQUENCY_VARIANT:
        for k in FREQUENCY_K_VALUES:
            atomic_save_npy(layout.count_file(variant, k, accession),
                            data[f"counts_k{k}"].astype(float))
    else:
        columns = facets.VARIANTS[variant]
        for k in PSRT_K_VALUES:
            atomic_save_npy(layout.facet_file(variant, k, accession),
                            data[f"facets_k{k}"][:, columns].astype(float))


def make_symlinks(layout, variants):
    """Shared count folders, so every variant tree is self-contained."""
    actions = []
    main_kmer = layout.tree(MAIN_VARIANT) / "output_kmer"
    for variant in variants:
        if variant in FACET_VARIANTS:
            link = layout.tree(variant) / "output_kmer"
            actions.append((str(link), ensure_symlink(link, main_kmer)))
        elif variant == FREQUENCY_VARIANT:
            for k in KMER_COUNT_K_VALUES:
                link = layout.count_dir(variant, k)
                actions.append((str(link), ensure_symlink(link, layout.count_dir(MAIN_VARIANT, k))))
    return actions


# =============================================================================
# MODES
# =============================================================================

def run_count(args):
    layout = Layout(args.out_root, args.collection)
    accessions, sequences, _ = load_sequences(args.fasta, print_summary=True)
    layout.full.mkdir(parents=True, exist_ok=True)
    with open(layout.full / "accessions.txt", "w") as handle:
        print("index\taccession\tlength", file=handle)
        for index, (accession, dna) in enumerate(zip(accessions, sequences)):
            print(f"{index}\t{accession}\t{len(dna)}", file=handle)
    print(f"Accession list: {layout.full / 'accessions.txt'}")
    print(f"USABLE_GENOMES={len(accessions)}")


def run_worker(args):
    layout = Layout(args.out_root, args.collection)
    accessions, sequences, _ = load_sequences(args.fasta)
    total = len(accessions)

    if args.accessions:
        wanted = [item.strip() for item in args.accessions.split(",") if item.strip()]
        index_by_accession = {accession: index for index, accession in enumerate(accessions)}
        missing = [accession for accession in wanted if accession not in index_by_accession]
        if missing:
            raise ValueError(f"Accessions not in the cleaned FASTA: {missing}")
        indices = [index_by_accession[accession] for accession in wanted]
    else:
        if args.worker_count < 1 or not 0 <= args.task_id < args.worker_count:
            raise ValueError(f"task_id {args.task_id} outside 0..{args.worker_count - 1}")
        indices = list(range(args.task_id, total, args.worker_count))
    if args.limit is not None:
        indices = indices[:args.limit]

    layout.logs.mkdir(parents=True, exist_ok=True)
    log_path = layout.logs / f"worker_{args.task_id:04d}.txt"
    done = skipped = failed = 0
    wall_start = time.perf_counter()
    with open(log_path, "a") as log:
        print(f"# {CODE_VERSION} | collection={args.collection} | fasta={args.fasta}", file=log)
        print(f"# worker {args.task_id} of {args.worker_count} | "
              f"{len(indices)} of {total} genomes | started {time.strftime('%Y-%m-%d %H:%M:%S')}",
              file=log)
        print("# index\taccession\tlength\tseconds_facets\tseconds_counts\tstatus", file=log)
        for index in indices:
            accession = accessions[index]
            dna = sequences[index]
            outputs = [layout.npz(accession)] + layout.main_files(accession)
            if not args.overwrite and all(path.exists() for path in outputs):
                skipped += 1
                print(f"{index}\t{accession}\t{len(dna)}\t\t\tskipped (exists)", file=log)
                continue
            try:
                length, seconds_facets, seconds_counts = write_genome(layout, accession, dna)
                done += 1
                print(f"{index}\t{accession}\t{length}\t{seconds_facets:.3f}\t"
                      f"{seconds_counts:.3f}\tok", file=log)
            except Exception:
                failed += 1
                print(f"{index}\t{accession}\t{len(dna)}\t\t\tFAILED", file=log)
                traceback.print_exc(file=log)
            log.flush()
        print(f"# finished: ok={done} skipped={skipped} failed={failed} "
              f"wall={time.perf_counter() - wall_start:.1f}s", file=log)

    print(f"worker {args.task_id}/{args.worker_count}: ok={done} skipped={skipped} failed={failed} "
          f"(log: {log_path})")
    if failed:
        sys.exit(1)


def run_slice(args):
    layout = Layout(args.out_root, args.collection)
    variants = parse_variants(args.variants, DEFAULT_SLICE_VARIANTS)
    accessions, _, _ = load_sequences(args.fasta)

    print("=" * 100)
    print("SLICE VARIANT TREES")
    print("=" * 100)
    print(f"Collection : {args.collection}")
    print(f"Variants   : {', '.join(variants)}")
    for variant in variants:
        if variant == FREQUENCY_VARIANT:
            print(f"  {variant:<10}: k-mer counts k=3,4,5 (plus links to k=6,7)")
        else:
            names = facets.column_names(3)
            print(f"  {variant:<10}: facet columns {facets.VARIANTS[variant]} = "
                  f"{[names[c] for c in facets.VARIANTS[variant]]} (shown for k=3)")

    written = skipped = failed = 0
    wall_start = time.perf_counter()
    for accession in accessions:
        targets = [path for variant in variants for path in layout.variant_files(variant, accession)]
        if not args.overwrite and all(path.exists() for path in targets):
            skipped += 1
            continue
        try:
            data = load_npz(layout.npz(accession))
            for variant in variants:
                write_variant(layout, variant, accession, data)
            written += 1
        except Exception as error:
            failed += 1
            if failed <= 20:
                print(f"FAILED {accession}: {error}")

    links = make_symlinks(layout, variants)
    print()
    for link, action in links:
        print(f"symlink {action}: {link}")
    print()
    print(f"Genomes written : {written}")
    print(f"Genomes skipped : {skipped} (all files present)")
    print(f"Genomes failed  : {failed}")
    print(f"Wall time       : {time.perf_counter() - wall_start:.1f} s")
    print("=" * 100)
    if failed:
        print("SLICE FAILED")
        sys.exit(1)
    print("SLICE COMPLETE")


def check_file_equals(path, expected, problems, accession, label):
    """Load a layout file and compare with the expected array."""
    if not path.exists():
        problems.append((accession, label, "missing"))
        return
    try:
        array = np.load(path, allow_pickle=False)
    except Exception as error:
        problems.append((accession, label, f"cannot load: {error}"))
        return
    if array.shape != expected.shape:
        problems.append((accession, label, f"shape {array.shape}, expected {expected.shape}"))
        return
    if not np.array_equal(array, expected):
        problems.append((accession, label, "values differ from the npz"))


def run_validate(args):
    layout = Layout(args.out_root, args.collection)
    variants = parse_variants(args.variants, ())
    accessions, sequences, _ = load_sequences(args.fasta, print_summary=True)
    total = len(accessions)

    print()
    print("=" * 100)
    print("FEATURE VALIDATION")
    print("=" * 100)
    print(f"Collection      : {args.collection}")
    print(f"Features root   : {layout.out_root}")
    print(f"Usable genomes  : {total}")
    print(f"Trees checked   : {', '.join([MAIN_VARIANT] + variants)}")

    problems = []
    complete = 0
    bases = 0
    seconds_facets = 0.0
    seconds_counts = 0.0
    slowest = (0.0, "", 0)
    versions = Counter()
    equal_to_count = {k: 0 for k in PSRT_K_VALUES}
    sum_f0_scale = {k: 0 for k in PSRT_K_VALUES}
    sum_count = {k: 0 for k in PSRT_K_VALUES}

    for accession, dna in zip(accessions, sequences):
        before = len(problems)
        path = layout.npz(accession)
        if not path.exists():
            problems.append((accession, "npz", "missing"))
            continue
        try:
            data = load_npz(path)
        except Exception as error:
            problems.append((accession, "npz", f"cannot load: {error}"))
            continue

        if int(data.get("length", -1)) != len(dna):
            problems.append((accession, "npz", f"length {data.get('length')} != {len(dna)}"))
        versions[str(data.get("code_version", "?"))] += 1

        for k in PSRT_K_VALUES:
            facet = data.get(f"facets_k{k}")
            count = data.get(f"counts_k{k}")
            if facet is None or facet.shape != (4 ** k, facets.NUMBER_OF_COLUMNS):
                problems.append((accession, f"facets k={k}", "missing or wrong shape"))
                continue
            if count is None or count.shape != (4 ** k,):
                problems.append((accession, f"counts k={k}", "missing or wrong shape"))
                continue
            if (facet < 0).any() or (count < 0).any():
                problems.append((accession, f"facets k={k}", "negative values"))
            if not np.array_equal(facet[:, 0], count):
                problems.append((accession, f"facets k={k}", "F0(0) differs from the counts"))
            check_file_equals(layout.facet_file(MAIN_VARIANT, k, accession),
                              facet[:, MAIN_COLUMNS].astype(float), problems, accession,
                              f"main facet k={k}")
            for variant in variants:
                if variant in FACET_VARIANTS:
                    check_file_equals(layout.facet_file(variant, k, accession),
                                      facet[:, facets.VARIANTS[variant]].astype(float),
                                      problems, accession, f"{variant} facet k={k}")
                elif variant == FREQUENCY_VARIANT and k in FREQUENCY_K_VALUES:
                    check_file_equals(layout.count_file(variant, k, accession),
                                      count.astype(float), problems, accession,
                                      f"{variant} counts k={k}")
            if np.array_equal(facet[:, 2], facet[:, 0]):
                equal_to_count[k] += 1
            sum_f0_scale[k] += int(facet[:, 2].sum())
            sum_count[k] += int(facet[:, 0].sum())

        for k in KMER_COUNT_K_VALUES:
            count = data.get(f"counts_k{k}")
            if count is None or count.shape != (4 ** k,):
                problems.append((accession, f"counts k={k}", "missing or wrong shape"))
                continue
            check_file_equals(layout.count_file(MAIN_VARIANT, k, accession),
                              count.astype(float), problems, accession, f"main counts k={k}")

        if len(problems) == before:
            complete += 1
            bases += len(dna)
            facet_seconds = float(data.get("seconds_facets", 0.0))
            seconds_facets += facet_seconds
            seconds_counts += float(data.get("seconds_counts", 0.0))
            if facet_seconds > slowest[0]:
                slowest = (facet_seconds, accession, len(dna))

    # Files in the main tree that belong to no usable genome.
    expected_names = set(accessions)
    stray = Counter()
    for k in PSRT_K_VALUES:
        directory = layout.facet_dir(MAIN_VARIANT, k)
        if directory.exists():
            suffix = f"_{FACET_FEATURE_NAME}.npy"
            for item in directory.iterdir():
                if item.name.endswith(suffix) and item.name[:-len(suffix)] not in expected_names:
                    stray[f"facet k={k}"] += 1
    for k in KMER_COUNT_K_VALUES:
        directory = layout.count_dir(MAIN_VARIANT, k)
        if directory.exists():
            for item in directory.iterdir():
                if item.name.endswith(".npy") and item.name[:-4] not in expected_names:
                    stray[f"counts k={k}"] += 1

    print()
    print(f"Complete genomes : {complete}/{total}")
    print(f"Problems         : {len(problems)}")
    print(f"Code versions    : {dict(versions)}")
    if stray:
        print(f"Stray files in the main tree (not in the usable list): {dict(stray)}")

    if complete:
        print()
        print("TIMING (worker measurements stored in the npz files, one CPU core)")
        print(f"Genomes                 : {complete}")
        print(f"Total bases             : {bases}")
        print(f"Facets k=3,4,5          : total {seconds_facets:.1f} s | "
              f"mean {seconds_facets / complete:.3f} s/genome | "
              f"{seconds_facets / max(bases, 1) * 1e6:.2f} s/Mb")
        print(f"Counts k=3..7           : total {seconds_counts:.1f} s | "
              f"mean {seconds_counts / complete:.3f} s/genome")
        print(f"Slowest genome          : {slowest[1]} ({slowest[2]} bp) {slowest[0]:.2f} s")
        print()
        print("FACET CHECK (main tree: filtration values 0 and 4^k)")
        for k in PSRT_K_VALUES:
            ratio = sum_f0_scale[k] / max(sum_count[k], 1)
            print(f"k={k}: sum F0(4^k) / sum F0(0) = {ratio:.3f} | "
                  f"genomes with F0(4^k) == F0(0) for every k-mer: {equal_to_count[k]}/{complete}")

    if problems:
        print()
        print("=" * 100)
        print("PROBLEMS")
        print("=" * 100)
        for accession, feature, reason in problems[:100]:
            print(f"{accession} | {feature} | {reason}")
        if len(problems) > 100:
            print(f"... {len(problems) - 100} additional problems not printed.")
        print()
        print("=" * 100)
        print("VALIDATION FAILED")
        print(f"Only {complete} of {total} genomes have all required features.")
        print("=" * 100)
        sys.exit(1)

    print()
    print("=" * 100)
    print("VALIDATION PASSED")
    print(f"All {total} usable genomes have all required features.")
    print("=" * 100)


# =============================================================================
# MAIN
# =============================================================================

def main():
    args = parse_args()
    if not os.path.exists(args.fasta):
        raise FileNotFoundError(f"FASTA file not found: {args.fasta}")
    if args.mode == "count":
        run_count(args)
    elif args.mode == "worker":
        run_worker(args)
    elif args.mode == "validate":
        run_validate(args)
    elif args.mode == "slice":
        run_slice(args)
    else:
        raise ValueError(f"Unknown mode: {args.mode}")


if __name__ == "__main__":
    main()
