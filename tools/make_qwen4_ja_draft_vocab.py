#!/usr/bin/env python3
"""Generate 49,152-token (54.0 MiB Q4_0, L3-resident on RX 7800 XT 64 MiB Infinity Cache)
Japanese-protected draft_vocab.bin for Qwen4-35B-A3B Strata (--mtp-draft-vocab)."""
import argparse, json, os, struct

def build_gpt2_u2b():
    u2b = [-1] * 512
    for b in range(33, 127): u2b[b] = b
    for b in range(161, 173): u2b[b] = b
    for b in range(174, 256): u2b[b] = b
    n_extra = 0
    for b in range(256):
        if u2b[b] < 0: u2b[256 + n_extra] = b; n_extra += 1
    return u2b

def dec_gpt2(s, u2b):
    out = bytearray()
    for ch in s:
        cp = ord(ch)
        if cp < 512 and u2b[cp] >= 0: out.append(u2b[cp])
        else: out.extend(ch.encode('utf-8'))
    return bytes(out)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tokenizer-dir', required=True, help='Path to pack/tokenizer (contains tokenizer.json & vocab.json)')
    ap.add_argument('--out', required=True, help='Output binary int32 file path')
    ap.add_argument('--target', type=int, default=49152, help='Total draft vocab rows (default: 49152 = 54.0 MiB Q4_0)')
    ap.add_argument('--min-ascii', type=int, default=22000, help='Minimum top-frequency ASCII/Code tokens')
    args = ap.parse_args()

    meta = json.load(open(os.path.join(args.tokenizer_dir, 'tokenizer.json'), encoding='utf-8'))
    vocab = json.load(open(os.path.join(args.tokenizer_dir, 'vocab.json'), encoding='utf-8'))
    u2b = build_gpt2_u2b()
    n_vocab = meta.get('vocab_size', 248320)
    special_ids = set(meta.get('special_ids', []))
    id2tok = [''] * n_vocab
    for tok, idx in vocab.items():
        if 0 <= idx < n_vocab: id2tok[idx] = tok

    ja_kana, ja_kanji, partial_ids, ascii_ids, other_ids, tail_ids = [], [], [], [], [], []
    for i in range(n_vocab):
        if i >= 248000 or i in special_ids or i < 256:
            tail_ids.append(i); continue
        raw = dec_gpt2(id2tok[i], u2b)
        try:
            txt = raw.decode('utf-8')
        except UnicodeDecodeError:
            partial_ids.append(i); continue
        has_kana = any((0x3000 <= ord(c) <= 0x30FF) or (0xFF00 <= ord(c) <= 0xFFEF) for c in txt)
        has_kanji = any((0x3400 <= ord(c) <= 0x4DBF) or (0x4E00 <= ord(c) <= 0x9FFF) for c in txt)
        if has_kana: ja_kana.append(i)
        elif has_kanji: ja_kanji.append(i)
        elif all(ord(c) < 128 for c in txt): ascii_ids.append(i)
        else: other_ids.append(i)

    sel = set()
    def add_up(lst):
        for x in lst:
            if len(sel) >= args.target: break
            sel.add(x)

    add_up(tail_ids)
    add_up(partial_ids)
    add_up(ja_kana)
    rem = args.target - len(sel)
    ascii_budget = min(len(ascii_ids), max(args.min_ascii, rem - len(ja_kanji)))
    kanji_budget = rem - ascii_budget
    add_up(ja_kanji[:kanji_budget])
    add_up(ascii_ids[:ascii_budget])
    add_up(ja_kanji[kanji_budget:])
    add_up(ascii_ids[ascii_budget:])
    add_up(other_ids)

    ids = sorted(sel)
    assert len(ids) == args.target
    with open(args.out, 'wb') as f:
        f.write(struct.pack(f'<{len(ids)}i', *ids))
    print(f'Wrote {args.out}: {len(ids)} tokens (kana={len(ja_kana)}, kanji={min(len(ja_kanji), kanji_budget)}, ascii={ascii_budget})')

if __name__ == '__main__':
    main()
