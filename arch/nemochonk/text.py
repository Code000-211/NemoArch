#!/usr/bin/env python3
"""Raw CPU completion: python3 text.py ./runner MODEL_DIR 32 'The sky is'"""

import argparse
import base64
import json
from pathlib import Path
import re
import subprocess
import sys
import unicodedata


def category(char):
    # One proxy character per code point lets stdlib re match Tekken's
    # Unicode properties without changing the offsets into the original text.
    if char in ' /\r\n':
        return char
    cat = unicodedata.category(char)
    if cat[0] == 'L':
        return cat[1]
    if cat[0] in 'MN':
        return cat[0]
    return '\t' if char.isspace() and char not in '\x1c\x1d\x1e\x1f' else '.'


class Tekken:
    def __init__(self, path):
        with open(path, encoding='utf-8') as f:
            data = json.load(f)
        config = data['config']
        pattern = config['pattern'].replace(r'\p{L}', 'ultmo')
        for prop in ('Lu', 'Ll', 'Lt', 'Lm', 'Lo', 'N', 'M'):
            pattern = pattern.replace(r'\p{' + prop + '}', prop[-1])
        self.split = re.compile(pattern)
        self.offset = config['default_num_special_tokens']
        self.special = {s['token_str']: s['rank'] for s in data['special_tokens']}
        self.tokens = {v['rank'] + self.offset: base64.b64decode(v['token_bytes'])
                       for v in data['vocab'] if v['rank'] + self.offset < config['default_vocab_size']}
        self.ids = {token: i for i, token in self.tokens.items()}

    def bpe(self, raw):
        if raw in self.ids:
            return [self.ids[raw]]
        parts = [raw[i:i+1] for i in range(len(raw))]
        while len(parts) > 1:
            # Lowest rank first, leftmost on ties.
            best = None
            for i in range(len(parts) - 1):
                rank = self.ids.get(parts[i] + parts[i+1])
                if rank is not None and (best is None or rank < best):
                    best, index = rank, i
            if best is None:
                break
            parts[index:index+2] = [self.tokens[best]]
        return [self.ids[p] for p in parts]

    def encode(self, text):
        proxy = ''.join(map(category, text))
        ids = []
        for match in self.split.finditer(proxy):
            ids.extend(self.bpe(text[match.start():match.end()].encode()))
        return ids

    def decode(self, ids):
        return b''.join(self.tokens[i] for i in ids if i >= self.offset).decode(errors='replace')


def main():
    parser = argparse.ArgumentParser(description='Generate a raw NemoChonk completion on CPU.')
    parser.add_argument('executable')
    parser.add_argument('directory', type=Path)
    parser.add_argument('count', type=int)
    parser.add_argument('prompt')
    parser.add_argument('--tekken', type=Path, help='defaults to DIR/tekken.json')
    parser.add_argument('--no-bos', action='store_true')
    args = parser.parse_args()
    tok = Tekken(args.tekken or args.directory / 'tekken.json')
    ids = tok.encode(args.prompt)
    if not args.no_bos:
        ids.insert(0, tok.special['<s>'])
    if not ids:
        parser.error('empty prompt requires BOS')
    cmd = [args.executable, args.directory, str(args.count), *map(str, ids)]
    output = subprocess.check_output(cmd, text=True)
    generated = []
    for line in output.splitlines():
        token = int(line)
        if token == tok.special['</s>']:
            break
        generated.append(token)
    sys.stdout.write(tok.decode(generated))


if __name__ == '__main__':
    main()
