#!/usr/bin/env python3
"""Render local Strata High inputs. Do not write to the serving installation."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import runpy
import sys

HERE = Path(__file__).resolve().parent


def verify(path, sha):
    if hashlib.sha256(path.read_bytes()).hexdigest() != sha:
        raise ValueError(f'wrong source version: {path.name}')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('terminal', type=Path, help='trusted local Strata terminal directory')
    ap.add_argument('model', type=Path, help='first Q3_K_M GGUF shard')
    ap.add_argument('template', type=Path, help='deployed chat_template.jinja')
    ap.add_argument('corpus', type=Path, help='upstream tools/bench/profile_corpus.json')
    ap.add_argument('directory', type=Path, help='new private directory only')
    args = ap.parse_args()
    os.umask(0o077)
    bench = HERE/'bench-serving.py'
    verify(bench, 'b4ce260b265059fb66544e2f80e399844cbf3a6e45d8b52734b871d56ed5cc56')
    verify(args.corpus, 'c3dca65a767ec77d8774405206d4aaf5ae151581c25e6f17abbffc10bf4bd407')
    verify(args.template, 'c3cf9e34abf4f9e36c2d72165aa9c132d3e2a725b6c2586aaa3a8af9d7a81041')
    suite = runpy.run_path(str(bench))
    sys.path[:0] = [str(args.terminal.resolve()), str(args.terminal.resolve()/'tools')]
    from serve.frontend import ChatTemplate, openai_to_messages
    from strata_tokenizer import Tokenizer
    from gguf_reader import GGUFFile

    meta = GGUFFile(args.model).metadata
    if (meta['general.architecture'] != 'qwen4exp' or
            args.template.read_text() != meta['tokenizer.chat_template']):
        raise ValueError('architecture or template mismatch')
    tpl = ChatTemplate(args.template)
    tok = Tokenizer.from_gguf(args.model)
    args.directory.mkdir(mode=0o700)

    def emit(stem, question):
        messages = [dict(role='user', content=question)]
        req = dict(messages=messages, reasoning_effort='high',
                   chat_template_kwargs=dict(enable_thinking=True, reasoning_effort='high'))
        msgs, tools, opts = openai_to_messages(req)
        rendered = tpl.render(msgs, tools=tools, **opts)
        ids = tok.encode(rendered, parse_special=True)
        if not (1 < len(ids) <= 256) or (stem == 'qa' and len(ids) != 92):
            raise ValueError(f'unexpected length: {stem}')
        (args.directory/f'{stem}.txt').write_text(rendered, encoding='utf-8', newline='')
        (args.directory/f'{stem}.ids').write_text(' '.join(map(str, ids)), encoding='ascii')

    emit('qa', suite['CASES'][17][0] + suite['INSTRUCTION'])
    questions = {q for q, _ in suite['CASES']}
    corpus = json.loads(args.corpus.read_text(encoding='utf-8'))
    if len(corpus) != 45 or any(x['p'] in questions for x in corpus):
        raise ValueError('unexpected calibration corpus')
    for i, entry in enumerate(corpus):
        emit(f'data{i}', entry['p'])
    print('Prepared original QA input and 45 independent prompts')


if __name__ == '__main__':
    main()
