#!/usr/bin/env python3
"""Benchmark a running, idle Strata server on loopback. Never start/stop it or save chats."""
import argparse
import getpass
import hashlib
import http.client
import json
import math
import re
import os
import time

PROMPTS = (
    'In English write a detailed story about an engineer who builds a water clock at a mountain railway station. Include a conversation and at least 400 words.',
    '用中文说明为什么多显卡推理有时比单卡慢，分条给出实验方法，每条都举例，至少五百字。',
    'Write Python code for a robust streaming CSV reader, including type annotations, a docstring, and multiple unittest tests. Code only.',
    'Write an ordered list with the names of the first 100 positive integers in English, with one number per line and its square in digits.',
    '用中文编写一个野外植物观测计划，列具体步骤和设备清单，至少八百字。',
    'Compare three ways to implement a thread-safe counter in modern C++. Include code for each, tradeoffs and a performance test.',
)
WORKLOADS = {'mixed': [160] * 6, 'high': [160] * 6, 'thinking': [128] * 6, 'lengths': [128] * 4 + [512] * 2 + [256] * 2}


# Exact integer responses; no eval, saving prompts or printing reasoning.
CASES = [
    ('A box has 14 trays, each with 17 marbles. After taking away 29, how many remain?', 14*17-29),
    ('Find the least positive integer divisible by 8, 12 and 15.', 120),
    ('What is the remainder when 999 is divided by 17?', 999%17),
    ('A price of 240 is discounted by 15 percent. What is the new price?', 204),
    ('一个水箱有180升水，每分钟进水13升同时排水8升，9分钟后有多少升？', 225),
    ('一个班有32人，18人喜欢数学，21人喜欢物理，5人两门都不喜欢。两门都喜欢的有几人？', 12),
    ('If 3*x + 7 = 58, calculate x.', 17),
    ('Starting at 09:48 and ending at 11:13 on the same day, how many minutes pass?', 85),
    ('In Python 3, what does this print? print(sum(range(3,20,4)))', sum(range(3,20,4))),
    ('In Python 3, what does this print? print(int("101110",2))', int('101110',2)),
    ('In Python 3 what is printed? x=[1,2,3]; y=x; y.extend(x[:2]); print(sum(x))', 9),
    ('In Python 3 what is printed? print(len("abcabcabc".replace("bc", "z")))', 6),
    ('C++: int x = 3; for(int i=0;i<3;++i) x=2*x+1; What is x at the end?', 31),
    ('In JavaScript what does this output? console.log([1,2,3,4,5].filter(x => x%2===1).reduce((a,b)=>a+b,0))', 9),
    ('In an SQL table with values 1, NULL, 2, 2, NULL, what does SELECT COUNT(DISTINCT val) return for that column?', 2),
    ('Rows: {id:12,rev:2,value:471},{id:18,rev:3,value:98},{id:12,rev:4,value:301}. Return the latest value for id 12.', 301),
    ('从编码表 甲:126、乙:390、丙:472、丁:921 中提取丙对应的数。', 472),
    ('Which is the second smallest unique number in 44,17,17,62,9,20?', 17),
    ('A ranks higher than B. D ranks lower than B but higher than C. If the highest ranks first, what is the rank of D?', 3),
    ('At noon a clock loses exactly 2 minutes per real hour. After 7 real hours, how many minutes is it behind if it was correct at noon?', 14),
]
INSTRUCTION = '\nReturn only the resulting integer in decimal digits, no other text.'


# Independent follow-ups: two per failure class, kept separate from the original score.
# No answers or task classification reach the production server, just the user questions.
TRANSFER = [
    ('What is the remainder when 814 is divided by 23?', 814 % 23),
    ('把 647 颗珠子每 19 颗装一袋，装满尽量多的袋子后剩几颗？', 647 % 19),
    ('In Python 3 what is printed? print(sum(range(4, 24, 5)))', sum(range(4, 24, 5))),
    ('Python 3 的 print(sum(range(14, 2, -3))) 输出什么？', sum(range(14, 2, -3))),
    ('Python 3: x=[2,5,8]; y=x; y.extend(x[1:]); print(sum(x)) What is printed?', 2+5+8+5+8),
    ('Python 3: x=[4,2,9]; y=x.copy(); y.extend(x[:2]); print(sum(x)) What is printed?', 4+2+9),
    ('What does Python 3 print? print(len("mnomnomno".replace("mn", "k")))', len('mnomnomno'.replace('mn','k'))),
    ('Python 3 的 print(len("abababa".replace("ab", "xyz"))) 输出什么？', len('abababa'.replace('ab','xyz'))),
    ('C++: int x=2; for(int i=0;i<4;++i) x=2*x+3; Give the final x.', (2+3) * 2**4 - 3),
    ('C++: int x=1; for(int i=1;i<=3;i++) x=3*x+2; Give the final x.', (1+1) * 3**3 - 1),
    ('P outranks R. S outranks P. Q is below P but above R. Rank Q from highest (1) to lowest.', 3),
    ('甲比乙高，丙比乙矮，丁比乙高但比甲矮。四人从高到矮排序，丁排第几？', 2),
]
STRICT_MODES = {'qa-default': (None, None), 'qa-high': (True, 'high'), 'qa-off': (False, None), 'qa-verify': (True, 'low')}


# Same order, same 1024-token budget, same benchmark: the isolated R4 control.
# A score alone would let a newly broken answer hide behind a newly fixed one.
R4_MISSES = {False: {3, 9, 11, 12, 13, 19}, True: set()}


def quality_failures(thinking, misses, capped):
    failures = []
    regressions = set(misses) - R4_MISSES[thinking]
    if regressions:
        failures.append(f'thinking={thinking}: new incorrect answers {sorted(regressions)}')
    if capped:
        failures.append(f'thinking={thinking}: {capped} truncated answers')
    return failures


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('workload', choices=(*WORKLOADS, *STRICT_MODES, 'release', 'qa', 'qa-low'),
                   help='release: verify default, time 6 x 160 at High, then strict QA at High; high: timing only; '
                        'qa-high: strict High; qa: 20 direct; qa-low: mixed + direct + low; qa-default/off/verify: strict 20 + 12, '
                        'using server defaults, explicit thinking off or low effort respectively')
    p.add_argument('--port', type=int, default=8080)
    p.add_argument('--expect-model', metavar='ID',
                   help='abort before sending prompts if a different model is served')
    p.add_argument('--min-sample', type=float, metavar='TOK_PER_S',
                   help='fail high/release if even one timed request falls below this rate')
    p.add_argument('--timings', action='store_true', help='print per-request numeric metrics without text')
    p.add_argument('--fingerprint', action='store_true',
                   help='print SHA-256 of visible UTF-8 answers for mixed; require full-length samples')
    p.add_argument('--min-decode', type=float, metavar='TOK_PER_S',
                   help='gate aggregate decode for high or release, or for mixed or qa-low with visible fingerprint')
    p.add_argument('--expect-sha256', type=str.lower, metavar='HEX',
                   help='require the concatenated visible text digest of a matching run; implies --fingerprint')
    p.add_argument('--check-r4', action='store_true',
                   help='qa-low only: reject new misses vs. the R4 IQ3_S sample and any length caps')
    args = p.parse_args()
    if args.check_r4:
        if args.workload != 'qa-low':
            p.error('--check-r4 requires qa-low')
        args.fingerprint = True
    if args.min_decode is not None:
        if not math.isfinite(args.min_decode) or args.min_decode <= 0:
            p.error('--min-decode must be positive and finite')
        if args.workload not in ('high', 'release'):
            args.fingerprint = True
    if args.min_sample is not None:
        if args.workload not in ('high', 'release') or not math.isfinite(args.min_sample) or args.min_sample <= 0:
            p.error('--min-sample requires high or release and a positive finite rate')
    if args.expect_sha256 is not None:
        if not re.fullmatch('[0-9a-f]{64}', args.expect_sha256):
            p.error('--expect-sha256 requires a 64-digit hexadecimal digest')
        args.fingerprint = True
    timed = {'qa-low': 'mixed', 'release': 'high'}.get(args.workload, args.workload)
    if args.fingerprint and timed != 'mixed':
        p.error('--fingerprint requires mixed or qa-low (non-thinking, 6 x 160)')
    if not 0 < args.port < 65536:
        p.error('invalid port')
    key = os.environ.get('STRATA_API_KEY') or getpass.getpass('Local Strata key (empty if not needed): ')

    def call(path, data=None):
        headers = {'Content-Type': 'application/json'}
        if key:
            headers['Authorization'] = 'Bearer ' + key
        conn = http.client.HTTPConnection('127.0.0.1', args.port, timeout=240 if data else 8)
        try:
            body = json.dumps(data).encode() if data else None
            conn.request('POST' if data else 'GET', '/' + path, body, headers)
            reply = conn.getresponse()
            if reply.status != 200:
                raise SystemExit(f'{path}: HTTP {reply.status}; aborted')
            return json.loads(reply.read())
        finally:
            conn.close()

    initial = call('metrics')['engine']
    print('model:', initial['model'], 'max_context:', initial['max_context'], 'workload:', args.workload)
    if args.expect_model and initial['model'] != args.expect_model:
        raise SystemExit('Unexpected active model; aborted')

    if args.workload == 'release':
        # Pinned Flash-Next tokenizer: compare the server default with an explicit High
        # request. A client override must not mask a lower server setting in acceptance.
        expected = args.expect_model or 'qwen3.8-flash-next-iq3_s'
        if (initial['model'] != expected or initial['max_context'] != 262144
                or not initial.get('images') or initial.get('drafting') != 'mtp'):
            raise SystemExit(f'Expected the 256K {expected} MTP preset with images')
        probe = dict(model=initial['model'], max_tokens=1024, messages=[dict(role='user', content=
                     'What is the remainder when 999 is divided by 17? Return only the integer.')])
        counts = [call('v1/messages/count_tokens', dict(probe, **fields))['input_tokens']
                  for fields in ({}, {'output_config': {'effort': 'high'}})]
        if counts != [73, 73]:
            raise SystemExit(f'Default/High prompt lengths {counts} do not match this release')
        print('Default/High prompt check: 73/73; timing includes reasoning tokens, not just visible text')

    def run(prompt, count, thinking, effort=None):
        before = call('metrics')
        if (before['live']['state'] != 'idle' or before['live']['queued'] or
                any(s['is_processing'] for s in call('slots')) or before['engine']['model'] != initial['model']):
            raise SystemExit('Server busy or model changed; aborted')
        payload = dict(model=initial['model'], messages=[dict(role='user', content=prompt)], max_tokens=count,
                       temperature=0, seed=143, stream=False, strata_checkpoint=False)
        if thinking is not None:
            payload['chat_template_kwargs'] = dict(enable_thinking=thinking)
        if effort == 'high':
            payload['reasoning_effort'] = 'high'
        if effort:
            payload['chat_template_kwargs']['reasoning_effort'] = effort
        t = time.monotonic()
        result = call('v1/chat/completions', payload)
        elapsed = time.monotonic() - t
        time.sleep(.21)
        recent = call('metrics')['requests']
        previous = {r['id'] for r in before['requests']}
        if len([r for r in recent if r['id'] not in previous]) != 1 or recent[0]['id'] in previous:
            raise SystemExit('Request metrics ambiguous; aborted')
        row = recent[0]
        if (row['prompt_tokens'] != result['usage']['prompt_tokens'] or row['reused']
                or not row['output_tokens']):
            raise SystemExit('Cache hit, invalid time or mismatched sample; aborted')
        choice = result['choices'][0]
        if effort == 'high' and (not (choice['message'].get('reasoning_content') or '').strip()
                                 or row.get('reasoning_recoveries')
                                 or result['usage'].get('completion_tokens') != row['output_tokens']):
            raise SystemExit('Missing reasoning, retry or token count mismatch at High; aborted')
        row['_start_monotonic_s'] = t
        return row, elapsed, choice

    reason, effort = STRICT_MODES.get(timed, (True, 'high') if timed == 'high' else (False, None))
    _, _, warm = run('What is 17 + 6? Return only digits.', 12 if reason is False else 1024, reason, effort)
    if (warm['message'].get('content') or '').strip() != '23' or (effort == 'high' and warm.get('finish_reason') != 'stop'):
        raise SystemExit('Warm-up answer incorrect; aborted')

    failures = []

    def answers(cases, reason, effort, label, strict=False):
        misses = []
        wall = 0
        capped = 0
        for i, (question, expected) in enumerate(cases, 1):
            _, elapsed, choice = run(question + INSTRUCTION, 1024, reason, effort)
            wall += elapsed
            capped += choice.get('finish_reason') == 'length'
            if ((choice['message'].get('content') or '').strip() != str(expected)
                    or (strict and choice.get('finish_reason') != 'stop')):
                misses.append(i)
        if strict and (misses or capped):
            failures.append(f'{label}: incorrect {misses}, truncated {capped}')
        if args.check_r4:
            failures.extend(quality_failures(reason, misses, capped))
        print(f'{label}: {len(cases) - len(misses)}/{len(cases)} exact; misses={misses}; '
              f'length caps={capped}; mean request={wall / len(cases):.3f}s', flush=True)

    def check_answers(low):
        for reason in ([False, True] if low else [False]):
            answers(CASES, reason, 'low' if reason else None, f'thinking={reason}')

    def strict_qa():
        answers(CASES, reason, effort, 'original', strict=True)
        answers(TRANSFER, reason, effort, 'transfer', strict=True)

    if timed in STRICT_MODES:
        strict_qa()
        if failures:
            raise SystemExit('Strict QA failed: ' + '; '.join(failures))
        print(f'PASS: {timed} exact, no length caps')
        return
    if timed == 'qa':
        check_answers(False)
        return
    first = []
    digest = hashlib.sha256()
    total = decode_ms = wall = 0
    rates = []
    for i, limit in enumerate(WORKLOADS[timed]):
        row, elapsed, choice = run(PROMPTS[i % len(PROMPTS)], limit, timed in ('thinking', 'high'), effort)
        n, ms = row['output_tokens'], row['decode_ms']
        if timed == 'high' and (n != limit or choice.get('finish_reason') != 'length'):
            raise SystemExit('Incomplete High timing sample; require exactly 160 generated tokens')
        if not math.isfinite(ms) or ms <= 0:
            raise SystemExit('Invalid decode time; aborted')
        if args.timings:
            sample = {key: row.get(key) for key in ('prompt_tokens', 'prompt_ms', 'output_tokens',
                                                     'decode_ms', 'first_engine_token_s')}
            sample.update(case=i + 1, wall_s=elapsed, start_s=row['_start_monotonic_s'])
            print('SAMPLE ' + json.dumps(sample, allow_nan=False), flush=True)
        if row.get('first_engine_token_s') is not None:
            first.append(row['first_engine_token_s'])
        if args.fingerprint:
            text = choice['message'].get('content') or ''
            if n != limit or not text.strip():
                raise SystemExit('Short or empty sample: no full fingerprint')
            encoded = text.encode('utf-8')
            print(f'{i + 1}: sha256={hashlib.sha256(encoded).hexdigest()}')
            digest.update(encoded)
        total += n
        decode_ms += ms
        rates.append(n * 1000 / ms)
        wall += elapsed
        print(f'{i + 1}: {n}/{limit} generated tokens, {ms:.1f} ms, {n * 1000 / ms:.2f} decode tok/s', flush=True)
    if args.fingerprint:
        print('concatenated visible text sha256=' + digest.hexdigest())
    if len(first) == len(WORKLOADS[timed]):
        print(f'mean first engine token: {sum(first)*1000 / len(first):.1f} ms')
    # Do not compare a rounded display value or the arithmetic mean of prompt rates.
    rate = total * 1000 / decode_ms
    print(f'{total} tokens; {rate:.3f} decode tok/s; {total / wall:.2f} end-to-end tok/s')
    print(f'Decode range {min(rates):.3f}..{max(rates):.3f} tok/s; '
          f'{sum(r >= 60 for r in rates)}/{len(rates)} samples at least 60 tok/s')
    if args.min_sample is not None and min(rates) < args.min_sample:
        failures.append(f'slowest sample {min(rates):.8g} below {args.min_sample:g} tok/s')
    if args.workload == 'release':
        strict_qa()
    if args.workload == 'qa-low':
        check_answers(True)
    if args.expect_sha256 is not None and digest.hexdigest() != args.expect_sha256:
        failures.append('visible output differs from the reference')
    if args.min_decode is not None and rate < args.min_decode:
        failures.append(f'aggregate decode {rate:.8g} below {args.min_decode:g} tok/s')
    if args.check_r4 and not failures:
        print('R4 comparison only: no new misses or caps; use qa-default for strict acceptance')
    if failures:
        raise SystemExit('Benchmark gate failed: ' + '; '.join(failures))
    if args.workload == 'release':
        print('PASS: High timing complete, 32 exact answers without truncation')


if __name__ == '__main__':
    main()
