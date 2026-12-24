#!/usr/bin/env python3
"""Loopback-only functional checks for the dual-card launch preset, including real PNG inputs."""
import argparse
import base64
import getpass
import http.client
import json
import os
import re
import struct
import time
import zlib


def png(color):
    def chunk(tag, body):
        return struct.pack('>I', len(body)) + tag + body + struct.pack('>I', zlib.crc32(tag + body))
    header = struct.pack('>IIBBBBB', 256, 256, 8, 2, 0, 0, 0)
    raw = (b'\0' + bytes(color) * 256) * 256
    image = b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', header) + chunk(b'IDAT', zlib.compress(raw)) + chunk(b'IEND', b'')
    return 'data:image/png;base64,' + base64.b64encode(image).decode('ascii')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--port', type=int, default=8080)
    p.add_argument('--expect-model', help='reject a different model before sending prompts')
    p.add_argument('--timings', action='store_true', help='print per-request numeric metrics without text')
    p.add_argument('--long', action='store_true', help='also cross the 32K resident KV boundary')
    p.add_argument('--near-limit', action='store_true', help='also check near the 256K context cap (long, exclusive run)')
    args = p.parse_args()
    if not 0 < args.port < 65536:
        p.error('invalid port')
    key = os.environ.get('STRATA_API_KEY') or getpass.getpass('Local Strata key: ')
    if not key:
        raise SystemExit('This check expects an authenticated endpoint')

    def request(endpoint, data=None, *, auth=True):
        headers = {'Content-Type': 'application/json'}
        if auth:
            headers['Authorization'] = 'Bearer ' + key
        conn = http.client.HTTPConnection('127.0.0.1', args.port, timeout=(3600 if args.near_limit else 900) if data else 8)
        try:
            conn.request('POST' if data else 'GET', '/' + endpoint, json.dumps(data).encode() if data else None, headers)
            response = conn.getresponse()
            if not auth:
                if response.status not in (401, 403):
                    raise SystemExit(f'Unauthenticated {endpoint} returned HTTP {response.status}')
                return None
            if response.status != 200:
                raise SystemExit(f'{endpoint} returned HTTP {response.status}')
            return json.loads(response.read())
        finally:
            conn.close()

    request('v1/models', auth=False)
    engine = request('metrics')['engine']
    if args.expect_model and engine['model'] != args.expect_model:
        raise SystemExit('Unexpected active model')
    if not engine['images'] or engine['max_context'] != 262144:
        raise SystemExit('Expected 256K and image support')

    def check(label, content, expected, minimum=1):
        before = request('metrics')
        if (before['live']['state'] != 'idle' or before['live']['queued'] or
                before['engine']['model'] != engine['model'] or any(s['is_processing'] for s in request('slots'))):
            raise SystemExit('Server busy or model changed')
        start = time.monotonic()
        r = request('v1/chat/completions', dict(model=engine['model'], messages=[dict(role='user', content=content)],
                    max_tokens=1024, temperature=0, seed=143, stream=False, strata_checkpoint=False,
                    reasoning_effort='high', chat_template_kwargs=dict(enable_thinking=True, reasoning_effort='high')))
        elapsed = time.monotonic() - start
        time.sleep(.25)
        n = r['usage']['prompt_tokens']
        if args.timings:
            previous = {x['id'] for x in before['requests']}
            rows = [x for x in request('metrics')['requests'] if x['id'] not in previous]
            if (len(rows) != 1 or rows[0]['prompt_tokens'] != n or rows[0]['reused']
                    or rows[0].get('reasoning_recoveries')
                    or rows[0]['output_tokens'] != r['usage']['completion_tokens']):
                raise SystemExit(f'{label}: ambiguous request, prompt reuse, retry or token mismatch')
            sample = {key: rows[0].get(key) for key in ('prompt_tokens', 'prompt_ms', 'output_tokens',
                                                         'decode_ms', 'first_engine_token_s')}
            sample.update(case=label, wall_s=elapsed, start_s=start)
            print('SAMPLE ' + json.dumps(sample, allow_nan=False), flush=True)
        choice = r['choices'][0]
        if choice.get('finish_reason') != 'stop' or not (choice['message'].get('reasoning_content') or '').strip():
            raise SystemExit(f'{label}: missing reasoning or incomplete High answer')
        text = (choice['message'].get('content') or '').strip().lower()
        if n < minimum or not re.fullmatch(re.escape(expected) + r'[.。]?', text):
            raise SystemExit(f'{label} invalid response or insufficient prompt length ({n})')
        print(f'PASS {label}: prompt={n}, {elapsed:.3f}s', flush=True)

    check('text', 'Return only the sum of 25 and 17 as digits.', '42')
    check('code', 'Python 3: print("apple"[1:4]). Return only the printed letters.', 'ppl')
    check('extract', 'Return only the value of B in this record: {"A":761,"B":432,"C":824}.', '432')
    for title, color in [('red', (255, 0, 0)), ('blue', (0, 0, 255))]:
        check('vision-' + title, [{'type': 'image_url', 'image_url': {'url': png(color)}},
                              {'type': 'text', 'text': 'What is the solid color of this image? Answer in one English word.'}], title)
    probes = [(1800, '734861', 3072)]
    if args.long or args.near_limit:
        probes.append((17000, '481725', 32769))
    if args.near_limit:
        # Keep space for the full 1024-token High budget, plus template framing.
        probes.append((130480, '635182', 261000))
    for size, code, minimum in probes:
        prompt = 'Find the unique station ID in the log.\n' + ' standby' * size
        prompt += '\nStation ID: ' + code + '\n' + ' open' * size + '\nWhat is the station ID? Return only the six digits.'
        check('retrieval', prompt, code, minimum)


if __name__ == '__main__':
    main()
