"""Drive the ember binary with a tiny random-weight checkpoint (test harness only)."""
import json, os, random, socket, struct, subprocess, sys, tempfile, time
import http.client

def text(value):
    raw = value.encode()
    return struct.pack('<Q', len(raw)) + raw

def u32(value): return struct.pack('<I', value)
def u64(value): return struct.pack('<Q', value)
def kv(key, kind, value): return text(key) + u32(kind) + value
def strings(items): return u32(8) + u64(len(items)) + b''.join(text(i) for i in items)

def checkpoint():
    kept = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    codes = kept[:]
    for byte in range(256):
        if byte not in kept:
            codes.append(256 + len(codes) - 188)
            kept.append(byte)
    tokens = [chr(c) for _, c in sorted(zip(kept, codes))] + ['<|im_start|>', '<|im_end|>']
    tokens += ['<pad%d>' % i for i in range(288 - len(tokens))]
    meta = [kv('general.architecture', 8, text('qwen2'))]
    for key, value in [('embedding_length', 32), ('block_count', 2), ('feed_forward_length', 64),
                       ('attention.head_count', 4), ('attention.head_count_kv', 2)]:
        meta.append(kv('qwen2.' + key, 4, u32(value)))
    meta += [kv('qwen2.attention.layer_norm_rms_epsilon', 6, struct.pack('<f', 1e-6)),
             kv('qwen2.rope.freq_base', 6, struct.pack('<f', 1e6)),
             kv('tokenizer.ggml.model', 8, text('gpt2')), kv('tokenizer.ggml.pre', 8, text('qwen2')),
             kv('tokenizer.ggml.tokens', 9, strings(tokens)),
             kv('tokenizer.ggml.token_type', 9, u32(5) + u64(288)
                + b''.join(struct.pack('<i', 1 if i < 256 else 3) for i in range(288))),
             kv('tokenizer.ggml.merges', 9, strings([])),
             kv('tokenizer.ggml.eos_token_id', 4, u32(257))]
    tensors = [('token_embd.weight', [32, 288]), ('output_norm.weight', [32])]
    for layer in range(2):
        for name, shape in [('attn_norm', [32]), ('attn_q', [32, 32]), ('attn_k', [32, 16]),
                            ('attn_v', [32, 16]), ('attn_output', [32, 32]), ('ffn_norm', [32]),
                            ('ffn_gate', [32, 64]), ('ffn_up', [32, 64]), ('ffn_down', [64, 32])]:
            tensors.append(('blk.%d.%s.weight' % (layer, name), shape))
    rng, info, data = random.Random(1), b'', b''
    for name, shape in tensors:
        count = 1
        for extent in shape: count *= extent
        data += b'\0' * (-len(data) % 32)
        kind = 0 if len(shape) == 1 else 8
        info += text(name) + u32(len(shape)) + b''.join(map(u64, shape)) + u32(kind) + u64(len(data))
        if kind == 0:
            data += struct.pack('<%df' % count, *[1.0] * count)
        else:
            for _ in range(count // 32):
                data += struct.pack('<H32b', 0x2000, *[rng.randint(-127, 127) for _ in range(32)])
    head = b'GGUF' + u32(3) + u64(len(tensors)) + u64(len(meta)) + b''.join(meta) + info
    return head + b'\0' * (-len(head) % 32) + data

def main(binary):
    with tempfile.TemporaryDirectory() as folder:
        model = os.path.join(folder, 'tiny.gguf')
        with open(model, 'wb') as handle:
            handle.write(checkpoint())
        env = dict(os.environ, EMBER_HOME=folder)

        def run(*args, stdin=b''):
            return subprocess.run([binary, *args], input=stdin, capture_output=True, env=env, timeout=60)

        assert run('inspect', model).returncode == 0
        chat = run('chat', model, '--max-new-tokens', '6', '--seed', '3', stdin=b'hi\nagain\n/exit\n')
        assert chat.returncode == 0, chat.stderr
        assert b'reused' in chat.stderr
        assert run('run', model, 'hi', '--top-p', '2').returncode == 1
        assert run('rm', '../tiny').returncode == 1 and os.path.exists(model)

        with socket.socket() as probe:
            probe.bind(('127.0.0.1', 0))
            port = probe.getsockname()[1]
        server = subprocess.Popen([binary, 'serve', model, '--port', str(port)],
                                  stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env)
        try:
            def call(method, path, body=None, headers=None):
                link = http.client.HTTPConnection('127.0.0.1', port, timeout=30)
                link.request(method, path, body, headers or {})
                response = link.getresponse()
                return response.status, response.read().decode()

            for _ in range(100):
                try:
                    if call('GET', '/health')[0] == 200: break
                except OSError:
                    time.sleep(0.1)
            assert '<title>Ember</title>' in call('GET', '/')[1]
            assert json.loads(call('GET', '/v1/models')[1])['data'][0]['id'] == 'tiny'
            kind = {'Content-Type': 'application/json'}
            ask = {'messages': [{'role': 'user', 'content': 'merhaba \u015f "x"\n'}], 'max_tokens': 5}
            path = '/v1/chat/completions'
            status, body = call('POST', path, json.dumps(ask), kind)
            assert status == 200, body
            assert json.loads(body)['usage']['completion_tokens'] <= 5
            status, body = call('POST', path, json.dumps(dict(ask, stream=True)), kind)
            events = [line[6:] for line in body.split('\n\n') if line.startswith('data: ')]
            assert status == 200 and events[-1] == '[DONE]', body
            for event in events[:-1]: json.loads(event)
            for bad in ['{', '[' * 100, '{"messages":[]}', json.dumps(dict(ask, temperature=9))]:
                assert call('POST', path, bad, kind)[0] == 400, bad
            assert call('POST', path, json.dumps(ask), {'Content-Type': 'text/plain'})[0] == 415
            assert call('GET', '/', headers={'Host': 'evil.example'})[0] == 403
            assert call('POST', path, json.dumps(ask), dict(kind, Origin='http://evil.example'))[0] == 403
            assert call('GET', '/health')[0] == 200

            # Ollama-compatible discovery and inspection endpoints.
            assert json.loads(call('GET', '/api/version')[1])['version'] == '1.0.0'
            tags = json.loads(call('GET', '/api/tags')[1])['models'][0]
            assert tags['name'] == 'tiny' and tags['size'] == os.path.getsize(model)
            assert tags['details']['parameter_size'] != ''
            assert json.loads(call('GET', '/api/ps')[1])['models'][0]['name'] == 'tiny'
            status, body = call('POST', '/api/show', json.dumps({'model': 'tiny'}), kind)
            assert status == 200 and json.loads(body)['details']['family'] == 'qwen2'

            # Ollama /api/generate supports non-streaming and NDJSON streaming.
            status, body = call('POST', '/api/generate', json.dumps({
                'model': 'tiny', 'prompt': 'hi', 'stream': False,
                'options': {'num_predict': 3, 'temperature': 0.0, 'seed': 1}
            }), kind)
            generated = json.loads(body)
            assert status == 200 and generated['done'] is True
            assert generated['eval_count'] <= 3
            # Stop strings must also work when they arrive split across token pieces.
            status, stopped_body = call('POST', '/api/generate', json.dumps({
                'model': 'tiny', 'prompt': 'hi', 'stream': False,
                'options': {'num_predict': 3, 'temperature': 0.0, 'seed': 1},
                'stop': [generated['response'] or 'never-match-this']
            }), kind)
            assert status == 200 and json.loads(stopped_body)['done'] is True
            assert call('POST', '/api/generate', json.dumps({
                'model': 'not-loaded', 'prompt': 'hi', 'stream': False
            }), kind)[0] == 400
            status, body = call('POST', '/api/generate', json.dumps({
                'model': 'tiny', 'prompt': 'hi', 'stream': True, 'num_predict': 2
            }), kind)
            lines = [json.loads(line) for line in body.splitlines() if line]
            assert status == 200 and lines[-1]['done'] is True

            # Ollama /api/chat supports role-tagged messages and both stream modes.
            status, body = call('POST', '/api/chat', json.dumps({
                'model': 'tiny', 'messages': [{'role': 'user', 'content': 'hello'}],
                'stream': False, 'options': {'num_predict': 2}
            }), kind)
            chatted = json.loads(body)
            assert status == 200 and chatted['done'] is True
            assert chatted['message']['role'] == 'assistant'
        finally:
            server.kill()
            server.wait()
    print('end-to-end tests passed')

main(sys.argv[1])
