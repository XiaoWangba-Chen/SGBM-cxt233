#!/usr/bin/env python3
"""通过下载的 ssh-mcp stdio 服务执行一条 MCP 请求并保存协议记录。"""
import json
import os
from pathlib import Path
import subprocess
import sys

root = Path(__file__).resolve().parent
request = json.loads(Path(sys.argv[1]).read_text())
transcript = []
env = {**os.environ, 'PYTHONPATH': str(root.parent / 'ssh-mcp/src')}
p = subprocess.Popen([sys.executable, '-m', 'ssh_mcp'], stdin=subprocess.PIPE,
                     stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env)


def send(message):
    transcript.append({'direction': 'request', 'message': message})
    p.stdin.write(json.dumps(message) + '\n')
    p.stdin.flush()


def rpc(i, method, params):
    send({'jsonrpc': '2.0', 'id': i, 'method': method, 'params': params})
    while True:
        line = p.stdout.readline()
        if not line:
            raise RuntimeError('MCP server stopped: ' + p.stderr.read())
        response = json.loads(line)
        transcript.append({'direction': 'response', 'message': response})
        if response.get('id') == i:
            if 'error' in response:
                raise RuntimeError(response['error'])
            return response['result']


try:
    server = rpc(1, 'initialize', {'protocolVersion': '2024-11-05', 'capabilities': {},
                                  'clientInfo': {'name': 'rk3576-sgbm-benchmark', 'version': '1.0'}})
    send({'jsonrpc': '2.0', 'method': 'notifications/initialized', 'params': {}})
    definitions = rpc(2, 'tools/list', {})
    assert request['name'] in [t['name'] for t in definitions['tools']]
    print('MCP server:', server.get('serverInfo'), 'tool:', request['name'], flush=True)
    result = rpc(3, 'tools/call', request)
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
    if result.get('isError'):
        raise SystemExit(1)
finally:
    Path(sys.argv[2]).write_text(json.dumps(transcript, ensure_ascii=False, indent=2))
    p.stdin.close()
    p.wait(timeout=10)
