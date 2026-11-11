"""Chapter 37 domain computation; owned by this backend."""
import hashlib
import ipaddress
import json
import re
import statistics
import time
from collections import deque
from datetime import datetime, timezone
from urllib.parse import urlsplit
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from jsonschema import Draft202012Validator

def result(summary, facts, allowed=True, patch=None):
    return {'allowed': bool(allowed), 'summary': summary, 'facts': facts, 'proposed_patch': patch or {}}

def evaluate(record, parameters):
    data = record['data']
    start = parameters.get('start', 'gateway')
    depth = parameters.get('depth', 2)
    queue, seen, relations = (deque([(start, 0)]), {start}, [])
    while queue:
        node, distance = queue.popleft()
        if distance >= depth:
            continue
        for edge in data['relations']:
            if edge['from'] == node:
                relations.append(edge)
                if edge['to'] not in seen:
                    seen.add(edge['to'])
                    queue.append((edge['to'], distance + 1))
    return result('Bounded graph traversal retained edge citations and memory classification.', {'nodes': sorted(seen), 'relations': relations, 'citations': data['citations'], 'memory_policy': {'semantic': 'reviewed source-backed facts', 'episodic': 'actor-scoped request history', 'retention_days': 30}, 'deletion': 'reviewed lab metadata request only'}, patch={'memory_review': 'source_checked'})
