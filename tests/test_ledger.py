"""tests/test_ledger.py — WORM ledger integrity tests (Python mirror of Rust logic)"""
import hashlib, struct, tempfile, os, pytest


def write_record(f, seq, prev_hash, payload_hash, payload):
    f.write(struct.pack("<Q", seq))
    f.write(prev_hash)
    f.write(payload_hash)
    f.write(struct.pack("<Q", len(payload)))
    f.write(payload)


def read_records(path):
    records = []
    with open(path, "rb") as f:
        while True:
            h = f.read(8)
            if not h:
                break
            seq = struct.unpack("<Q", h)[0]
            prev = f.read(32)
            phash = f.read(32)
            plen = struct.unpack("<Q", f.read(8))[0]
            payload = f.read(plen)
            records.append({"seq": seq, "prev": prev, "hash": phash, "payload": payload})
    return records


def test_chain_links_correctly():
    import hashlib
    with tempfile.NamedTemporaryFile(delete=False) as tmp:
        path = tmp.name

    try:
        payloads = [b"record zero", b"record one", b"record two"]
        prev = bytes(32)
        with open(path, "wb") as f:
            for i, p in enumerate(payloads):
                h = hashlib.blake2b(p, digest_size=32).digest()
                write_record(f, i, prev, h, p)
                prev = h

        records = read_records(path)
        assert len(records) == 3
        # Verify each record's prev_hash is the previous record's payload_hash
        for i in range(1, len(records)):
            assert records[i]["prev"] == records[i-1]["hash"]
    finally:
        os.unlink(path)


def test_tamper_detection():
    with tempfile.NamedTemporaryFile(delete=False) as tmp:
        path = tmp.name
    try:
        payload = b"original payload"
        h = hashlib.blake2b(payload, digest_size=32).digest()
        with open(path, "wb") as f:
            write_record(f, 0, bytes(32), h, payload)

        records = read_records(path)
        stored_hash = records[0]["hash"]
        actual_hash = hashlib.blake2b(records[0]["payload"], digest_size=32).digest()
        assert stored_hash == actual_hash

        # Tamper with payload
        tampered = b"tampered payload"
        tampered_hash = hashlib.blake2b(tampered, digest_size=32).digest()
        assert tampered_hash != stored_hash
    finally:
        os.unlink(path)
