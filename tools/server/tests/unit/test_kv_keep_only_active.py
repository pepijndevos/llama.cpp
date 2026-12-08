import os
import tempfile
import pytest
from utils import *

server = ServerPreset.tinyllama2()

class LogReader:
    def __init__(self, path):
        self.path = path
        self.pos = 0
    def drain(self):
        with open(self.path) as f:
            f.seek(self.pos)
            content = f.read()
            self.pos = f.tell()
        return content

@pytest.fixture(autouse=True)
def create_server():
    global server
    server = ServerPreset.tinyllama2()
    server.n_slots = 2
    server.n_predict = 4
    server.temperature = 0.0
    server.server_slots = True
    server.cache_ram = 100
    server.kv_unified = True
    server.debug = True
    fd, server.log_path = tempfile.mkstemp(suffix='.log')
    os.close(fd)
    yield


LONG_PROMPT = (
    "Once upon a time in a land far away, there lived a brave knight "
    "who traveled across mountains and rivers to find the legendary "
    "golden sword hidden deep within the enchanted forest of whispers. "
    "He met many creatures along the way including dragons and fairies "
    "and wizards who helped him on his noble quest to save the kingdom."
)


# idle slot cleared on launch should restore from cache-ram
def test_clear_and_restore():
    global server
    server.start()
    log = LogReader(server.log_path)

    # verify feature is enabled
    assert "__TEST_TAG_CACHE_IDLE_SLOTS_ENABLED__" in log.drain()

    res = server.make_request("POST", "/completion", data={
        "prompt": LONG_PROMPT,
        "id_slot": 0,
        "cache_prompt": True,
    })
    assert res.status_code == 200
    original_prompt_n = res.body["timings"]["prompt_n"]

    # Slot 0 is the only slot with KV — should NOT be cleared
    assert "__TEST_TAG_CACHE_IDLE_SLOT__" not in log.drain()

    # Launching slot 1 clears idle slot 0
    res = server.make_request("POST", "/completion", data={
        "prompt": "The quick brown fox",
        "id_slot": 1,
        "cache_prompt": True,
    })
    assert res.status_code == 200
    assert "__TEST_TAG_CACHE_IDLE_SLOT__" in log.drain()

    # Re-send same prompt — should restore from cache-ram
    res = server.make_request("POST", "/completion", data={
        "prompt": LONG_PROMPT,
        "cache_prompt": True,
    })
    assert res.status_code == 200
    assert "updating prompt cache" in log.drain()
    assert res.body["timings"]["cache_n"] > 0
    assert res.body["timings"]["prompt_n"] < original_prompt_n

    # Follow-up — slot 0 kept its KV, no clearing needed
    res = server.make_request("POST", "/completion", data={
        "prompt": LONG_PROMPT + " The knight finally reached the castle gates.",
        "cache_prompt": True,
    })
    assert res.status_code == 200
    assert "__TEST_TAG_CACHE_IDLE_SLOT__" not in log.drain()


@pytest.mark.parametrize("n_slots,n_ctx,cache_ram,n_tokens_a,n_tokens_b", [
    (2, 512, 100, 350, 300),
    (3, 512, 100, 350, 300),
    # Both prompts fit in KV, but their states do not fit together in RAM.
    (2, 2048, 1, 1200, 700),
])
def test_restore_under_cache_pressure(n_slots, n_ctx, cache_ram, n_tokens_a, n_tokens_b):
    global server
    server.n_slots = n_slots
    server.n_ctx = n_ctx
    server.cache_ram = cache_ram
    server.override_kv = f"llama.context_length=int:{n_ctx}"
    server.start()

    res = server.make_request("POST", "/tokenize", data={"content": "Hello world"})
    assert res.status_code == 200
    tokens = res.body["tokens"]
    prompt_a = [tokens[0]] * n_tokens_a
    prompt_b = [tokens[-1]] * n_tokens_b

    for prompt, n_cached in [
        (prompt_a, 0),
        (prompt_a + [tokens[0]] * 10, n_tokens_a),
        (prompt_b, 0),
        (prompt_a + [tokens[0]] * 20, n_tokens_a + 10),
        (prompt_b + [tokens[-1]] * 10, n_tokens_b),
        (prompt_a + [tokens[0]] * 30, n_tokens_a + 20),
    ]:
        res = server.make_request("POST", "/completion", data={
            "prompt": prompt,
            "n_predict": 1,
            "cache_prompt": True,
        })
        assert res.status_code == 200
        assert res.body["timings"]["cache_n"] >= n_cached
        assert res.body["timings"]["prompt_n"] <= len(prompt) - n_cached


def test_disabled_with_flag():
    global server
    server.no_cache_idle_slots = True
    server.start()
    log = LogReader(server.log_path)

    # Feature should not be enabled
    assert "__TEST_TAG_CACHE_IDLE_SLOTS_ENABLED__" not in log.drain()

    res = server.make_request("POST", "/completion", data={
        "prompt": LONG_PROMPT,
        "id_slot": 0,
        "cache_prompt": True,
    })
    assert res.status_code == 200

    # Request on different slot — should NOT trigger clearing
    res = server.make_request("POST", "/completion", data={
        "prompt": "The quick brown fox",
        "id_slot": 1,
        "cache_prompt": True,
    })
    assert res.status_code == 200
    assert "__TEST_TAG_CACHE_IDLE_SLOT__" not in log.drain()


def _distinct_tokens(n: int) -> list[int]:
    res = server.make_request("POST", "/tokenize", data={"content": "alpha beta gamma delta"})
    assert res.status_code == 200
    tokens = list(dict.fromkeys(res.body["tokens"]))
    assert len(tokens) >= n
    return tokens[:n]


def test_spill_lru_victim():
    global server
    server.n_slots = 3
    server.n_ctx = 512
    server.cache_ram = 100
    server.no_cache_idle_slots = True
    server.override_kv = "llama.context_length=int:512"
    server.start()
    log = LogReader(server.log_path)

    t0, t1, t2 = _distinct_tokens(3)
    prompt_a = [t0] * 200
    prompt_b = [t1] * 200
    prompt_c = [t2] * 200

    # Fill slot 1 first (oldest), then slot 0 (newer, lower index).
    res = server.make_request("POST", "/completion", data={
        "prompt": prompt_b,
        "id_slot": 1,
        "n_predict": 1,
        "cache_prompt": True,
    })
    assert res.status_code == 200

    res = server.make_request("POST", "/completion", data={
        "prompt": prompt_a,
        "id_slot": 0,
        "n_predict": 1,
        "cache_prompt": True,
    })
    assert res.status_code == 200
    log.drain()

    # Slot 2 needs 200 cells (3 x 200 > n_ctx=512); oldest idle slot (1) must spill, not slot 0.
    res = server.make_request("POST", "/completion", data={
        "prompt": prompt_c,
        "id_slot": 2,
        "n_predict": 1,
        "cache_prompt": True,
    })
    assert res.status_code == 200
    spill_log = log.drain()
    assert "spilling LRU idle slot 1" in spill_log
    assert "spilling LRU idle slot 0" not in spill_log

    # Slot 0 kept its KV in VRAM without restoring from RAM cache.
    res = server.make_request("POST", "/completion", data={
        "prompt": prompt_a + [t0] * 10,
        "id_slot": 0,
        "n_predict": 1,
        "cache_prompt": True,
    })
    assert res.status_code == 200
    assert res.body["timings"]["cache_n"] >= 200
    assert res.body["timings"]["prompt_n"] <= 10
    assert "__TEST_TAG_PROMPT_CACHE_RESTORE__" not in log.drain()


def test_spill_save_before_purge():
    global server
    server.n_slots = 2
    server.n_ctx = 512
    server.cache_ram = 100
    server.no_cache_idle_slots = True
    server.override_kv = "llama.context_length=int:512"
    server.start()
    log = LogReader(server.log_path)

    t0, t1, t2 = _distinct_tokens(3)
    prompt_a = [t0] * 300
    prompt_b = [t1] * 300
    prompt_short = [t2] * 50

    res = server.make_request("POST", "/completion", data={
        "prompt": prompt_a,
        "id_slot": 0,
        "n_predict": 1,
        "cache_prompt": True,
    })
    assert res.status_code == 200
    log.drain()

    # Pressure on slot 1 must save slot 0 to RAM cache before clearing it.
    res = server.make_request("POST", "/completion", data={
        "prompt": prompt_b,
        "id_slot": 1,
        "n_predict": 1,
        "cache_prompt": True,
    })
    assert res.status_code == 200
    spill_log = log.drain()
    assert "spilling LRU idle slot 0" in spill_log
    assert "__TEST_TAG_CACHE_IDLE_SLOT__" in spill_log

    # Shrink slot 1 so restoring prompt_a fits in KV directly without another spill.
    res = server.make_request("POST", "/completion", data={
        "prompt": prompt_short,
        "id_slot": 1,
        "n_predict": 1,
        "cache_prompt": True,
    })
    assert res.status_code == 200
    log.drain()

    res = server.make_request("POST", "/completion", data={
        "prompt": prompt_a + [t0] * 10,
        "id_slot": 0,
        "n_predict": 1,
        "cache_prompt": True,
    })
    assert res.status_code == 200
    assert "__TEST_TAG_PROMPT_CACHE_RESTORE__" in log.drain()
    assert res.body["timings"]["cache_n"] >= 300
    assert res.body["timings"]["prompt_n"] <= 10


@pytest.mark.parametrize("n_slots,n_ctx,cache_ram,n_tokens_a,n_tokens_b", [
    (2, 512, 100, 350, 300),
    (3, 512, 100, 350, 300),
])
def test_restore_after_spill_no_cache_idle_slots(n_slots, n_ctx, cache_ram, n_tokens_a, n_tokens_b):
    global server
    server.n_slots = n_slots
    server.n_ctx = n_ctx
    server.cache_ram = cache_ram
    server.no_cache_idle_slots = True
    server.override_kv = f"llama.context_length=int:{n_ctx}"
    server.start()
    log = LogReader(server.log_path)

    t0, t1 = _distinct_tokens(2)
    prompt_a = [t0] * n_tokens_a
    prompt_b = [t1] * n_tokens_b

    for prompt, n_cached in [
        (prompt_a, 0),
        (prompt_a + [t0] * 10, n_tokens_a),
        (prompt_b, 0),
        (prompt_a + [t0] * 20, n_tokens_a + 10),
        (prompt_b + [t1] * 10, n_tokens_b),
        (prompt_a + [t0] * 30, n_tokens_a + 20),
    ]:
        res = server.make_request("POST", "/completion", data={
            "prompt": prompt,
            "n_predict": 1,
            "cache_prompt": True,
        })
        assert res.status_code == 200
        assert res.body["timings"]["cache_n"] >= n_cached
        assert res.body["timings"]["prompt_n"] <= len(prompt) - n_cached

    full_log = log.drain()
    assert "retrying prompt restore after spilling idle slot" in full_log
    assert "reason: prompt restore" in full_log


def test_restore_spill_lru_order():
    global server
    server.n_slots = 3
    server.n_ctx = 512
    server.cache_ram = 100
    server.no_cache_idle_slots = True
    server.override_kv = "llama.context_length=int:512"
    server.start()
    log = LogReader(server.log_path)

    t0, t1, t2 = _distinct_tokens(3)
    prompt_a = [t0] * 300
    prompt_b = [t1] * 250
    prompt_c = [t2] * 100

    # Put prompt_a in slot 0, then spill it to RAM cache via prompt_b on slot 1.
    res = server.make_request("POST", "/completion", data={
        "prompt": prompt_a,
        "id_slot": 0,
        "n_predict": 1,
        "cache_prompt": True,
    })
    assert res.status_code == 200

    res = server.make_request("POST", "/completion", data={
        "prompt": prompt_b,
        "id_slot": 1,
        "n_predict": 1,
        "cache_prompt": True,
    })
    assert res.status_code == 200

    # Slot 2 fits alongside slot 1 (250 + 100 <= 512) and is newer than slot 1.
    res = server.make_request("POST", "/completion", data={
        "prompt": prompt_c,
        "id_slot": 2,
        "n_predict": 1,
        "cache_prompt": True,
    })
    assert res.status_code == 200
    log.drain()

    # Restoring prompt_a (300 tokens) into slot 0 only needs to spill LRU slot 1 (250), keeping slot 2 warm.
    res = server.make_request("POST", "/completion", data={
        "prompt": prompt_a + [t0] * 10,
        "id_slot": 0,
        "n_predict": 1,
        "cache_prompt": True,
    })
    assert res.status_code == 200
    restore_log = log.drain()
    assert "spilling LRU idle slot 1" in restore_log
    assert "reason: prompt restore" in restore_log
    assert "spilling LRU idle slot 2" not in restore_log
    assert res.body["timings"]["cache_n"] >= 300
    assert res.body["timings"]["prompt_n"] <= 10

    # Slot 2 stayed in VRAM and hits without RAM restore.
    res = server.make_request("POST", "/completion", data={
        "prompt": prompt_c + [t2] * 5,
        "id_slot": 2,
        "n_predict": 1,
        "cache_prompt": True,
    })
    assert res.status_code == 200
    assert res.body["timings"]["cache_n"] >= 100
    assert res.body["timings"]["prompt_n"] <= 5
    assert "__TEST_TAG_PROMPT_CACHE_RESTORE__" not in log.drain()


def test_restore_retry_preserves_target_under_ram_limit():
    global server
    server.n_slots = 2
    server.n_ctx = 1600
    server.cache_ram = 1
    server.no_cache_idle_slots = True
    server.override_kv = "llama.context_length=int:1600"
    server.start()
    log = LogReader(server.log_path)

    t0, t1 = _distinct_tokens(2)
    prompt_a = [t0] * 1000
    prompt_b = [t1] * 900

    # Put prompt_a in slot 0, then spill it to RAM cache via prompt_b on slot 1.
    # Neither prompt fits together in KV (1000 + 900 > 1600) nor together in 1 MiB RAM.
    res = server.make_request("POST", "/completion", data={
        "prompt": prompt_a,
        "id_slot": 0,
        "n_predict": 1,
        "cache_prompt": True,
    })
    assert res.status_code == 200

    res = server.make_request("POST", "/completion", data={
        "prompt": prompt_b,
        "id_slot": 1,
        "n_predict": 1,
        "cache_prompt": True,
    })
    assert res.status_code == 200
    log.drain()

    # Restoring prompt_a must spill slot 1 without evicting prompt_a from RAM cache mid-retry.
    res = server.make_request("POST", "/completion", data={
        "prompt": prompt_a + [t0] * 10,
        "id_slot": 0,
        "n_predict": 1,
        "cache_prompt": True,
    })
    assert res.status_code == 200
    restore_log = log.drain()
    assert "exceeds available cache size limit" in restore_log
    assert "retrying prompt restore after spilling idle slot" in restore_log
    assert "__TEST_TAG_PROMPT_CACHE_RESTORE__" in restore_log
    assert res.body["timings"]["cache_n"] >= 1000
    assert res.body["timings"]["prompt_n"] <= 10


def test_restore_retry_keeps_pinned_target_over_earlier_short_prefix():
    global server
    server.n_slots = 4
    server.n_ctx = 512
    server.cache_ram = 100
    server.no_cache_idle_slots = True
    server.override_kv = "llama.context_length=int:512"
    server.start()
    log = LogReader(server.log_path)

    t0, t1, t2 = _distinct_tokens(3)
    prompt_e  = [t0] * 100 + [t2]
    prompt_t  = [t0] * 280 + [t1] * 20
    prompt_s0 = [t0] * 150 + [t2] * 30
    prompt_b  = [t2] * 280
    prompt_q  = [t0] * 280 + [t2] * 10

    # E (slot 1, oldest) + T (slot 2) fit in 512; S0 (slot 0) spills LRU E to front of RAM cache;
    # B (slot 3) then spills LRU T behind E in RAM cache, leaving S0 (180) + B (280) in VRAM.
    for prompt, id_slot in [
        (prompt_e,  1),
        (prompt_t,  2),
        (prompt_s0, 0),
        (prompt_b,  3),
    ]:
        res = server.make_request("POST", "/completion", data={
            "prompt": prompt,
            "id_slot": id_slot,
            "n_predict": 1,
            "cache_prompt": True,
        })
        assert res.status_code == 200

    log.drain()

    # For Q on slot 0 (holding S0): T beats S0 while E does not, so T is pinned.
    # Try 1 fails because slot 3 holds B (300 + 280 > 512); after prompt_clear() + spilling B,
    # retry must still restore pinned T (cache_n >= 280) instead of switching to earlier entry E (100).
    res = server.make_request("POST", "/completion", data={
        "prompt": prompt_q,
        "id_slot": 0,
        "n_predict": 1,
        "cache_prompt": True,
    })
    assert res.status_code == 200
    restore_log = log.drain()
    assert "retrying prompt restore after spilling idle slot" in restore_log
    assert "__TEST_TAG_PROMPT_CACHE_RESTORE__" in restore_log
    assert res.body["timings"]["cache_n"] >= 280
    assert res.body["timings"]["prompt_n"] <= 10
