"""Run inside the patched vLLM 0.30 image, outside throughput measurements.

VLLM_CC_CACHE_SAMPLING_METADATA=1 VLLM_CC_CACHE_READONLY_METADATA=1 \
    python3 patches/tests/check_sampling_cache_cuda.py

This requires a GPU and validates CC fallback buffers. It is not a CPU CI test.
"""
"""Actual CUDA validation; runs separately from the throughput benchmark."""
import json
import numpy as np
import torch
from vllm.sampling_params import SamplingParams
from vllm.v1.worker.gpu.sample.states import SamplingStates

# Match worker startup: resolve UVA coherence after the CUDA context exists.
# The probe deliberately answers optimistically before device initialization.
torch.cuda.set_device(0)
torch.cuda.init()
s = SamplingStates(8, 1024)
fields = ['temperature', 'top_p', 'top_k', 'min_p', 'seeds']
assert all(getattr(b, '_cc_cache_sampling_metadata', False)
           for f in fields for b in getattr(s,f).pool._uva_bufs)
a, b = torch.cuda.Stream(), torch.cuda.Stream()
for turn in range(24):
    # Changed request slots, explicit seeds, and heterogeneous sampling fields.
    if turn % 4 == 0:
        for row in range(8):
            s.add_request(row, SamplingParams(temperature=(row+1)/10,
                          top_p=0.5+(row%4)/10, top_k=1+row,
                          min_p=(row%3)/10, seed=1000+row+turn))
    consumer = a if turn % 2 == 0 else b
    with torch.cuda.stream(consumer):
        s.apply_staged_writes()
        outputs = [getattr(s,field).gpu.clone() for field in fields]
    consumer.synchronize()  # Reader retirement before this bounded test reuses slots.
    for field, output in zip(fields,outputs):
        np.testing.assert_array_equal(output.cpu().numpy(),getattr(s,field).np)

buffers=[buf for field in fields for buf in getattr(s,field).pool._uva_bufs]
hits=sum(getattr(buf,'_cc_sampling_cache_hits',0) for buf in buffers)
misses=sum(getattr(buf,'_cc_sampling_cache_misses',0) for buf in buffers)
assert hits>0 and misses>0
print(json.dumps({'gpu_values_match_cpu':True,'fields':fields,
                  'steps':24,'cache_hits':hits,'cache_misses':misses,
                  'consumer_streams':2,'reader_retirement':'synchronized per test step'}))

"""CUDA count-cache and same-count payload replacement checks, outside benchmarks."""
import json
import numpy as np
import torch
from vllm.v1.worker.gpu.states import RequestState
from vllm.v1.worker.gpu.sample.sampler import Sampler
from vllm.v1.worker.gpu.block_table import BlockTables

torch.cuda.set_device(0)
torch.cuda.init()
device = torch.device('cuda:0')
req = RequestState(8, 64, 256, 0, 1024, device)
s = Sampler(8, 1024, device, req)
b = BlockTables([16, 32], 8, 256, [8, 8], device, [16, 32])
names = [('penalties_state', 'repetition_penalty'),
         ('penalties_state', 'frequency_penalty'),
         ('penalties_state', 'presence_penalty'),
         ('logit_bias_state', 'num_allowed_token_ids'),
         ('logit_bias_state', 'num_logit_bias'),
         ('logit_bias_state', 'min_lens'),
         ('logit_bias_state', 'num_stop_token_ids'),
         ('logit_bias_state', 'restore_when_all_masked'),
         ('bad_words_state', 'num_bad_words'),
         ('logprob_token_ids_state', 'num_token_ids')]
tensors = [getattr(getattr(s, state), name) for state, name in names] + [b.num_blocks]
assert all(getattr(buf, '_cc_cache_sampling_metadata', False)
           for t in tensors for buf in t.pool._uva_bufs)
assert not any(getattr(buf, '_cc_cache_sampling_metadata', False)
               for state in [s.logit_bias_state.allowed_token_ids,
                             s.logit_bias_state.logit_bias,
                             s.bad_words_state.bad_word_token_ids,
                             s.logprob_token_ids_state.token_ids]
               for pool_name in ['write_indices', 'write_starts', 'write_cu_lens']
               for buf in getattr(state, pool_name)._uva_bufs)
streams = [torch.cuda.Stream(), torch.cuda.Stream()]
for turn in range(16):
    # Scalar updates and row clearing/reuse; payload changes even when counts do not.
    active = turn < 12
    for row in range(8):
        s.penalties_state.repetition_penalty.np[row] = 1 + (row + turn // 4) / 100
        s.penalties_state.frequency_penalty.np[row] = (row % 3) / 10 if active else 0
        s.penalties_state.presence_penalty.np[row] = (row % 2) / 10 if active else 0
        ids = [10 + turn + row, 50 + row]
        lb = s.logit_bias_state
        for t in [lb.num_allowed_token_ids, lb.num_logit_bias, lb.num_stop_token_ids,
                  s.logprob_token_ids_state.num_token_ids]:
            t.np[row] = 2 if active else 0
        lb.min_lens.np[row] = row + turn // 4
        lb.restore_when_all_masked.np[row] = row % 2 if active else 0
        s.bad_words_state.num_bad_words.np[row] = 1 if active else 0
        for payload in [lb.allowed_token_ids, lb.logit_bias_token_ids,
                        lb.stop_token_ids, s.logprob_token_ids_state.token_ids]:
            payload.stage_write(row, 0, ids)
        lb.logit_bias.stage_write(row, 0, [turn / 10, -row / 10])
        s.bad_words_state.bad_word_token_ids.stage_write(row, 0, ids)
        s.bad_words_state.bad_word_offsets.stage_write(row, 0, [0, 2])
        # Both two-dimensional count groups change on growth; same lengths overwrite.
        length = 2 + turn // 4 if active else 1
        block_ids = ([10 + turn + row + j for j in range(length)],
                     [100 + turn + row + j for j in range(length)])
        b.append_block_ids(row, block_ids, overwrite=True)
    stream = streams[turn % 2]
    with torch.cuda.stream(stream):
        s.apply_staged_writes()
        b.apply_staged_writes()
        copied = [t.gpu.clone() for t in tensors]
        bias_ids = s.logit_bias_state.logit_bias_token_ids.gpu[:, :2].clone()
        biases = s.logit_bias_state.logit_bias.gpu[:, :2].clone()
        allowed = s.logit_bias_state.allowed_token_ids.gpu[:, :2].clone()
        bad = s.bad_words_state.bad_word_token_ids.gpu[:, :2].clone()
        logprobs = s.logprob_token_ids_state.token_ids.gpu[:, :2].clone()
        blocks = [t.gpu[:, :length].clone() for t in b.block_tables]
        gathered = b.gather_block_tables(torch.arange(7, -1, -1, device=device), 8)
        gathered = [x[:, :length].clone() for x in gathered]
    stream.synchronize()  # Retire readers before test reuse; production contract is unchanged.
    for t, value in zip(tensors, copied):
        np.testing.assert_array_equal(value.cpu().numpy(), t.np)
    expected = [[10 + turn + row, 50 + row] for row in range(8)]
    for value in [bias_ids, allowed, bad, logprobs]:
        np.testing.assert_array_equal(value.cpu().numpy(), expected)
    np.testing.assert_allclose(biases.cpu().numpy(), [[turn / 10, -r / 10] for r in range(8)], atol=1e-7)
    for group, value in enumerate(blocks):
        offset = 10 if group == 0 else 100
        expected_blocks = np.array([[offset + turn + row + j for j in range(length)] for row in range(8)])
        np.testing.assert_array_equal(value.cpu().numpy(), expected_blocks)
        np.testing.assert_array_equal(gathered[group].cpu().numpy(), expected_blocks[::-1])
buffers = [buf for t in tensors for buf in t.pool._uva_bufs]
hits = sum(getattr(buf, '_cc_sampling_cache_hits', 0) for buf in buffers)
misses = sum(getattr(buf, '_cc_sampling_cache_misses', 0) for buf in buffers)
assert hits > 0 and misses > 0
print(json.dumps({'readonly_gpu_values_match_cpu': True, 'fields': 11, 'steps': 16,
                  'cache_hits': hits, 'cache_misses': misses, 'same_count_payload_replacement': True,
                  'two_group_block_growth_and_overwrite': True, 'row_clearing': True,
                  'consumer_streams': 2}))
