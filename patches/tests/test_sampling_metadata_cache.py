"""CPU ownership tests for the exact code distributed by the patch.

CUDA visibility and concurrent serving require the separate B200 checks.
"""
import pathlib
import struct
import types
import unittest


class Array:
    def __init__(self, values):
        self.values = list(values)
        self.shape = (len(self.values),)

    def __getitem__(self, item):
        return Array(self.values[item])

    def tobytes(self):
        return b''.join(struct.pack('q', v) for v in self.values)


class Stream:
    def __init__(self):
        self.waits = []

    def wait_event(self, event):
        assert event.recorded
        self.waits.append(event)


class Event:
    def __init__(self):
        self.recorded = False

    def record(self, stream):
        self.recorded = True


class Device:
    device = 0

    def __init__(self, n):
        self.values = [0] * n

    def __getitem__(self, item):
        return self.values[item]


class CacheTests(unittest.TestCase):
    def setUp(self):
        self.stream = Stream()
        self.capturing = False
        test = self

        class Buffer:
            def __init__(self, n=4, enabled=True):
                self.np = Array([0] * n)
                self._uva = Device(n)
                self._cc_cache_sampling_metadata = enabled
                self.copies = 0

            def uva(self, n=None):
                self.copies += 1
                end = len(self.np.values) if n is None else n
                self._uva.values[:end] = self.np.values[:end]
                return self._uva if n is None else self._uva[:n]

        cuda = types.SimpleNamespace(Event=Event,
                                    current_stream=lambda device: test.stream,
                                    is_current_stream_capturing=lambda: test.capturing)
        path = pathlib.Path(__file__).parents[1] / 'patches/cc-sampling-metadata-cache.patch'
        section = path.read_text().split('--- a/vllm/v1/worker/gpu/sample/states.py')[0]
        added = '\n'.join(line[1:] for line in section.splitlines()
                          if line.startswith('+') and not line.startswith('+++'))
        scope = {'NonUvaBuffer': Buffer, 'torch': types.SimpleNamespace(cuda=cuda)}
        exec(compile(added, str(path), 'exec'), scope)
        self.Buffer = Buffer

    def test_unchanged_values_reuse_own_slot_and_wait_for_publication(self):
        b = self.Buffer()
        self.assertIs(b.uva(), b._uva)
        self.assertIs(b.uva(), b._uva)
        self.assertEqual(b.copies, 1)
        self.assertEqual(len(self.stream.waits), 1)
        self.stream = Stream()
        b.uva()
        self.assertEqual(len(self.stream.waits), 1)

    def test_changed_values_and_return_to_old_values_are_published(self):
        b = self.Buffer()
        for value in [0, 2, 0]:
            b.np.values[0] = value
            b.uva()
            self.assertEqual(b._uva.values[0], value)
        self.assertEqual(b.copies, 3)

    def test_partial_length_change_and_new_slot_have_no_stale_cache(self):
        b = self.Buffer()
        b.uva(2)
        b.uva(2)
        b.uva(4)
        self.assertEqual(b.copies, 2)
        grown = self.Buffer(n=8)
        grown.uva()
        self.assertEqual(grown.copies, 1)

    def test_round_robin_keeps_slot_pointer_and_values(self):
        slots = [self.Buffer(), self.Buffer()]
        for i, value in enumerate([1, 1, 1, 1, 2, 2, 2, 2, 1, 1]):
            b = slots[i % 2]
            b.np.values[:] = [value] * 4
            self.assertIs(b.uva(), b._uva)
            self.assertEqual(b._uva.values, [value] * 4)
        self.assertEqual([b.copies for b in slots], [3, 3])

    def test_two_dimensional_counts_snapshot_every_group(self):
        b = self.Buffer()
        b.np.shape = (2, 2)
        b.uva()
        b.uva()
        # Change a count in the second group while the first group is unchanged.
        b.np.values[3] = 7
        b.uva()
        self.assertEqual(b.copies, 2)
        self.assertEqual(b._uva.values, [0, 0, 0, 7])

    def test_capture_invalidates_cache_and_uses_original_path(self):
        b = self.Buffer()
        b.uva()
        self.capturing = True
        b.uva()
        self.assertIsNone(b._cc_sampling_publication)
        self.capturing = False
        b.uva()
        self.assertEqual(b.copies, 3)

    def test_unmarked_buffers_keep_copying(self):
        b = self.Buffer(enabled=False)
        b.uva()
        b.uva()
        self.assertEqual(b.copies, 2)
        b._cc_cache_sampling_metadata = True
        b.uva()
        b.uva()
        self.assertEqual(b.copies, 3)


if __name__ == '__main__':
    unittest.main()
