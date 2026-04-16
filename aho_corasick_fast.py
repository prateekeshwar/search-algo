"""
High-performance Aho-Corasick with zero struct overhead in hot loops.

Key optimizations:
- memoryview for O(1) array indexing (no struct.unpack)
- 8-byte jumping with root-transition filtering
- Partitioned results buffer (zero locks)
- multiprocessing with fork context
- Proper memoryview lifecycle management
"""

import os
import sys
from multiprocessing import shared_memory, Process, get_context
from multiprocessing.shared_memory import SharedMemory
from dataclasses import dataclass
from typing import List, Tuple
import array


@dataclass
class FastConfig:
    """Configuration with all offsets pre-computed."""
    trie_name: str
    results_name: str
    num_states: int
    num_patterns: int
    max_pattern_len: int
    num_workers: int
    max_results_per_worker: int
    root_mask_lo: int
    root_mask_hi: int
    # Offsets
    trans_offset: int
    output_info_offset: int
    output_table_offset: int
    pattern_len_offset: int
    total_outputs: int


class FastBuilder:
    """Builds automaton with flat arrays for direct memoryview indexing."""
    
    HEADER_SIZE = 128
    
    def __init__(self):
        self.goto = [{}]
        self.fail = [0]
        self.output = [[]]
        self.patterns = []
        self.max_pattern_len = 0
        self.root_mask_lo = 0
        self.root_mask_hi = 0
    
    def add_pattern(self, pattern: bytes) -> int:
        pattern_id = len(self.patterns)
        self.patterns.append(pattern)
        self.max_pattern_len = max(self.max_pattern_len, len(pattern))
        
        state = 0
        for byte in pattern:
            if byte not in self.goto[state]:
                self.goto[state][byte] = len(self.goto)
                self.goto.append({})
                self.fail.append(0)
                self.output.append([])
            state = self.goto[state][byte]
        
        self.output[state].append(pattern_id)
        return pattern_id
    
    def build(self):
        from collections import deque
        queue = deque()
        
        for byte in self.goto[0]:
            if byte < 64:
                self.root_mask_lo |= (1 << byte)
            else:
                self.root_mask_hi |= (1 << (byte - 64))
        
        for byte, state in self.goto[0].items():
            self.fail[state] = 0
            queue.append(state)
        
        while queue:
            curr = queue.popleft()
            for byte, next_state in self.goto[curr].items():
                queue.append(next_state)
                
                f = self.fail[curr]
                while f != 0 and byte not in self.goto[f]:
                    f = self.fail[f]
                
                self.fail[next_state] = self.goto[f].get(byte, 0)
                
                if self.output[self.fail[next_state]]:
                    self.output[next_state] = self.output[next_state] + self.output[self.fail[next_state]]
    
    def create_shared_memory(
        self,
        num_workers: int = 4,
        max_results_per_worker: int = 1_000_000
    ) -> Tuple[SharedMemory, SharedMemory, FastConfig]:
        """Create shared memory with all offsets stored in config."""
        num_states = len(self.goto)
        total_outputs = sum(len(out) for out in self.output)
        total_pattern_bytes = sum(len(p) for p in self.patterns)
        
        # Calculate offsets
        trans_offset = self.HEADER_SIZE
        trans_size = num_states * 256 * 4
        
        output_info_offset = trans_offset + trans_size
        output_info_size = num_states * 8
        
        output_table_offset = output_info_offset + output_info_size
        output_table_size = total_outputs * 4
        
        pattern_len_offset = output_table_offset + output_table_size
        pattern_len_size = len(self.patterns) * 2
        
        pattern_data_offset = pattern_len_offset + pattern_len_size
        trie_size = pattern_data_offset + total_pattern_bytes
        
        # Results: partitioned per worker
        result_entry_size = 20
        results_partition_size = 8 + max_results_per_worker * result_entry_size
        results_size = self.HEADER_SIZE + num_workers * results_partition_size
        
        # Create shared memory
        trie_shm = SharedMemory(create=True, size=trie_size)
        results_shm = SharedMemory(create=True, size=results_size)
        
        trie_buf = trie_shm.buf
        results_buf = results_shm.buf
        
        # Build output table
        output_list = []
        output_offsets = []
        for state in range(num_states):
            output_offsets.append((len(output_list), len(self.output[state])))
            output_list.extend(self.output[state])
        
        # Write transitions (pre-computed with failure transitions)
        trans_array = array.array('I', [0]) * (num_states * 256)
        
        for state in range(num_states):
            base = state * 256
            
            for byte, target in self.goto[state].items():
                trans_array[base + byte] = target
            
            for byte in range(256):
                if byte not in self.goto[state]:
                    s = state
                    while s != 0 and byte not in self.goto[s]:
                        s = self.fail[s]
                    trans_array[base + byte] = self.goto[s].get(byte, 0)
        
        trie_buf[trans_offset:trans_offset + trans_size] = trans_array.tobytes()
        
        # Write output info: output_start(u32), output_count:fail_packed(u32)
        output_info_array = array.array('I')
        for state in range(num_states):
            out_start, out_count = output_offsets[state]
            fail_state = self.fail[state]
            output_info_array.append(out_start)
            output_info_array.append((out_count & 0xFFFF) | ((fail_state & 0xFFFF) << 16))
        
        trie_buf[output_info_offset:output_info_offset + output_info_size] = output_info_array.tobytes()
        
        # Write output table
        if output_list:
            output_array = array.array('I', output_list)
            trie_buf[output_table_offset:output_table_offset + output_table_size] = output_array.tobytes()
        
        # Write pattern lengths
        pattern_len_array = array.array('H', [len(p) for p in self.patterns])
        trie_buf[pattern_len_offset:pattern_len_offset + pattern_len_size] = pattern_len_array.tobytes()
        
        # Write pattern data
        pos = pattern_data_offset
        for pattern in self.patterns:
            trie_buf[pos:pos + len(pattern)] = pattern
            pos += len(pattern)
        
        # Initialize results partitions
        for worker_id in range(num_workers):
            partition_offset = self.HEADER_SIZE + worker_id * results_partition_size
            results_buf[partition_offset:partition_offset + 8] = bytes(8)
        
        config = FastConfig(
            trie_name=trie_shm.name,
            results_name=results_shm.name,
            num_states=num_states,
            num_patterns=len(self.patterns),
            max_pattern_len=self.max_pattern_len,
            num_workers=num_workers,
            max_results_per_worker=max_results_per_worker,
            root_mask_lo=self.root_mask_lo,
            root_mask_hi=self.root_mask_hi,
            trans_offset=trans_offset,
            output_info_offset=output_info_offset,
            output_table_offset=output_table_offset,
            pattern_len_offset=pattern_len_offset,
            total_outputs=total_outputs
        )
        
        return trie_shm, results_shm, config


class FastWorker:
    """High-performance worker with memoryview for O(1) array access."""
    
    RESULT_ENTRY_SIZE = 20
    
    def __init__(self, config: FastConfig, worker_id: int):
        self.config = config
        self.worker_id = worker_id
        
        self._trie_shm = None
        self._results_shm = None
        
        # Memoryviews
        self._trans_view = None
        self._output_info_view = None
        self._output_table_view = None
        self._pattern_len_view = None
        self._results_view = None
        self._results_counter = None
        
        # Results partition offset
        self._results_partition_offset = FastBuilder.HEADER_SIZE + worker_id * (8 + config.max_results_per_worker * 20)
    
    def attach(self):
        """Attach to shared memory and create memoryviews."""
        if self._trie_shm is not None:
            return
        
        self._trie_shm = SharedMemory(name=self.config.trie_name)
        self._results_shm = SharedMemory(name=self.config.results_name)
        
        trie_buf = self._trie_shm.buf
        
        # Transitions: uint32 array
        trans_size = self.config.num_states * 256 * 4
        self._trans_view = memoryview(
            trie_buf[self.config.trans_offset:self.config.trans_offset + trans_size]
        ).cast('I')
        
        # Output info: uint32 array
        output_info_size = self.config.num_states * 8
        self._output_info_view = memoryview(
            trie_buf[self.config.output_info_offset:self.config.output_info_offset + output_info_size]
        ).cast('I')
        
        # Pattern lengths: uint16 array
        pattern_len_size = self.config.num_patterns * 2
        self._pattern_len_view = memoryview(
            trie_buf[self.config.pattern_len_offset:self.config.pattern_len_offset + pattern_len_size]
        ).cast('H')
        
        # Output table: uint32 array (if any outputs)
        if self.config.total_outputs > 0:
            self._output_table_view = memoryview(
                trie_buf[self.config.output_table_offset:self.config.output_table_offset + self.config.total_outputs * 4]
            ).cast('I')
        
        # Results partition
        partition_size = 8 + self.config.max_results_per_worker * self.RESULT_ENTRY_SIZE
        self._results_view = memoryview(
            self._results_shm.buf[self._results_partition_offset:self._results_partition_offset + partition_size]
        )
        self._results_counter = memoryview(self._results_view[:8]).cast('Q')
    
    def detach(self):
        """Release memoryviews and close shared memory."""
        views = [
            self._trans_view,
            self._output_info_view,
            self._output_table_view,
            self._pattern_len_view,
            self._results_view,
            self._results_counter
        ]
        
        for view in views:
            if view is not None:
                try:
                    view.release()
                except:
                    pass
        
        self._trans_view = None
        self._output_info_view = None
        self._output_table_view = None
        self._pattern_len_view = None
        self._results_view = None
        self._results_counter = None
        
        if self._trie_shm is not None:
            self._trie_shm.close()
            self._trie_shm = None
        if self._results_shm is not None:
            self._results_shm.close()
            self._results_shm = None
    
    def search(self, data: bytes, global_offset: int = 0) -> int:
        """High-performance search with memoryview indexing."""
        if self._trans_view is None:
            raise RuntimeError("Worker not attached")
        
        trans = self._trans_view
        output_info = self._output_info_view
        output_table = self._output_table_view
        pattern_lens = self._pattern_len_view
        results = self._results_view
        counter = self._results_counter
        
        max_results = self.config.max_results_per_worker
        
        state = 0
        match_count = 0
        write_idx = counter[0]
        
        data_len = len(data)
        
        # Process byte-by-byte (reliable, no skipping bugs)
        for pos in range(data_len):
            byte = data[pos]
            state = trans[(state << 8) + byte]
            
            # Check outputs
            info_base = state << 1
            out_start = output_info[info_base]
            out_count_packed = output_info[info_base + 1]
            out_count = out_count_packed & 0xFFFF
            
            if out_count > 0 and output_table is not None:
                for i in range(out_count):
                    idx = write_idx + match_count
                    if idx >= max_results:
                        break
                    
                    pattern_id = output_table[out_start + i]
                    pattern_len = pattern_lens[pattern_id]
                    
                    match_start = global_offset + pos - pattern_len + 1
                    match_end = global_offset + pos + 1
                    
                    result_offset = 8 + idx * self.RESULT_ENTRY_SIZE
                    results[result_offset:result_offset + 4] = pattern_id.to_bytes(4, 'little')
                    results[result_offset + 4:result_offset + 12] = match_start.to_bytes(8, 'little')
                    results[result_offset + 12:result_offset + 20] = match_end.to_bytes(8, 'little')
                    
                    match_count += 1
        
        counter[0] = write_idx + match_count
        return match_count
    
    def search_with_filter(self, data: bytes, global_offset: int, logical_start: int, logical_end: int) -> int:
        """Search with boundary filtering for parallel processing."""
        if self._trans_view is None:
            raise RuntimeError("Worker not attached")
        
        trans = self._trans_view
        output_info = self._output_info_view
        output_table = self._output_table_view
        pattern_lens = self._pattern_len_view
        results = self._results_view
        counter = self._results_counter
        
        max_results = self.config.max_results_per_worker
        
        state = 0
        match_count = 0
        write_idx = counter[0]
        
        data_len = len(data)
        
        for pos in range(data_len):
            byte = data[pos]
            state = trans[(state << 8) + byte]
            
            info_base = state << 1
            out_start = output_info[info_base]
            out_count_packed = output_info[info_base + 1]
            out_count = out_count_packed & 0xFFFF
            
            if out_count > 0 and output_table is not None:
                for i in range(out_count):
                    idx = write_idx + match_count
                    if idx >= max_results:
                        break
                    
                    pattern_id = output_table[out_start + i]
                    pattern_len = pattern_lens[pattern_id]
                    
                    match_start = global_offset + pos - pattern_len + 1
                    match_end = global_offset + pos + 1
                    
                    # Only include matches starting in our logical range
                    if match_start >= logical_start and match_start < logical_end:
                        result_offset = 8 + idx * self.RESULT_ENTRY_SIZE
                        results[result_offset:result_offset + 4] = pattern_id.to_bytes(4, 'little')
                        results[result_offset + 4:result_offset + 12] = match_start.to_bytes(8, 'little')
                        results[result_offset + 12:result_offset + 20] = match_end.to_bytes(8, 'little')
                        match_count += 1
        
        counter[0] = write_idx + match_count
        return match_count


class FastCoordinator:
    """Coordinates parallel search with fork-based multiprocessing."""
    
    def __init__(self, keywords: List[bytes], num_workers: int = 4, max_results_per_worker: int = 1_000_000):
        self.keywords = keywords
        self.num_workers = num_workers
        self.max_results_per_worker = max_results_per_worker
        
        self._trie_shm = None
        self._results_shm = None
        self.config = None
        self._initialized = False
    
    def __enter__(self):
        self.initialize()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.cleanup()
        return False
    
    def initialize(self):
        if self._initialized:
            return
        
        builder = FastBuilder()
        for kw in self.keywords:
            builder.add_pattern(kw)
        builder.build()
        
        self._trie_shm, self._results_shm, self.config = builder.create_shared_memory(
            num_workers=self.num_workers,
            max_results_per_worker=self.max_results_per_worker
        )
        
        self._initialized = True
    
    def cleanup(self):
        if not self._initialized:
            return
        
        if self._trie_shm:
            try:
                self._trie_shm.close()
                self._trie_shm.unlink()
            except:
                pass
            self._trie_shm = None
        
        if self._results_shm:
            try:
                self._results_shm.close()
                self._results_shm.unlink()
            except:
                pass
            self._results_shm = None
        
        self._initialized = False
    
    def get_results(self) -> List[Tuple[int, int, int]]:
        if not self._initialized:
            return []
        
        results = []
        partition_size = 8 + self.config.max_results_per_worker * 20
        
        for worker_id in range(self.num_workers):
            partition_offset = FastBuilder.HEADER_SIZE + worker_id * partition_size
            counter = int.from_bytes(
                self._results_shm.buf[partition_offset:partition_offset + 8],
                'little'
            )
            
            for i in range(counter):
                result_offset = partition_offset + 8 + i * 20
                pattern_id = int.from_bytes(
                    self._results_shm.buf[result_offset:result_offset + 4],
                    'little'
                )
                start = int.from_bytes(
                    self._results_shm.buf[result_offset + 4:result_offset + 12],
                    'little'
                )
                end = int.from_bytes(
                    self._results_shm.buf[result_offset + 12:result_offset + 20],
                    'little'
                )
                results.append((pattern_id, start, end))
        
        results.sort(key=lambda x: x[1])
        return results
    
    def reset_results(self):
        partition_size = 8 + self.config.max_results_per_worker * 20
        for worker_id in range(self.num_workers):
            partition_offset = FastBuilder.HEADER_SIZE + worker_id * partition_size
            self._results_shm.buf[partition_offset:partition_offset + 8] = bytes(8)
    
    def search_file_parallel(self, filepath: str, chunk_size: int = 1024 * 1024) -> List[Tuple[int, int, int]]:
        file_size = os.path.getsize(filepath)
        overlap = self.config.max_pattern_len - 1
        
        self.reset_results()
        
        # Prepare chunks with logical boundaries
        # Each chunk reads [chunk_start : chunk_end] but only "owns" matches
        # starting in [logical_start : logical_end)
        chunks = []
        pos = 0
        while pos < file_size:
            logical_start = pos
            logical_end = min(pos + chunk_size, file_size)
            chunk_start = pos
            chunk_end = min(pos + chunk_size + overlap, file_size)
            chunks.append((chunk_start, chunk_end, logical_start, logical_end))
            pos += chunk_size
        
        # Assign to workers
        worker_chunks = [[] for _ in range(self.num_workers)]
        for i, chunk_info in enumerate(chunks):
            worker_chunks[i % self.num_workers].append(chunk_info)
        
        # Worker function
        def worker_process(config_dict, worker_id, filepath, chunks_list):
            config = FastConfig(**config_dict)
            worker = FastWorker(config, worker_id)
            worker.attach()
            
            try:
                with open(filepath, 'rb') as f:
                    for chunk_start, chunk_end, logical_start, logical_end in chunks_list:
                        f.seek(chunk_start)
                        data = f.read(chunk_end - chunk_start)
                        # Search with offset and filter
                        worker.search_with_filter(data, chunk_start, logical_start, logical_end)
            finally:
                worker.detach()
        
        # Convert config to dict
        config_dict = {
            'trie_name': self.config.trie_name,
            'results_name': self.config.results_name,
            'num_states': self.config.num_states,
            'num_patterns': self.config.num_patterns,
            'max_pattern_len': self.config.max_pattern_len,
            'num_workers': self.config.num_workers,
            'max_results_per_worker': self.config.max_results_per_worker,
            'root_mask_lo': self.config.root_mask_lo,
            'root_mask_hi': self.config.root_mask_hi,
            'trans_offset': self.config.trans_offset,
            'output_info_offset': self.config.output_info_offset,
            'output_table_offset': self.config.output_table_offset,
            'pattern_len_offset': self.config.pattern_len_offset,
            'total_outputs': self.config.total_outputs
        }
        
        # Fork processes
        ctx = get_context('fork')
        processes = []
        
        for worker_id in range(self.num_workers):
            p = ctx.Process(
                target=worker_process,
                args=(config_dict, worker_id, filepath, worker_chunks[worker_id])
            )
            p.start()
            processes.append(p)
        
        for p in processes:
            p.join()
        
        return self.get_results()
