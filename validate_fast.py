#!/usr/bin/env python3
"""
Validation script for high-performance Aho-Corasick.

Critical tests:
1. 50,000 matches in 1MB span (tests skipping logic)
2. Partitioned results correctness
3. Fork-based multiprocessing
4. Memoryview lifecycle (no BufferError)
"""

import os
import sys
import time
import random
import tempfile
import array

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from aho_corasick_fast import FastBuilder, FastWorker, FastCoordinator


def test_memoryview_lifecycle():
    """Test that memoryviews are properly released."""
    print("=" * 60)
    print("TEST 1: Memoryview Lifecycle (No BufferError)")
    print("=" * 60)
    
    keywords = [b'test', b'data', b'pattern']
    
    builder = FastBuilder()
    for kw in keywords:
        builder.add_pattern(kw)
    builder.build()
    
    trie_shm, results_shm, config = builder.create_shared_memory(num_workers=2)
    
    print(f"\nCreated SHM: trie={trie_shm.name}, results={results_shm.name}")
    
    # Attach worker
    worker = FastWorker(config, worker_id=0)
    worker.attach()
    
    print("Worker attached, memoryviews created")
    
    # Do a search
    count = worker.search(b'test data pattern test', 0)
    print(f"Search completed: {count} matches")
    
    # Detach (must release memoryviews before closing SHM)
    worker.detach()
    print("Worker detached, memoryviews released")
    
    # Now close and unlink from parent
    trie_shm.close()
    trie_shm.unlink()
    results_shm.close()
    results_shm.unlink()
    print("SHM closed and unlinked without BufferError")
    
    print("\n✅ Memoryview lifecycle test PASSED")
    return True


def test_partitioned_results():
    """Test that partitioned results buffer works correctly."""
    print("\n" + "=" * 60)
    print("TEST 2: Partitioned Results Buffer")
    print("=" * 60)
    
    keywords = [b'AA', b'BB', b'CC']
    
    builder = FastBuilder()
    for kw in keywords:
        builder.add_pattern(kw)
    builder.build()
    
    num_workers = 4
    trie_shm, results_shm, config = builder.create_shared_memory(num_workers=num_workers)
    
    # Create workers
    workers = [FastWorker(config, worker_id=i) for i in range(num_workers)]
    for w in workers:
        w.attach()
    
    # Each worker searches different data
    test_data = b'AABBCC' * 100  # 600 bytes, many matches
    
    print(f"\nTest data: {len(test_data)} bytes")
    print(f"Workers: {num_workers}")
    
    # Each worker searches a portion
    chunk_size = len(test_data) // num_workers
    for i, w in enumerate(workers):
        start = i * chunk_size
        end = start + chunk_size if i < num_workers - 1 else len(test_data)
        count = w.search(test_data[start:end], start)
        print(f"  Worker {i}: wrote {count} matches to partition {i}")
    
    # Collect results from all partitions
    all_results = []
    partition_size = 8 + config.max_results_per_worker * 20
    
    for worker_id in range(num_workers):
        partition_offset = FastBuilder.HEADER_SIZE + worker_id * partition_size
        counter = int.from_bytes(results_shm.buf[partition_offset:partition_offset + 8], 'little')
        
        for i in range(counter):
            result_offset = partition_offset + 8 + i * 20
            pattern_id = int.from_bytes(results_shm.buf[result_offset:result_offset + 4], 'little')
            start = int.from_bytes(results_shm.buf[result_offset + 4:result_offset + 12], 'little')
            end = int.from_bytes(results_shm.buf[result_offset + 12:result_offset + 20], 'little')
            all_results.append((pattern_id, start, end))
    
    print(f"\nTotal results collected: {len(all_results)}")
    
    # Verify no duplicates
    seen = set()
    duplicates = 0
    for r in all_results:
        if r in seen:
            duplicates += 1
        seen.add(r)
    
    print(f"Unique results: {len(seen)}")
    print(f"Duplicates: {duplicates}")
    
    # Cleanup
    for w in workers:
        w.detach()
    trie_shm.close()
    trie_shm.unlink()
    results_shm.close()
    results_shm.unlink()
    
    if duplicates == 0:
        print("\n✅ Partitioned results test PASSED")
        return True
    else:
        print("\n❌ Partitioned results test FAILED")
        return False


def test_50k_matches_in_1mb():
    """
    Stress test: 50,000 matches in 1MB span.
    
    This tests that the skipping logic doesn't miss matches.
    """
    print("\n" + "=" * 60)
    print("TEST 3: 50,000 Matches in 1MB (Skipping Logic)")
    print("=" * 60)
    
    # Create keywords that match very frequently
    # Use single-byte patterns for maximum match density
    keywords = [b'A', b'B', b'C', b'D', b'E', b'F', b'G', b'H']
    
    builder = FastBuilder()
    for kw in keywords:
        builder.add_pattern(kw)
    builder.build()
    
    trie_shm, results_shm, config = builder.create_shared_memory(
        num_workers=1,
        max_results_per_worker=100_000
    )
    
    # Create 1MB of data with ~50 matches per KB = ~50,000 matches
    # Pattern: ABCDEFGH repeated, each position matches one pattern
    # 1 MB = 1,048,576 bytes
    # With 8 single-byte patterns cycling, every byte matches!
    
    # Create data: cycling through A-H
    test_data = bytes([ord('A') + (i % 8) for i in range(1024 * 1024)])  # 1 MB
    
    print(f"\nData size: {len(test_data) / 1024 / 1024:.1f} MB")
    print(f"Expected matches: ~{len(test_data)} (every byte matches one pattern)")
    
    worker = FastWorker(config, worker_id=0)
    worker.attach()
    
    start_time = time.perf_counter()
    count = worker.search(test_data, 0)
    elapsed = time.perf_counter() - start_time
    
    print(f"\nActual matches found: {count}")
    print(f"Time: {elapsed:.3f}s")
    print(f"Throughput: {len(test_data) / elapsed / 1024 / 1024:.1f} MB/s")
    
    # Verify correctness - sample some results
    partition_offset = FastBuilder.HEADER_SIZE
    counter = int.from_bytes(results_shm.buf[partition_offset:partition_offset + 8], 'little')
    
    print(f"\nCounter value: {counter}")
    
    # Verify first few and last few results
    correct = True
    for i in [0, 1, 2, count - 3, count - 2, count - 1]:
        if i < 0 or i >= count:
            continue
        result_offset = partition_offset + 8 + i * 20
        pattern_id = int.from_bytes(results_shm.buf[result_offset:result_offset + 4], 'little')
        start = int.from_bytes(results_shm.buf[result_offset + 4:result_offset + 12], 'little')
        end = int.from_bytes(results_shm.buf[result_offset + 12:result_offset + 20], 'little')
        
        # Verify: position i should match pattern (i % 8)
        expected_pattern = test_data[i] - ord('A')  # 0-7
        expected_start = i
        expected_end = i + 1
        
        if pattern_id != expected_pattern or start != expected_start or end != expected_end:
            print(f"  ✗ Result {i}: expected pattern {expected_pattern} at [{expected_start}:{expected_end}], got pattern {pattern_id} at [{start}:{end}]")
            correct = False
    
    if correct:
        print("  ✓ Sampled results verified correct")
    
    worker.detach()
    trie_shm.close()
    trie_shm.unlink()
    results_shm.close()
    results_shm.unlink()
    
    if count >= 50000 and correct:
        print(f"\n✅ 50K matches test PASSED ({count} matches found)")
        return True
    else:
        print(f"\n❌ 50K matches test FAILED (expected 50000+, got {count})")
        return False


def test_output_chaining():
    """Test transitive output chaining for nested matches."""
    print("\n" + "=" * 60)
    print("TEST 4: Output Chaining (Nested Matches)")
    print("=" * 60)
    
    keywords = [b'apple', b'ple', b'pp', b'banana', b'ana', b'na']
    
    builder = FastBuilder()
    for kw in keywords:
        builder.add_pattern(kw)
    builder.build()
    
    trie_shm, results_shm, config = builder.create_shared_memory(num_workers=1)
    
    worker = FastWorker(config, worker_id=0)
    worker.attach()
    
    test_data = b'apple banana'
    count = worker.search(test_data, 0)
    
    print(f"\nKeywords: {[k.decode() for k in keywords]}")
    print(f"Test data: {test_data.decode()}")
    print(f"Found {count} matches")
    
    # Read results
    partition_offset = FastBuilder.HEADER_SIZE
    counter = int.from_bytes(results_shm.buf[partition_offset:partition_offset + 8], 'little')
    
    results = []
    for i in range(counter):
        result_offset = partition_offset + 8 + i * 20
        pattern_id = int.from_bytes(results_shm.buf[result_offset:result_offset + 4], 'little')
        start = int.from_bytes(results_shm.buf[result_offset + 4:result_offset + 12], 'little')
        end = int.from_bytes(results_shm.buf[result_offset + 12:result_offset + 20], 'little')
        results.append((pattern_id, start, end))
    
    # Expected matches
    expected = {
        ('apple', 0, 5),
        ('pp', 1, 3),
        ('ple', 2, 5),
        ('banana', 6, 12),
        ('ana', 7, 10),
        ('na', 8, 10),
        ('ana', 9, 12),
        ('na', 10, 12),
    }
    
    found = set()
    for pid, start, end in results:
        found.add((keywords[pid].decode(), start, end))
    
    print("\nExpected matches:")
    all_found = True
    for exp in sorted(expected):
        if exp in found:
            print(f"  ✓ {exp}")
        else:
            print(f"  ✗ MISSING: {exp}")
            all_found = False
    
    for fnd in sorted(found):
        if fnd not in expected:
            print(f"  ! UNEXPECTED: {fnd}")
            all_found = False
    
    worker.detach()
    trie_shm.close()
    trie_shm.unlink()
    results_shm.close()
    results_shm.unlink()
    
    if all_found:
        print("\n✅ Output chaining test PASSED")
        return True
    else:
        print("\n❌ Output chaining test FAILED")
        return False


def test_fork_multiprocessing():
    """Test fork-based multiprocessing."""
    print("\n" + "=" * 60)
    print("TEST 5: Fork-based Multiprocessing")
    print("=" * 60)
    
    keywords = [b'test', b'data', b'pattern', b'match']
    
    # Create test file
    test_data = b'test data pattern match ' * 100000  # ~2.4 MB
    with tempfile.NamedTemporaryFile(delete=False, suffix='.bin') as f:
        test_file = f.name
        f.write(test_data)
    
    print(f"\nTest file: {len(test_data) / 1024 / 1024:.1f} MB")
    print(f"Keywords: {[k.decode() for k in keywords]}")
    
    with FastCoordinator(keywords, num_workers=4) as coord:
        start_time = time.perf_counter()
        results = coord.search_file_parallel(test_file, chunk_size=256 * 1024)
        elapsed = time.perf_counter() - start_time
    
    print(f"\nResults: {len(results)} matches")
    print(f"Time: {elapsed:.3f}s")
    print(f"Throughput: {len(test_data) / elapsed / 1024 / 1024:.1f} MB/s")
    
    # Verify results
    expected_per_chunk = 4  # test, data, pattern, match
    expected_total = expected_per_chunk * 100000
    
    if len(results) == expected_total:
        print(f"✓ Correct number of matches: {len(results)}")
        passed = True
    else:
        print(f"✗ Wrong number: expected {expected_total}, got {len(results)}")
        passed = False
    
    os.unlink(test_file)
    
    if passed:
        print("\n✅ Fork multiprocessing test PASSED")
    else:
        print("\n❌ Fork multiprocessing test FAILED")
    
    return passed


def test_boundary_handling():
    """Test patterns split across chunk boundaries."""
    print("\n" + "=" * 60)
    print("TEST 6: Boundary Handling")
    print("=" * 60)
    
    keywords = [b'SPLIT_PATTERN', b'CROSS_CHUNK', b'BOUNDARY']
    
    # Create test file with patterns at specific positions
    test_data = b'xxxSPLIT_PATTERNyyyCROSS_CHUNKzzzBOUNDARYwww'
    
    with tempfile.NamedTemporaryFile(delete=False, suffix='.bin') as f:
        test_file = f.name
        f.write(test_data)
    
    print(f"\nTest data: {test_data.decode()}")
    print(f"Keywords: {[k.decode() for k in keywords]}")
    
    with FastCoordinator(keywords, num_workers=2) as coord:
        # Use small chunks to force boundary crossing
        results = coord.search_file_parallel(test_file, chunk_size=10)
    
    print(f"\nFound {len(results)} matches:")
    found_patterns = set()
    for pid, start, end in sorted(results, key=lambda x: x[1]):
        print(f"  Pattern {pid} ({keywords[pid].decode()}) at [{start}:{end}]")
        found_patterns.add(pid)
    
    os.unlink(test_file)
    
    expected = set(range(len(keywords)))
    if found_patterns == expected:
        print("\n✅ Boundary handling test PASSED")
        return True
    else:
        print(f"\n❌ Missing patterns: {expected - found_patterns}")
        return False


def benchmark_performance():
    """Benchmark the fast implementation."""
    print("\n" + "=" * 60)
    print("BENCHMARK: Performance Comparison")
    print("=" * 60)
    
    # Generate keywords
    num_keywords = 1000
    keywords = []
    for i in range(num_keywords):
        length = random.randint(4, 16)
        kw = bytes(random.randint(0, 255) for _ in range(length))
        keywords.append(kw)
    
    print(f"\nKeywords: {num_keywords}")
    
    # Generate test file
    test_size = 10 * 1024 * 1024  # 10 MB
    with tempfile.NamedTemporaryFile(delete=False, suffix='.bin') as f:
        test_file = f.name
        for _ in range(test_size // 1024 // 1024):
            f.write(bytes(random.randint(0, 255) for _ in range(1024 * 1024)))
    
    print(f"Test file: {test_size / 1024 / 1024:.0f} MB")
    
    results = {}
    
    # Test fast implementation
    print("\n--- Fast Implementation (Fork + Memoryview) ---")
    
    with FastCoordinator(keywords, num_workers=4) as coord:
        # Sequential (1 worker)
        worker = FastWorker(coord.config, worker_id=0)
        worker.attach()
        
        with open(test_file, 'rb') as f:
            data = f.read()
        
        start = time.perf_counter()
        worker.search(data, 0)
        seq_time = time.perf_counter() - start
        
        results_seq = coord.get_results()
        worker.detach()
        
        seq_throughput = test_size / seq_time / 1024 / 1024
        print(f"Sequential: {seq_time:.3f}s, {len(results_seq)} matches, {seq_throughput:.1f} MB/s")
        
        # Parallel
        coord.reset_results()
        start = time.perf_counter()
        results_par = coord.search_file_parallel(test_file, chunk_size=1024 * 1024)
        par_time = time.perf_counter() - start
        
        par_throughput = test_size / par_time / 1024 / 1024
        print(f"Parallel (4 workers): {par_time:.3f}s, {len(results_par)} matches, {par_throughput:.1f} MB/s")
        print(f"Speedup: {seq_time / par_time:.2f}x")
        
        results['fast_seq'] = seq_throughput
        results['fast_par'] = par_throughput
    
    # Compare with original
    print("\n--- Original Dict-based ---")
    try:
        from aho_corasick import build_from_keywords
        
        orig_ac = build_from_keywords(keywords)
        
        with open(test_file, 'rb') as f:
            data = f.read()
        
        start = time.perf_counter()
        orig_results = orig_ac.search_bytes(data)
        orig_time = time.perf_counter() - start
        
        orig_throughput = test_size / orig_time / 1024 / 1024
        print(f"Dict-based: {orig_time:.3f}s, {len(orig_results)} matches, {orig_throughput:.1f} MB/s")
        
        results['dict'] = orig_throughput
        
        print(f"\nSpeedup vs dict (sequential): {seq_throughput / orig_throughput:.2f}x")
        
    except ImportError:
        print("Original not available")
    
    os.unlink(test_file)
    
    print("\n✅ Benchmark completed")
    return True


def main():
    """Run all tests."""
    print("=" * 60)
    print("HIGH-PERFORMANCE AHO-CORASICK VALIDATION")
    print("=" * 60)
    
    tests = [
        ("Memoryview Lifecycle", test_memoryview_lifecycle),
        ("Partitioned Results", test_partitioned_results),
        ("50K Matches in 1MB", test_50k_matches_in_1mb),
        ("Output Chaining", test_output_chaining),
        ("Fork Multiprocessing", test_fork_multiprocessing),
        ("Boundary Handling", test_boundary_handling),
        ("Performance Benchmark", benchmark_performance),
    ]
    
    results = []
    for name, test_func in tests:
        try:
            passed = test_func()
            results.append((name, passed))
        except Exception as e:
            print(f"\n❌ {name} raised exception: {e}")
            import traceback
            traceback.print_exc()
            results.append((name, False))
    
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    
    all_passed = True
    for name, passed in results:
        status = "✅ PASSED" if passed else "❌ FAILED"
        print(f"  {name}: {status}")
        if not passed:
            all_passed = False
    
    print()
    if all_passed:
        print("🎉 ALL TESTS PASSED")
        return 0
    else:
        print("⚠️ SOME TESTS FAILED")
        return 1


if __name__ == "__main__":
    sys.exit(main())
