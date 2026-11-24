short problem sets for brushing up, grouped by concept. each folder mixes python, rust, typescript and cuda, numbered in the order to do them.

## what lives on other sites

three sites cover the standard practice, so this folder only keeps what they do not. do not add their problems back.

- neetcode 150 for classic dsa: https://neetcode.io/practice/practice/neetcode150
- rustfinity for the rust language. do the rust fundamentals track (ownership, structs, enums, errors, traits, generics, lifetimes, closures, iterators, smart pointers), then the fearless concurrency track (threads, locks, send and sync, channels, tokio, select): https://www.rustfinity.com/tracks/rust-fundamentals
- tensortonic for ml implementations and cuda kernels, using its study plans: build micrograd from scratch (autograd), build llm from scratch (gqa, moe router, kv cache, speculative sampling, roofline, dpo, grpo), cracking rl (gae through ppo) and cuda kernels (vector add through softmax, reductions and tiled matmul): https://www.tensortonic.com/study-plans

## what stays here

- dsa that neetcode 150 does not drill: 0-1 bfs, a star, longest path in a dag, lca on a general (non bst) tree
- typescript language practice (types, narrowing, schemas). basic python fluency comes from doing neetcode in python
- systems and backend problems: concurrency in python and typescript, transactions and idempotency, queries, auth and policy, search and retrieval, agents
- rust that applies the language to real systems: agent loops, tool registries, policy gates, a wal, vector search, a kv block allocator, latency percentiles
- ml pieces the sites do not have: position embedding interpolation, episode aware windows and k fold, delay buffer replay, eval scoring and judge noise, cold start exploration, parameter counts
- cuda host side work (device memory, streams and events), warp shuffle reductions and a row distance kernel for vector search

## how to run a lesson

every lesson has a short spec above each stub and a "try it" block at the bottom with commented asserts. write the solution, uncomment an assert and run the file from this folder:

```
./run trees_and_graphs/02_zero_one_bfs.py
./run agents/01_agent_loop_stop_conditions.rs
./run gpu_kernels/03_warp_shuffle_reduction.cu
```

python runs with python3, rust with cargo run (every .rs file is a binary in Cargo.toml), typescript with node (node 22 runs .ts directly) and cuda with nvcc using g++-15, which needs the gpu driver loaded.
