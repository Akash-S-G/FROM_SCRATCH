# Seed C++20 OOP Evaluation Harness (`benchmarks/seed_v0/`)

5 real-world multi-file C++20 OOP design tasks:
1. `oop_01_layered_rest_api` — Layered REST API (`Router -> Controller -> Service -> IUserRepository` + `nlohmann_json` CMake dependency)
2. `oop_02_plugin_pipeline` — Plugin-based data processing pipeline (`ProcessorFactory` + `IProcessorStage` Strategy)
3. `oop_03_thread_safe_kv_lru` — Thread-safe in-memory KV store with pluggable `IEvictionPolicy` + `LruEvictionPolicy`
4. `oop_04_pubsub_event_bus` — Pub/Sub `EventBus` with typed subscriptions and RAII `SubscriptionGuard`
5. `oop_05_order_account_expected` — Domain-driven `OrderService` with `Expected<T, DomainError>` and mock repository unit tests

## Running the Benchmark

```bash
python3 benchmarks/seed_v0/run_benchmark.py
```

Each task is copied to an isolated temporary directory, configured with CMake + `clang++` (`-std=c++20 -fsanitize=address,undefined`), built, and tested via `ctest`. Failures are classified using the taxonomy in `docs/15_INFERENCE_AND_ENGINEERING_LOOP.md`.
