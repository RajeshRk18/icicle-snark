use icicle_snark::{ParallelProver, ParallelProverConfig, initialize_backend, groth16_prove_parallel, ThreadSafeCacheManager};
use std::sync::Arc;
use std::thread;
use std::time::Instant;

/// Example demonstrating parallel proof generation using multiple threads
///
/// This example shows how to:
/// 1. Initialize the backend once
/// 2. Create a thread-safe cache manager
/// 3. Run multiple proofs concurrently across threads
/// 4. Maximize GPU utilization with parallel workers
fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("=== Parallel Proof Generation Example ===\n");

    // Configuration for parallel proving
    let config = ParallelProverConfig::new("CUDA", 0)
        .with_workers(4)  // Number of parallel workers
        .with_stream_pool(8);  // CUDA stream pool size

    println!("Configuration:");
    println!("  Device: {} (ID: {})", config.device_type, config.device_id);
    println!("  Workers: {}", config.num_workers);
    println!("  Stream Pool: {}\n", config.stream_pool_size);

    // Create the parallel prover (initializes backend once)
    let prover = ParallelProver::new(config)?;

    println!("Backend initialized successfully!\n");

    // Example: Using ParallelProver directly (simplest approach)
    example_1_simple_parallel_prover(&prover)?;

    // Example: Using low-level API with manual thread management
    example_2_manual_threading(&prover)?;

    // Example: Batch processing with rayon
    example_3_rayon_batch_processing(&prover)?;

    Ok(())
}

/// Example 1: Simple parallel proving using the ParallelProver
fn example_1_simple_parallel_prover(prover: &ParallelProver) -> Result<(), Box<dyn std::error::Error>> {
    println!("--- Example 1: Simple ParallelProver Usage ---");

    let witness = "./witness.wtns";
    let zkey = "./circuit.zkey";

    // Generate multiple proofs sequentially (cache is reused)
    let start = Instant::now();
    for i in 0..5 {
        let proof = format!("./proof_{}.json", i);
        let public = format!("./public_{}.json", i);

        prover.prove(witness, zkey, &proof, &public)?;
    }
    let elapsed = start.elapsed();

    println!("Generated 5 proofs in {:?} (avg: {:?} per proof)\n",
        elapsed, elapsed / 5);

    Ok(())
}

/// Example 2: Manual thread-based parallel proving
fn example_2_manual_threading(prover: &ParallelProver) -> Result<(), Box<dyn std::error::Error>> {
    println!("--- Example 2: Manual Multi-Threading ---");

    let witness = "./witness.wtns";
    let zkey = "./circuit.zkey";
    let num_parallel_proofs = prover.num_workers();

    // Get thread-safe cache manager
    let cache_manager = prover.cache_manager();
    let device_type = prover.device_type().to_string();

    let start = Instant::now();

    // Spawn parallel worker threads
    let handles: Vec<_> = (0..num_parallel_proofs)
        .map(|i| {
            let witness = witness.to_string();
            let zkey = zkey.to_string();
            let device = device_type.clone();
            let cache = cache_manager.clone();

            thread::spawn(move || {
                let proof = format!("./proof_parallel_{}.json", i);
                let public = format!("./public_parallel_{}.json", i);

                groth16_prove_parallel(&witness, &zkey, &proof, &public, &device, &cache)
            })
        })
        .collect();

    // Wait for all threads to complete
    for (i, handle) in handles.into_iter().enumerate() {
        match handle.join() {
            Ok(Ok(_)) => println!("Thread {} completed successfully", i),
            Ok(Err(e)) => eprintln!("Thread {} failed: {}", i, e),
            Err(_) => eprintln!("Thread {} panicked", i),
        }
    }

    let elapsed = start.elapsed();
    println!("\nGenerated {} proofs in parallel in {:?} (avg: {:?} per proof)\n",
        num_parallel_proofs, elapsed, elapsed / num_parallel_proofs as u32);

    Ok(())
}

/// Example 3: Batch processing with rayon
fn example_3_rayon_batch_processing(prover: &ParallelProver) -> Result<(), Box<dyn std::error::Error>> {
    println!("--- Example 3: Rayon Batch Processing ---");

    use rayon::prelude::*;

    let witness = "./witness.wtns";
    let zkey = "./circuit.zkey";
    let batch_size = 10;

    let cache_manager = prover.cache_manager();
    let device_type = prover.device_type().to_string();

    let start = Instant::now();

    // Process proofs in parallel using rayon
    let results: Vec<_> = (0..batch_size)
        .into_par_iter()
        .map(|i| {
            let proof = format!("./proof_batch_{}.json", i);
            let public = format!("./public_batch_{}.json", i);

            groth16_prove_parallel(witness, zkey, &proof, &public, &device_type, &cache_manager)
        })
        .collect();

    let elapsed = start.elapsed();

    let successful = results.iter().filter(|r| r.is_ok()).count();
    println!("Generated {}/{} proofs successfully in {:?} (avg: {:?} per proof)\n",
        successful, batch_size, elapsed, elapsed / batch_size);

    Ok(())
}

/// Recommended configuration for RTX 4090
pub fn rtx_4090_config() -> ParallelProverConfig {
    ParallelProverConfig::new("CUDA", 0)
        .with_workers(4)  // 4 concurrent proofs utilizes the GPU well
        .with_stream_pool(16)  // Larger stream pool for better async overlap
}

/// Configuration for multi-GPU setup (e.g., 2x RTX 4090)
pub fn multi_gpu_config() -> Vec<ParallelProverConfig> {
    vec![
        ParallelProverConfig::new("CUDA", 0).with_workers(4).with_stream_pool(16),
        ParallelProverConfig::new("CUDA", 1).with_workers(4).with_stream_pool(16),
    ]
}
