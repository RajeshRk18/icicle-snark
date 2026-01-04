mod cache;
mod conversions;
mod file_wrapper;
mod icicle_helper;
mod proof_helper;
mod stream_pool;
mod zkey;

use cache::VerificationKey;
pub use cache::{CacheManager, ThreadSafeCacheManager, ZKeyCache};
pub use stream_pool::{StreamPool, PooledStream};
use file_wrapper::FileWrapper;
use icicle_bn254::curve::{CurveCfg, G2CurveCfg, ScalarField};
use icicle_core::curve::{Affine, Projective};
use proof_helper::{groth16_prove_helper, groth16_verify_helper, Proof};
use std::time::Instant;
use serde_json;
use once_cell::sync::OnceCell;
use parking_lot::Mutex;
use std::collections::HashMap;

pub type F = ScalarField;
pub type C1 = CurveCfg;
pub type C2 = G2CurveCfg;
pub type G1 = Affine<C1>;
pub type G2 = Affine<C2>;
pub type ProjectiveG1 = Projective<C1>;
pub type ProjectiveG2 = Projective<C2>;

// Global backend initialization state per device type
static BACKEND_INITIALIZED: OnceCell<Mutex<HashMap<String, bool>>> = OnceCell::new();

/// Initialize the backend for a specific device type (CUDA or CPU)
/// This should be called once before running parallel proof generation
/// Thread-safe and idempotent - multiple calls are safe
pub fn initialize_backend(device_type: &str, device_id: i32) -> Result<(), Box<dyn std::error::Error>> {
    let init_map = BACKEND_INITIALIZED.get_or_init(|| Mutex::new(HashMap::new()));
    let mut map = init_map.lock();

    let key = format!("{}_{}", device_type, device_id);

    if map.get(&key).is_some() {
        // Already initialized for this device
        return Ok(());
    }

    if device_type != "CPU" {
        icicle_runtime::runtime::load_backend_from_env_or_default()
            .map_err(|e| format!("Failed to load backend: {:?}", e))?;
    }

    let device = icicle_runtime::Device::new(device_type, device_id);
    icicle_runtime::set_device(&device)
        .map_err(|e| format!("Failed to set device: {:?}", e))?;

    map.insert(key, true);

    println!("Backend initialized: {} (device_id: {})", device_type, device_id);

    Ok(())
}

/// Legacy backend initialization function (deprecated for parallel use)
/// Kept for backward compatibility
fn try_load_and_set_backend_device(device_type: &str) {
    initialize_backend(device_type, 0).unwrap();
}

pub fn groth16_prove(
    witness: &str,
    zkey: &str,
    proof: &str,
    public: &str,
    device: &str,
    cache_manager: &mut CacheManager,
) -> Result<(), Box<dyn std::error::Error>> {
    let start = Instant::now();
    try_load_and_set_backend_device(device);

    let cache_key = format!("{}_{}", zkey, device);

    if !cache_manager.contains(&cache_key) {
        let computed_cache = cache_manager.compute(zkey)?;
        cache_manager.insert_cache(&cache_key, computed_cache);
    }

    let zkey_cache = cache_manager.get_cache(&cache_key);

    let (proof_data, public_signals) = groth16_prove_helper(witness, zkey_cache)?;

    FileWrapper::save_json_file(proof, &proof_data)?;
    FileWrapper::save_json_file(public, &public_signals)?;

    println!("proof took: {:?}", start.elapsed());

    Ok(())
}

/// Thread-safe parallel proof generation function
/// Use this for concurrent proof generation across multiple threads
/// Backend must be initialized once via initialize_backend() before calling this function
pub fn groth16_prove_parallel(
    witness: &str,
    zkey: &str,
    proof: &str,
    public: &str,
    device: &str,
    cache_manager: &ThreadSafeCacheManager,
) -> Result<(), Box<dyn std::error::Error>> {
    let start = Instant::now();

    let cache_key = format!("{}_{}", zkey, device);

    // Thread-safe cache computation and insertion
    cache_manager.compute_and_insert(&cache_key, zkey)?;

    // Access cache and generate proof
    cache_manager.with_cache(&cache_key, |zkey_cache| {
        let (proof_data, public_signals) = groth16_prove_helper(witness, zkey_cache)?;

        FileWrapper::save_json_file(proof, &proof_data)?;
        FileWrapper::save_json_file(public, &public_signals)?;

        println!("proof took: {:?}", start.elapsed());

        Ok(())
    })
}

/// Configuration for parallel proof generation workers
pub struct ParallelProverConfig {
    pub device_type: String,
    pub device_id: i32,
    pub num_workers: usize,
    pub stream_pool_size: usize,
}

impl Default for ParallelProverConfig {
    fn default() -> Self {
        ParallelProverConfig {
            device_type: "CUDA".to_string(),
            device_id: 0,
            num_workers: 4,
            stream_pool_size: 8,
        }
    }
}

impl ParallelProverConfig {
    pub fn new(device_type: &str, device_id: i32) -> Self {
        ParallelProverConfig {
            device_type: device_type.to_string(),
            device_id,
            num_workers: 4,
            stream_pool_size: 8,
        }
    }

    pub fn with_workers(mut self, num_workers: usize) -> Self {
        self.num_workers = num_workers;
        self
    }

    pub fn with_stream_pool(mut self, stream_pool_size: usize) -> Self {
        self.stream_pool_size = stream_pool_size;
        self
    }
}

/// Parallel Prover structure for managing concurrent proof generation
pub struct ParallelProver {
    cache_manager: ThreadSafeCacheManager,
    stream_pool: StreamPool,
    config: ParallelProverConfig,
}

impl ParallelProver {
    /// Create a new parallel prover with the given configuration
    pub fn new(config: ParallelProverConfig) -> Result<Self, Box<dyn std::error::Error>> {
        // Initialize backend once
        initialize_backend(&config.device_type, config.device_id)?;

        let cache_manager = ThreadSafeCacheManager::new();
        let stream_pool = StreamPool::new(config.stream_pool_size);

        Ok(ParallelProver {
            cache_manager,
            stream_pool,
            config,
        })
    }

    /// Get a clone of the cache manager for sharing across threads
    pub fn cache_manager(&self) -> ThreadSafeCacheManager {
        self.cache_manager.clone()
    }

    /// Get a clone of the stream pool for sharing across threads
    pub fn stream_pool(&self) -> StreamPool {
        self.stream_pool.clone()
    }

    /// Prove a single witness with thread-safe access
    pub fn prove(
        &self,
        witness: &str,
        zkey: &str,
        proof: &str,
        public: &str,
    ) -> Result<(), Box<dyn std::error::Error>> {
        groth16_prove_parallel(witness, zkey, proof, public, &self.config.device_type, &self.cache_manager)
    }

    /// Get the device type being used
    pub fn device_type(&self) -> &str {
        &self.config.device_type
    }

    /// Get the device ID being used
    pub fn device_id(&self) -> i32 {
        self.config.device_id
    }

    /// Get number of workers configured
    pub fn num_workers(&self) -> usize {
        self.config.num_workers
    }
}

/// Multi-GPU Parallel Prover for distributing work across multiple GPUs
pub struct MultiGpuProver {
    provers: Vec<ParallelProver>,
}

impl MultiGpuProver {
    /// Create a new multi-GPU prover with the given configurations
    /// Each config should target a different GPU device_id
    pub fn new(configs: Vec<ParallelProverConfig>) -> Result<Self, Box<dyn std::error::Error>> {
        if configs.is_empty() {
            return Err("At least one GPU configuration required".into());
        }

        let provers: Result<Vec<_>, _> = configs.into_iter()
            .map(|config| ParallelProver::new(config))
            .collect();

        Ok(MultiGpuProver {
            provers: provers?,
        })
    }

    /// Get the number of GPUs configured
    pub fn num_gpus(&self) -> usize {
        self.provers.len()
    }

    /// Get a reference to a specific GPU prover by index
    pub fn get_prover(&self, gpu_index: usize) -> Option<&ParallelProver> {
        self.provers.get(gpu_index)
    }

    /// Get total number of workers across all GPUs
    pub fn total_workers(&self) -> usize {
        self.provers.iter().map(|p| p.num_workers()).sum()
    }

    /// Prove using a specific GPU
    pub fn prove_on_gpu(
        &self,
        gpu_index: usize,
        witness: &str,
        zkey: &str,
        proof: &str,
        public: &str,
    ) -> Result<(), Box<dyn std::error::Error>> {
        self.provers
            .get(gpu_index)
            .ok_or_else(|| format!("GPU index {} out of range", gpu_index).into())
            .and_then(|prover| prover.prove(witness, zkey, proof, public))
    }

    /// Round-robin distribution: prove on the next available GPU
    /// Returns the GPU index used
    pub fn prove_round_robin(
        &self,
        index: usize,
        witness: &str,
        zkey: &str,
        proof: &str,
        public: &str,
    ) -> Result<usize, Box<dyn std::error::Error>> {
        let gpu_index = index % self.num_gpus();
        self.prove_on_gpu(gpu_index, witness, zkey, proof, public)?;
        Ok(gpu_index)
    }
}

pub fn groth16_verify(
    proof: &str,
    public: &str,
    vk: &str,
) -> Result<(), Box<dyn std::error::Error>> {
    let proof_str = std::fs::read_to_string(proof)?;
    let proof: Proof = serde_json::from_str(&proof_str)?;

    let public_str = std::fs::read_to_string(public)?;
    let public: Vec<String> = serde_json::from_str(&public_str)?;

    let vk_str = std::fs::read_to_string(vk)?;
    let vk: VerificationKey = serde_json::from_str(&vk_str)?;

    let pairing_result = groth16_verify_helper(&proof, &public, &vk)?;

    assert!(pairing_result, "Verification failed");

    Ok(())
}
