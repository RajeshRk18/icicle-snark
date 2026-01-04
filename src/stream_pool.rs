use crossbeam_queue::ArrayQueue;
use icicle_runtime::stream::IcicleStream;
use std::sync::Arc;

/// A pool of reusable CUDA streams for efficient parallel proof generation
pub struct StreamPool {
    streams: Arc<ArrayQueue<IcicleStream>>,
    max_size: usize,
}

impl StreamPool {
    /// Create a new stream pool with the specified capacity
    pub fn new(capacity: usize) -> Self {
        let streams = Arc::new(ArrayQueue::new(capacity));

        // Pre-allocate streams
        for _ in 0..capacity {
            if let Ok(stream) = IcicleStream::create() {
                let _ = streams.push(stream);
            }
        }

        StreamPool {
            streams,
            max_size: capacity,
        }
    }

    /// Acquire a stream from the pool, creating a new one if pool is empty
    pub fn acquire(&self) -> Result<PooledStream, Box<dyn std::error::Error>> {
        let stream = self.streams.pop().unwrap_or_else(|| {
            IcicleStream::create().expect("Failed to create CUDA stream")
        });

        Ok(PooledStream {
            stream: Some(stream),
            pool: Arc::clone(&self.streams),
        })
    }

    /// Get the current number of available streams in the pool
    pub fn available(&self) -> usize {
        self.streams.len()
    }

    /// Get the maximum pool size
    pub fn capacity(&self) -> usize {
        self.max_size
    }
}

impl Clone for StreamPool {
    fn clone(&self) -> Self {
        StreamPool {
            streams: Arc::clone(&self.streams),
            max_size: self.max_size,
        }
    }
}

/// A pooled stream that automatically returns to the pool when dropped
pub struct PooledStream {
    stream: Option<IcicleStream>,
    pool: Arc<ArrayQueue<IcicleStream>>,
}

impl PooledStream {
    /// Get a reference to the underlying stream
    pub fn stream(&self) -> &IcicleStream {
        self.stream.as_ref().unwrap()
    }

    /// Get a mutable reference to the underlying stream
    pub fn stream_mut(&mut self) -> &mut IcicleStream {
        self.stream.as_mut().unwrap()
    }
}

impl Drop for PooledStream {
    fn drop(&mut self) {
        if let Some(stream) = self.stream.take() {
            // Try to return the stream to the pool
            // If the pool is full, the stream will be dropped and destroyed
            let _ = self.pool.push(stream);
        }
    }
}

impl std::ops::Deref for PooledStream {
    type Target = IcicleStream;

    fn deref(&self) -> &Self::Target {
        self.stream.as_ref().unwrap()
    }
}

impl std::ops::DerefMut for PooledStream {
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.stream.as_mut().unwrap()
    }
}

impl Default for StreamPool {
    fn default() -> Self {
        // Default to 8 streams for typical multi-threaded workloads
        Self::new(8)
    }
}
