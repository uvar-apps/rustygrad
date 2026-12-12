//! WGPU compute queue and shared WGSL pipeline cache.
mod wgsl;
use crate::{
    Result, Tensor,
    engine::{Buffer, Kernel},
};
use pollster::block_on;
use std::{
    collections::HashMap,
    rc::Rc,
    sync::{LazyLock, Mutex},
    time::Duration,
};
use wgpu::{BufferUsages as Usage, ComputePipeline};

struct Runtime {
    device: wgpu::Device,
    queue: wgpu::Queue,
    adapter: String,
    special: wgpu::Buffer,
    cache: Mutex<HashMap<String, ComputePipeline>>,
}

fn runtime() -> Result<&'static Runtime> {
    // Graphs are thread-local, but a device and its immutable pipelines can
    // serve all threads without racing multiple adapter initializations.
    static GPU: LazyLock<Result<Runtime>> = LazyLock::new(|| {
        let instance = wgpu::Instance::default();
        let adapter = block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            ..Default::default()
        }))?;
        let info = adapter.get_info();
        if info.device_type == wgpu::DeviceType::Cpu {
            return Err("WebGPU requires a hardware adapter".into());
        }
        let (device, queue) = block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            required_limits: adapter.limits(),
            required_features: adapter.features()
                & (wgpu::Features::SHADER_INT64 | wgpu::Features::SHADER_F64),
            ..Default::default()
        }))?;
        let special = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: 16,
            usage: Usage::UNIFORM | Usage::COPY_DST,
            mapped_at_creation: false,
        });
        let bytes = [f32::INFINITY, f32::NEG_INFINITY, f32::NAN, 0.].map(f32::to_le_bytes);
        queue.write_buffer(&special, 0, bytes.as_flattened());
        Ok(Runtime {
            device,
            queue,
            adapter: info.name,
            special,
            cache: Mutex::default(),
        })
    });
    GPU.as_ref().map_err(|e| e.to_string().into())
}

pub fn adapter_name() -> Result<String> {
    Ok(runtime()?.adapter.clone())
}

pub(crate) struct Allocation {
    buffer: wgpu::Buffer,
    bytes: usize,
}

impl Allocation {
    fn new(ctx: &Runtime, bytes: usize) -> Result<Self> {
        let size = bytes.max(1).next_multiple_of(4) as u64;
        let limit = ctx.device.limits();
        if size > limit.max_buffer_size || size > limit.max_storage_buffer_binding_size {
            return Err(format!("WebGPU storage buffer too large: {size} bytes").into());
        }
        let buffer = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size,
            usage: Usage::COPY_DST | Usage::COPY_SRC | Usage::STORAGE,
            mapped_at_creation: false,
        });
        Ok(Self { buffer, bytes })
    }
    pub fn upload(bytes: &[u8]) -> Result<Self> {
        let ctx = runtime()?;
        let out = Self::new(ctx, bytes.len())?;
        if !bytes.is_empty() {
            let full = bytes.len() / 4 * 4;
            if full > 0 {
                ctx.queue.write_buffer(&out.buffer, 0, &bytes[..full]);
            }
            if full != bytes.len() {
                let mut tail = [0u8; 4];
                tail[..bytes.len() - full].copy_from_slice(&bytes[full..]);
                ctx.queue.write_buffer(&out.buffer, full as u64, &tail);
            }
        }
        Ok(out)
    }
    pub fn read(&self) -> Result<Vec<u8>> {
        if self.bytes == 0 {
            return Ok(vec![]);
        }
        let ctx = runtime()?;
        let staging = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: self.buffer.size(),
            usage: Usage::MAP_READ | Usage::COPY_DST,
            mapped_at_creation: false,
        });
        let mut cmd = ctx.device.create_command_encoder(&Default::default());
        cmd.copy_buffer_to_buffer(&self.buffer, 0, &staging, 0, self.buffer.size());
        let copy = ctx.queue.submit([cmd.finish()]);
        let (tx, rx) = std::sync::mpsc::sync_channel(1);
        staging.map_async(wgpu::MapMode::Read, .., move |result| {
            let _ = tx.send(result);
        });
        let timeout = Duration::from_secs(60);
        ctx.device.poll(wgpu::PollType::Wait {
            submission_index: copy,
            timeout: Some(timeout),
        })?;
        rx.recv_timeout(timeout)??;
        let data = staging.get_mapped_range(..)?[..self.bytes].to_vec();
        staging.unmap();
        Ok(data)
    }
}

pub(crate) struct Program {
    pipeline: Option<ComputePipeline>,
    pub(crate) bytes: usize,
    groups: [u32; 2],
    special: bool,
}
impl Program {
    pub fn new(k: &Kernel, inputs: &[Tensor]) -> Result<Self> {
        let bytes = k
            .size
            .checked_mul(k.dtype.itemsize())
            .ok_or("WebGPU size overflow")?;
        let (src, special) = if bytes == 0 {
            (String::new(), false)
        } else {
            wgsl::render(k, inputs.len())?
        };
        Self::compile(src, bytes.div_ceil(4).min(k.size), bytes, special)
    }
    pub fn custom(src: String, threads: usize, bytes: usize) -> Result<Self> {
        Self::compile(src, threads, bytes, false)
    }
    fn compile(src: String, threads: usize, bytes: usize, special: bool) -> Result<Self> {
        if threads == 0 {
            return Ok(Self {
                pipeline: None,
                special,
                bytes,
                groups: [0, 0],
            });
        }
        let ctx = runtime()?;
        let groups = u32::try_from(threads)?.div_ceil(64);
        let x = groups.min(65535);
        let grid = [x, groups.div_ceil(x)];
        let mut cache = ctx
            .cache
            .lock()
            .map_err(|_| "WebGPU pipeline cache poisoned")?;
        if let Some(p) = cache.get(&src) {
            return Ok(Self {
                pipeline: Some(p.clone()),
                special,
                groups: grid,
                bytes,
            });
        }
        if std::env::var("DEBUG").as_deref() == Ok("4") {
            eprintln!("{src}");
        }
        let errors = ctx.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let module = ctx
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: None,
                source: wgpu::ShaderSource::Wgsl(src.as_str().into()),
            });
        let pipeline = ctx
            .device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: None,
                layout: None,
                module: &module,
                entry_point: Some("run"),
                compilation_options: Default::default(),
                cache: None,
            });
        if let Some(e) = block_on(errors.pop()) {
            let info = block_on(module.get_compilation_info());
            let details: Vec<_> = info.messages.iter().map(|m| m.message.as_str()).collect();
            return Err(format!("{e}\n{}", details.join("\n")).into());
        }
        if cache.len() >= 256 {
            cache.clear();
        }
        cache.insert(src, pipeline.clone());
        Ok(Self {
            pipeline: Some(pipeline),
            special,
            groups: grid,
            bytes,
        })
    }
    pub fn run(&self, inputs: &[Rc<Buffer>], reuse: Option<Buffer>) -> Result<Allocation> {
        let ctx = runtime()?;
        let output = match reuse {
            Some(Buffer::WebGpu(data)) if data.bytes == self.bytes => data,
            _ => Allocation::new(ctx, self.bytes)?,
        };
        let Some(pipeline) = &self.pipeline else {
            return Ok(output);
        };
        let mut entries = vec![wgpu::BindGroupEntry {
            binding: 0,
            resource: output.buffer.as_entire_binding(),
        }];
        for (i, b) in inputs.iter().enumerate() {
            let Buffer::WebGpu(a) = b.as_ref() else {
                return Err("expected WebGPU allocation".into());
            };
            entries.push(wgpu::BindGroupEntry {
                binding: i as u32 + 1,
                resource: a.buffer.as_entire_binding(),
            });
        }
        let errors = ctx.device.push_error_scope(wgpu::ErrorFilter::Validation);
        if self.special {
            entries.push(wgpu::BindGroupEntry {
                binding: entries.len() as u32,
                resource: ctx.special.as_entire_binding(),
            });
        }
        let bindings = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &entries,
        });
        let mut cmd = ctx.device.create_command_encoder(&Default::default());
        {
            let mut pass = cmd.begin_compute_pass(&Default::default());
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &bindings, &[]);
            pass.dispatch_workgroups(self.groups[0], self.groups[1], 1);
        }
        ctx.queue.submit([cmd.finish()]);
        if let Some(e) = block_on(errors.pop()) {
            return Err(e.to_string().into());
        }
        Ok(output)
    }
}

pub(crate) fn synchronize() -> Result<()> {
    runtime()?.device.poll(wgpu::PollType::Wait {
        submission_index: None,
        timeout: Some(Duration::from_secs(60)),
    })?;
    Ok(())
}
